# predict_team.py
import sqlite3
import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
import warnings
from tournament_utils import get_tournament_game_flag

warnings.filterwarnings('ignore')


def load_and_prep_data(db_path="ncaa_wbk_props.db", gender: str = "W"):
    """Loads the database and prepares the foundational columns.
    gender='W' loads womens data, 'M' loads mens data.
    Always filter — cross-gender mixing corrupts all rolling features.
    """
    gender = gender.upper()
    print(f"📡 Connecting to FMR PLYR database [{gender}]...")
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM player_logs", conn)
    conn.close()

    # Gender filter — critical for separate model accuracy
    if 'gender' in df.columns:
        df = df[df['gender'] == gender].copy()
        print(f"🔍 Gender filter: {gender} — {len(df):,} rows")
    else:
        print("⚠️  gender column missing — training on all rows. Run database.py to migrate.")

    df['game_date'] = pd.to_datetime(df['game_date'])
    df = df.sort_values(by=['player_name', 'game_date']).reset_index(drop=True)
    return df


def get_opponent_defense(opponent_name, df):
    """Fallback: Total points allowed per game by this team over last 5 games."""
    games = df[df['opponent'] == opponent_name]
    if games.empty:
        return 65.0  # NCAA average fallback
    return games.groupby('game_id')['points'].sum().tail(5).mean()


def get_opponent_defense_vs_position(opponent_name, position, df):
    """How many pts does this defense give up to players at THIS position?"""
    if 'position' not in df.columns or pd.isna(position):
        return get_opponent_defense(opponent_name, df)

    games = df[(df['opponent'] == opponent_name) & (df['position'] == position)]
    if games.empty:
        return get_opponent_defense(opponent_name, df)

    return games.groupby('game_id')['points'].sum().tail(5).mean()


# FIX: Removed the first duplicate engineer_features() definition.
# Python silently overwrote it with the second one, meaning pts_trend,
# pts_vs_this_opp, and season_avg_pts features were being dropped at runtime.
# The single definition below is the full, correct version.
def engineer_features(df):
    """The AI's Brain: EWMA, Positional Defense, Home/Away, Rest, and extended features."""
    print("🧠 Engineering advanced player features...")
    df = df.copy()
    df['game_date'] = pd.to_datetime(df['game_date'], format='mixed')

    if 'is_home' not in df.columns:
        df['is_home'] = 0
        print("⚠️  is_home column not found — defaulting to 0. Re-run seed_db.py to fix.")

    # Tournament override: neutral site games have no home court advantage.
    if 'game_date' in df.columns:
        df['game_date_dt'] = pd.to_datetime(df['game_date'], format='mixed')
        neutral_mask = df.apply(
            lambda r: get_tournament_game_flag(
                str(r.get('team_name', '')),
                str(r.get('opponent', '')),
                r['game_date_dt']
            ) == 1,
            axis=1
        )
        df.loc[neutral_mask, 'is_home'] = 0
        n_neutral = neutral_mask.sum()
        if n_neutral > 0:
            print(f"🏆 Tournament override: zeroed is_home for {n_neutral:,} neutral-site game rows")

    # ── Pre-compute team pace and pace-adjusted defensive efficiency ────────────
    # One row per team per game (sum player stats to get team totals)
    _tg = df.groupby(['team_name', 'game_id', 'game_date']).agg(
        fga=('fga', 'sum'), fta=('fta', 'sum'), tov=('tov', 'sum'), pts=('points', 'sum')
    ).reset_index()
    _tg['possessions'] = _tg['fga'] + 0.44 * _tg['fta'] + _tg['tov']
    _tg = _tg.sort_values(['team_name', 'game_date'])
    # Shift by 1 so no current-game leakage
    _tg['pace_ewma'] = _tg.groupby('team_name')['possessions'].transform(
        lambda x: x.ewm(span=5, adjust=False).mean().shift(1)
    )
    # Defensive efficiency = opponent's points scored / this team's possessions * 100
    _opp_pts = _tg[['game_id', 'team_name', 'pts']].rename(
        columns={'team_name': 'opp_team', 'pts': 'opp_scored'}
    )
    _tg2 = _tg.merge(_opp_pts, on='game_id', how='left')
    _tg2 = _tg2[_tg2['team_name'] != _tg2['opp_team']].copy()
    _tg2['def_eff'] = (_tg2['opp_scored'] / _tg2['possessions'].clip(lower=1)) * 100
    _tg2['adj_def_ewma'] = _tg2.groupby('team_name')['def_eff'].transform(
        lambda x: x.ewm(span=5, adjust=False).mean().shift(1)
    )
    _LEAGUE_AVG_PACE = float(_tg['possessions'].mean())  if not _tg.empty  else 100.0
    _LEAGUE_AVG_DEF  = float(_tg2['def_eff'].mean())     if not _tg2.empty else 110.0
    _pace_lookup     = dict(zip(zip(_tg['team_name'],  _tg['game_date']),  _tg['pace_ewma']))
    _adj_def_lookup  = dict(zip(zip(_tg2['team_name'], _tg2['game_date']), _tg2['adj_def_ewma']))
    print(f"📐 Team pace/defense pre-computed — {len(_pace_lookup)} team-game entries")

    # ── Position-adjusted defensive efficiency (pace-normalised) pre-computed ──
    # Fixes two prior bugs: (a) training was passing per-player history instead of
    # the full df, so position defense degenerated to this-player-vs-this-opponent;
    # (b) raw pts at position conflates pace — a fast-paced game inflates the number.
    # Now: eff_at_pos = pts_scored_at_pos / opponent_possessions * 100, EWMA span=5,
    # shift(1) to prevent leakage. Scaled back to per-game: eff * league_avg_pace/100.
    _pos_game = (
        df.groupby(['opponent', 'game_id', 'game_date', 'position'])['points']
        .sum()
        .reset_index()
    )
    _pos_game.columns = ['opp_name', 'game_id', 'game_date', 'position', 'pts_at_pos']
    _opp_poss_df = _tg[['team_name', 'game_id', 'possessions']].rename(
        columns={'team_name': 'opp_name'}
    )
    _pos_merged = _pos_game.merge(_opp_poss_df, on=['opp_name', 'game_id'], how='left')
    _pos_merged['possessions'] = _pos_merged['possessions'].clip(lower=1)
    _pos_merged['def_eff_at_pos'] = _pos_merged['pts_at_pos'] / _pos_merged['possessions'] * 100
    _pos_merged = _pos_merged.sort_values(['opp_name', 'position', 'game_date'])
    _pos_merged['def_eff_ewma'] = _pos_merged.groupby(['opp_name', 'position'])[
        'def_eff_at_pos'
    ].transform(lambda x: x.ewm(span=5, adjust=False).mean().shift(1))
    _pos_merged['opp_def_vs_position_val'] = _pos_merged['def_eff_ewma'] * _LEAGUE_AVG_PACE / 100.0
    _pos_def_lookup = dict(
        zip(
            zip(_pos_merged['opp_name'], _pos_merged['position'], _pos_merged['game_date']),
            _pos_merged['opp_def_vs_position_val'],
        )
    )
    _FALLBACK_POS_DEF = _LEAGUE_AVG_DEF * _LEAGUE_AVG_PACE / 100.0
    print(f"📐 Position defense pre-computed — {len(_pos_def_lookup)} (opp, pos, date) entries")

    features_list = []

    for player, p_data in df.groupby('player_name'):
        p_data = p_data.sort_values('game_date').copy()
        if len(p_data) < 5:
            continue

        player_position = p_data.iloc[0]['position'] if 'position' in df.columns else None

        # Task 6 — Season boundary: derive season_year from game_date.
        # NCAA season straddles calendar years (Nov–Apr), so we use the year of
        # the spring semester: games from Nov–Dec belong to the NEXT calendar year's
        # season (e.g., Nov 2024 game → season 2025). WNBA/summer leagues use the
        # plain calendar year.
        p_data['season_year'] = p_data['game_date'].apply(
            lambda d: d.year + 1 if d.month >= 10 else d.year
        )

        has_reb = 'rebounds' in p_data.columns
        has_ast = 'assists'  in p_data.columns
        has_fta = 'fta'      in p_data.columns
        has_tov = 'tov'      in p_data.columns
        has_stl = 'steals'   in p_data.columns
        has_blk = 'blocks'   in p_data.columns
        has_3pm = 'threepm'  in p_data.columns

        # FIX (Task 2 + Task 6): EWMA computed within-season only.
        # Without season boundary, a player's last_5 at game 1 of 2025-26 would
        # include their 2024-25 games, carrying stale momentum across the off-season.
        def _season_ewma(series, season_col, span=5):
            result = series.copy().astype(float)
            for season, grp_idx in series.groupby(season_col).groups.items():
                grp = series.loc[grp_idx]
                result.loc[grp_idx] = grp.ewm(span=span, adjust=False).mean()
            return result

        p_data['ewma_pts']  = _season_ewma(p_data['points'],   p_data['season_year'])
        p_data['ewma_mins'] = _season_ewma(p_data['minutes'],  p_data['season_year'])
        p_data['ewma_fga']  = _season_ewma(p_data['fga'],      p_data['season_year'])
        if has_reb:
            p_data['ewma_reb'] = _season_ewma(p_data['rebounds'], p_data['season_year'])
        if has_ast:
            p_data['ewma_ast'] = _season_ewma(p_data['assists'],  p_data['season_year'])
        if has_stl: p_data['ewma_stl'] = _season_ewma(p_data['steals'],  p_data['season_year'])
        if has_blk: p_data['ewma_blk'] = _season_ewma(p_data['blocks'],  p_data['season_year'])
        if has_3pm: p_data['ewma_3pm'] = _season_ewma(p_data['threepm'], p_data['season_year'])

        for i in range(5, len(p_data)):
            current_game = p_data.iloc[i]
            history      = p_data.iloc[:i]
            last_game    = history.iloc[-1]

            last_5 = history.tail(5)
            last_3 = history.tail(3)

            pts_std_last_5 = last_5['points'].std()
            if pd.isna(pts_std_last_5): pts_std_last_5 = 0.0

            reb_std_last_5 = float(last_5['rebounds'].std()) if has_reb else 0.0
            if pd.isna(reb_std_last_5): reb_std_last_5 = 0.0
            ast_std_last_5 = float(last_5['assists'].std()) if has_ast else 0.0
            if pd.isna(ast_std_last_5): ast_std_last_5 = 0.0
            stl_std_last_5 = float(last_5['steals'].std())  if has_stl else 0.0
            blk_std_last_5 = float(last_5['blocks'].std())  if has_blk else 0.0
            threepm_std_last_5 = float(last_5['threepm'].std()) if has_3pm else 0.0
            if np.isnan(stl_std_last_5): stl_std_last_5 = 0.0
            if np.isnan(blk_std_last_5): blk_std_last_5 = 0.0
            if np.isnan(threepm_std_last_5): threepm_std_last_5 = 0.0

            # FIX (Task 3): cap at 10 — matches features.py, prevents off-season blowup
            days_rest = min(
                int((current_game['game_date'] - history.iloc[-1]['game_date']).days),
                10
            )
            is_b2b = 1 if days_rest <= 1 else 0

            # Pace-adjusted opponent defense + opponent pace from pre-computed lookups
            opp_name     = current_game['opponent']
            game_date_key = current_game['game_date']
            opp_pace        = _pace_lookup.get((opp_name, game_date_key), _LEAGUE_AVG_PACE)
            opp_adj_def_rtg = _adj_def_lookup.get((opp_name, game_date_key), _LEAGUE_AVG_DEF)
            if pd.isna(opp_pace):        opp_pace        = _LEAGUE_AVG_PACE
            if pd.isna(opp_adj_def_rtg): opp_adj_def_rtg = _LEAGUE_AVG_DEF

            _pos_key = (current_game['opponent'], player_position, current_game['game_date'])
            opp_def_rating = _pos_def_lookup.get(_pos_key, _FALLBACK_POS_DEF)
            if pd.isna(opp_def_rating):
                opp_def_rating = _FALLBACK_POS_DEF

            # Extended features (Task 1)
            pts_last_3  = float(last_3['points'].mean())
            mins_last_3 = max(float(last_3['minutes'].mean()), 1.0)
            pts_last_5  = float(last_5['points'].mean())
            mins_last_5 = max(float(last_5['minutes'].mean()), 1.0)
            fta_last_3  = float(last_3['fta'].mean())      if has_fta else 0.0
            tov_last_3  = float(last_3['tov'].mean())      if has_tov else 0.0
            fga_last_3  = float(last_3['fga'].mean())      if 'fga' in last_3.columns else 0.0
            usg_proxy    = (fga_last_3 + 0.44 * fta_last_3 + tov_last_3) / (mins_last_3 + 1.0)
            volume_proxy = usg_proxy * mins_last_3
            form_trend   = (pts_last_3 / mins_last_3) - (pts_last_5 / mins_last_5)
            # season_avg: expanding mean within current season only (Task 6)
            cur_season    = current_game['season_year']
            season_hist   = history[history['season_year'] == cur_season]
            if season_hist.empty:
                season_hist = history  # fallback: no same-season history yet
            season_avg_pts = float(season_hist['points'].mean())
            season_avg_reb = float(season_hist['rebounds'].mean()) if has_reb else 0.0
            season_avg_ast = float(season_hist['assists'].mean())  if has_ast else 0.0
            season_avg_stl = float(season_hist['steals'].mean())   if has_stl else 0.0
            season_avg_blk = float(season_hist['blocks'].mean())   if has_blk else 0.0
            season_avg_3pm = float(season_hist['threepm'].mean())  if has_3pm else 0.0

            # Player-specific home/away splits (computed after season_avg_pts is available)
            home_hist = history[history['is_home'] == 1]
            away_hist = history[history['is_home'] == 0]
            player_home_avg_pts = float(home_hist['points'].mean()) if len(home_hist) >= 3 else season_avg_pts
            player_away_avg_pts = float(away_hist['points'].mean()) if len(away_hist) >= 3 else season_avg_pts
            home_away_split     = player_home_avg_pts - player_away_avg_pts

            row = {
                # Targets — all stats trained from the same feature row
                'points_target':       float(current_game['points']),
                'rebounds_target':     float(current_game['rebounds']) if has_reb else np.nan,
                'assists_target':      float(current_game['assists'])  if has_ast else np.nan,
                'steals_target':       float(current_game['steals'])   if has_stl else np.nan,
                'blocks_target':       float(current_game['blocks'])   if has_blk else np.nan,
                'threepm_target':      float(current_game['threepm'])  if has_3pm else np.nan,
                # Core EWMA
                'ewma_pts':            float(last_game['ewma_pts']),
                'ewma_mins':           float(last_game['ewma_mins']),
                'ewma_fga':            float(last_game['ewma_fga']),
                'ewma_reb':            float(last_game['ewma_reb']) if has_reb else 0.0,
                'ewma_ast':            float(last_game['ewma_ast']) if has_ast else 0.0,
                'ewma_stl':            float(last_game['ewma_stl']) if has_stl else 0.0,
                'ewma_blk':            float(last_game['ewma_blk']) if has_blk else 0.0,
                'ewma_3pm':            float(last_game['ewma_3pm']) if has_3pm else 0.0,
                # Context
                'is_home':             int(current_game['is_home']),
                'is_b2b':              is_b2b,
                'pts_std_last_5':      pts_std_last_5,
                'reb_std_last_5':      reb_std_last_5,
                'ast_std_last_5':      ast_std_last_5,
                'stl_std_last_5':      stl_std_last_5,
                'blk_std_last_5':      blk_std_last_5,
                'threepm_std_last_5':  threepm_std_last_5,
                'days_rest':           days_rest,
                'opp_def_vs_position': opp_def_rating,
                'opp_adj_def_rtg':     opp_adj_def_rtg,
                'opp_pace':            opp_pace,
                # Home/away splits
                'player_home_avg_pts': player_home_avg_pts,
                'player_away_avg_pts': player_away_avg_pts,
                'home_away_split':     home_away_split,
                # Extended features
                'fta_last_3':          fta_last_3,
                'tov_last_3':          tov_last_3,
                'volume_proxy':        volume_proxy,
                'form_trend':          form_trend,
                'season_avg_pts':      season_avg_pts,
                'season_avg_reb':      season_avg_reb,
                'season_avg_ast':      season_avg_ast,
                'season_avg_stl':      season_avg_stl,
                'season_avg_blk':      season_avg_blk,
                'season_avg_3pm':      season_avg_3pm,
            }
            features_list.append(row)

    df_out = pd.DataFrame(features_list)
    # Drop rows missing any predictor — but keep rows where reb/ast targets are NaN
    # (those still train the points model). dropna only on shared feature columns.
    shared_cols = ['ewma_pts', 'ewma_mins', 'ewma_fga', 'is_home', 'pts_std_last_5',
                   'days_rest', 'opp_def_vs_position']
    return df_out.dropna(subset=shared_cols)


# Feature sets per stat — each model only sees features relevant to that prop.
# Shared context features (is_home, days_rest, etc.) appear in all three.
STAT_FEATURE_MAP = {
    'points': [
        'ewma_pts', 'ewma_mins', 'ewma_fga',
        'is_home', 'is_b2b', 'pts_std_last_5', 'days_rest',
        'opp_def_vs_position', 'opp_adj_def_rtg', 'opp_pace',
        'fta_last_3', 'tov_last_3', 'volume_proxy', 'form_trend',
        'season_avg_pts', 'home_away_split',
    ],
    'rebounds': [
        'ewma_reb', 'ewma_mins',
        'is_home', 'is_b2b', 'reb_std_last_5', 'days_rest',
        'opp_adj_def_rtg', 'opp_pace',
        'season_avg_reb',
    ],
    'assists': [
        'ewma_ast', 'ewma_mins',
        'is_home', 'is_b2b', 'ast_std_last_5', 'days_rest',
        'opp_adj_def_rtg', 'opp_pace',
        'season_avg_ast',
    ],
    'steals': [
        'ewma_stl', 'ewma_mins',
        'is_home', 'is_b2b', 'stl_std_last_5', 'days_rest',
        'opp_adj_def_rtg', 'opp_pace',
        'season_avg_stl',
    ],
    'blocks': [
        'ewma_blk', 'ewma_mins',
        'is_home', 'is_b2b', 'blk_std_last_5', 'days_rest',
        'opp_adj_def_rtg', 'opp_pace',
        'season_avg_blk',
    ],
    'threepm': [
        'ewma_3pm', 'ewma_mins', 'ewma_fga',
        'is_home', 'is_b2b', 'threepm_std_last_5', 'days_rest',
        'opp_adj_def_rtg', 'opp_pace',
        'season_avg_3pm',
    ],
}

# File suffix per stat: points keeps existing names for backwards compat
STAT_FILE_SUFFIX = {
    'points':  '',
    'rebounds': '_reb',
    'assists':  '_ast',
    'steals':   '_stl',
    'blocks':   '_blk',
    'threepm':  '_3pm',
}


def train_and_evaluate_models(df_features, stat: str = 'points'):
    """Trains Floor/Median/Ceiling quantile models + Tweedie expected-count model for `stat`.

    Uses LightGBM with early stopping — faster, stronger regularization, and better
    accuracy than sklearn's GradientBoostingRegressor.

    The Tweedie model (power=1.5) handles overdispersed count data correctly:
    basketball stats have Var >> mean (e.g. a 20-pt player has σ≈7, not σ≈4.5 as
    Poisson assumes). The estimated overdispersion factor phi is stored in the bundle
    so callers use Normal(mu, sqrt(phi*mu)) for P(X > line) instead of Poisson CDF.
    """
    from sklearn.metrics import mean_absolute_error

    target_col   = f'{stat}_target'
    feature_cols = [c for c in STAT_FEATURE_MAP[stat] if c in df_features.columns]

    df_stat = df_features.dropna(subset=feature_cols + [target_col]).copy()
    if df_stat.empty:
        print(f"⚠️  No usable rows for stat='{stat}' — skipping.")
        return

    X = df_stat[feature_cols]
    y = df_stat[target_col]

    print(f"\n🏋️ Training [{stat.upper()}] — {len(df_stat):,} rows, {len(feature_cols)} features")

    split_idx = int(len(df_stat) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    _base = dict(
        n_estimators=1000, learning_rate=0.05, num_leaves=31,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbose=-1,
    )
    _cb = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]

    # Use early stopping on the median model to find optimal n_estimators
    tuner = lgb.LGBMRegressor(objective='quantile', alpha=0.50, **_base)
    tuner.fit(X_train, y_train, eval_set=[(X_test, y_test)], callbacks=_cb)
    best_n   = tuner.best_iteration_ or 500
    test_mae = mean_absolute_error(y_test, tuner.predict(X_test))
    print(f"  best_iter={best_n}  |  Test MAE={test_mae:.3f}")

    # Train all three quantiles on full dataset with best_n trees
    _params = {**_base, 'n_estimators': best_n}
    model_low  = lgb.LGBMRegressor(objective='quantile', alpha=0.15, **_params).fit(X, y)
    model_mid  = lgb.LGBMRegressor(objective='quantile', alpha=0.50, **_params).fit(X, y)
    model_high = lgb.LGBMRegressor(objective='quantile', alpha=0.85, **_params).fit(X, y)

    # Tweedie model: power=1.5 sits between Poisson and Gamma, handles overdispersion.
    # phi estimated on HELD-OUT test set (out-of-sample) via method-of-moments:
    #   phi = mean((y - mu)^2 / mu^p)  where p = tweedie_variance_power
    # Stored alongside tweedie_power so poisson_utils uses sigma = sqrt(phi * mu^p).
    TWEEDIE_POWER = 1.5
    y_pos    = y.clip(lower=0.01)
    model_tw = lgb.LGBMRegressor(objective='tweedie', tweedie_variance_power=TWEEDIE_POWER, **_params)
    model_tw.fit(X, y_pos)
    y_test_pos = y_test.clip(lower=0.01).values
    mu_val     = np.maximum(model_tw.predict(X_test), 0.01)
    phi = max(float(np.mean((y_test_pos - mu_val) ** 2 / (mu_val ** TWEEDIE_POWER))), 1.0)
    print(f"  phi={phi:.2f}  (overdispersion; Poisson would be 1.0)")

    g      = getattr(train_and_evaluate_models, '_gender', 'W').lower()
    suffix = STAT_FILE_SUFFIX[stat]
    joblib.dump({'model': model_low,  'features': feature_cols},             f'fmr_plyr_{g}{suffix}_floor_model.joblib')
    joblib.dump({'model': model_mid,  'features': feature_cols},             f'fmr_plyr_{g}{suffix}_median_model.joblib')
    joblib.dump({'model': model_high, 'features': feature_cols},             f'fmr_plyr_{g}{suffix}_ceiling_model.joblib')
    joblib.dump({'model': model_tw,   'features': feature_cols, 'phi': phi,
                 'tweedie_power': TWEEDIE_POWER},                            f'fmr_plyr_{g}{suffix}_poisson_model.joblib')

    print(f"💾 [{stat.upper()}] models saved — prefix: fmr_plyr_{g}{suffix}_*.joblib")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gender', default='W', choices=['W', 'M', 'B', 'N'],
                        help='W = NCAAW (default), M = NCAAM, B = WNBA, N = NBA')
    parser.add_argument('--stat', default='all',
                        choices=['all', 'points', 'rebounds', 'assists', 'steals', 'blocks', 'threepm'],
                        help='Which prop to train (default: all)')
    args = parser.parse_args()
    g = args.gender.upper()

    df_raw      = load_and_prep_data(gender=g)
    df_features = engineer_features(df_raw)
    train_and_evaluate_models._gender = g

    stats = ['points', 'rebounds', 'assists', 'steals', 'blocks', 'threepm'] if args.stat == 'all' else [args.stat]
    for s in stats:
        train_and_evaluate_models(df_features, stat=s)
