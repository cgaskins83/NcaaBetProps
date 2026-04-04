# predict_matchup.py
import sqlite3
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error
import joblib
import warnings

warnings.filterwarnings('ignore')


def load_and_engineer_team_data(db_path="ncaa_wbk_props.db", gender: str = "W"):
    gender = gender.upper()
    print(f"📡 Loading database and calculating Advanced Team Metrics [{gender}]...")

    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM player_logs", conn)
    conn.close()

    # Gender filter — mens and womens have different scoring levels and pace.
    # Mixed training produces a model that's wrong for both.
    if 'gender' in df.columns:
        df = df[df['gender'] == gender].copy()
        print(f"🔍 Gender filter: {gender} — {len(df):,} rows")
    else:
        print("⚠️  gender column missing — training on all rows. Run database.py to migrate.")

    df['game_date'] = pd.to_datetime(df['game_date'], format='mixed')

    # is_home from DB column
    if 'is_home' not in df.columns or df['is_home'].isna().all():
        print("⚠️  is_home not in DB — defaulting to 0. Run backfill_db.py to fix.")
        df['is_home'] = 0
    else:
        df['is_home'] = df['is_home'].fillna(0).astype(int)

    df['clean_opponent'] = df['opponent'].str.strip()

    # ------------------------------------------------------------------ #
    # 1. Roll up player stats into Team Box Scores (original, preserved)  #
    # ------------------------------------------------------------------ #
    team_games = df.groupby(
        ['game_id', 'game_date', 'team_name', 'clean_opponent', 'is_home']
    ).agg(
        team_pts=('points', 'sum'),
        team_fga=('fga',    'sum'),
        team_fta=('fta',    'sum'),
        team_tov=('tov',    'sum')
    ).reset_index()

    # 2. Possessions & Raw Ratings (original, preserved)
    team_games['possessions'] = (
        team_games['team_fga']
        + (0.44 * team_games['team_fta'])
        + team_games['team_tov']
    )
    # Guard against division by zero
    team_games['raw_off_rtg'] = np.where(
        team_games['possessions'] > 0,
        (team_games['team_pts'] / team_games['possessions']) * 100,
        np.nan
    )

    # Merge opponent stats for defensive rating (original, preserved)
    opp_stats = team_games[
        ['game_id', 'team_name', 'team_pts', 'raw_off_rtg']
    ].rename(columns={
        'team_name':   'clean_opponent',
        'team_pts':    'opp_pts',
        'raw_off_rtg': 'raw_def_rtg'
    })
    team_games = pd.merge(
        team_games, opp_stats, on=['game_id', 'clean_opponent'], how='inner'
    )
    team_games['margin'] = team_games['team_pts'] - team_games['opp_pts']
    team_games = team_games.sort_values(
        by=['team_name', 'game_date']
    ).reset_index(drop=True)

    league_avg_rtg = team_games['raw_off_rtg'].mean()

    # ------------------------------------------------------------------ #
    # PASS 1 & 2: Rolling ratings + KenPom adjustment (original, preserved)
    # ------------------------------------------------------------------ #
    print("🧠 PASS 1: Calculating Baseline Rolling Ratings...")
    team_games['rolling_raw_off'] = team_games.groupby('team_name')['raw_off_rtg'].transform(
        lambda x: x.ewm(span=5, adjust=False).mean().shift(1)
    )
    team_games['rolling_raw_def'] = team_games.groupby('team_name')['raw_def_rtg'].transform(
        lambda x: x.ewm(span=5, adjust=False).mean().shift(1)
    )

    opp_rolling = team_games[
        ['game_id', 'team_name', 'rolling_raw_off', 'rolling_raw_def']
    ].rename(columns={
        'team_name':       'clean_opponent',
        'rolling_raw_off': 'opp_rolling_off',
        'rolling_raw_def': 'opp_rolling_def'
    })
    team_games = pd.merge(
        team_games, opp_rolling, on=['game_id', 'clean_opponent'], how='left'
    )
    team_games['opp_rolling_off'] = team_games['opp_rolling_off'].fillna(league_avg_rtg)
    team_games['opp_rolling_def'] = team_games['opp_rolling_def'].fillna(league_avg_rtg)

    print("⚖️ PASS 2: Applying Opponent Adjustments (Strength of Schedule)...")
    team_games['adj_off_rtg'] = (
        team_games['raw_off_rtg'] + (league_avg_rtg - team_games['opp_rolling_def'])
    )
    team_games['adj_def_rtg'] = (
        team_games['raw_def_rtg'] + (league_avg_rtg - team_games['opp_rolling_off'])
    )

    # ------------------------------------------------------------------ #
    # PASS 3: Build EWMA features per team                                #
    # ------------------------------------------------------------------ #
    print("⚙️ PASS 3: Engineering Final Features & Rest Disparity...")

    for team, grp in team_games.groupby('team_name'):
        idx = grp.index
        team_games.loc[idx, 'ewma_adj_off'] = (
            grp['adj_off_rtg'].shift(1).ewm(span=5, adjust=False).mean().values
        )
        team_games.loc[idx, 'ewma_adj_def'] = (
            grp['adj_def_rtg'].shift(1).ewm(span=5, adjust=False).mean().values
        )
        team_games.loc[idx, 'ewma_pace'] = (
            grp['possessions'].shift(1).ewm(span=5, adjust=False).mean().values
        )
        team_games.loc[idx, 'days_rest'] = (
            grp['game_date'].diff().dt.days.fillna(7).clip(upper=7).values
        )

    # ------------------------------------------------------------------ #
    # FIX: Build ONE row per game using HOME vs AWAY differential features#
    #                                                                      #
    # Previous approach kept only home team rows → is_home always 1 →    #
    # model never learned home court value (0.0000 importance).           #
    # team_days_rest also showed 0.0 because home team always had rest    #
    # advantage baked in via the filter with no contrast.                 #
    #                                                                      #
    # New approach: join home and away team stats for the same game into  #
    # a single row of DIFFERENTIAL features. The target is home_margin.   #
    # Home advantage is now captured implicitly — the model learns it     #
    # from the fact that home teams consistently outscore their           #
    # differentials would predict, without needing a constant column.     #
    # ------------------------------------------------------------------ #
    home_games = team_games[team_games['is_home'] == 1].copy()
    away_games = team_games[team_games['is_home'] == 0].copy()

    # Rename away columns for the join
    away_rename = {
        'team_name':    'away_team',
        'ewma_adj_off': 'away_ewma_adj_off',
        'ewma_adj_def': 'away_ewma_adj_def',
        'ewma_pace':    'away_ewma_pace',
        'days_rest':    'away_days_rest',
    }
    away_slim = away_games[
        ['game_id', 'team_name', 'ewma_adj_off', 'ewma_adj_def', 'ewma_pace', 'days_rest']
    ].rename(columns=away_rename)

    matchup_df = pd.merge(
        home_games[['game_id', 'game_date', 'team_name', 'margin',
                    'ewma_adj_off', 'ewma_adj_def', 'ewma_pace', 'days_rest']],
        away_slim,
        on='game_id', how='inner'
    ).dropna()

    # Differential features — relative advantage per dimension
    matchup_df['off_rtg_diff']  = matchup_df['ewma_adj_off']      - matchup_df['away_ewma_adj_off']
    # def_rtg is points ALLOWED — lower = better. away - home = positive when home defends better.
    matchup_df['def_rtg_diff']  = matchup_df['away_ewma_adj_def'] - matchup_df['ewma_adj_def']
    matchup_df['pace_diff']     = matchup_df['ewma_pace']         - matchup_df['away_ewma_pace']
    matchup_df['rest_diff']     = matchup_df['days_rest']         - matchup_df['away_days_rest']

    # Net rating differential — the single most predictive summary statistic.
    # Combines off and def advantage into one number: higher = stronger home team overall.
    # Explicitly encoding this helps the model since off/def are correlated through
    # the KenPom adjustment formula and the model may underweight their combined effect.
    matchup_df['net_rtg_diff']  = matchup_df['off_rtg_diff'] + matchup_df['def_rtg_diff']

    # Absolute ratings — differential alone loses context
    # (5pt edge at 105 vs 100 means more than 5pt edge at 85 vs 80)
    feature_cols = [
        'net_rtg_diff',      # combined home net rating advantage (most predictive)
        'off_rtg_diff',      # home offensive advantage
        'def_rtg_diff',      # home defensive advantage (corrected sign)
        'pace_diff',         # pace mismatch
        'rest_diff',         # rest advantage
        'ewma_adj_off',      # home absolute offense
        'ewma_adj_def',      # home absolute defense
        'away_ewma_adj_off', # away absolute offense
        'away_ewma_adj_def', # away absolute defense
    ]

    matchup_df = matchup_df.rename(columns={'margin': 'target_margin'})
    return matchup_df[['game_date', 'target_margin'] + feature_cols].dropna(), feature_cols


def train_team_model(df_features, feature_cols):
    print("🏋️ Tuning Hyperparameters for the Adjusted Matchup Engine...")

    # Chronological sort — game_date column used for ordering
    df_sorted = df_features.sort_values('game_date').reset_index(drop=True)
    X = df_sorted[feature_cols]
    y = df_sorted['target_margin']

    # Chronological 80/20 split — no future leakage
    split_idx = int(len(df_sorted) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    tscv = TimeSeriesSplit(n_splits=5)

    base_model = GradientBoostingRegressor(loss='huber')
    param_grid = {
        'n_estimators':  [100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth':     [2, 3, 4],
        'alpha':         [0.7, 0.8, 0.9],
    }

    search = RandomizedSearchCV(
        base_model, param_grid, n_iter=30,
        cv=tscv, scoring='neg_mean_absolute_error',
        random_state=42, n_jobs=-1
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    test_mae   = mean_absolute_error(y_test, best_model.predict(X_test))

    print(f"✅ Optimal Math Found: {search.best_params_}")
    print(f"📊 CV MAE (train set):       {-search.best_score_:.1f} pts")
    print(f"📊 Test MAE (held-out):      {test_mae:.1f} pts")

    # Feature importance
    importances = pd.Series(best_model.feature_importances_, index=feature_cols)
    print("\n🏆 Feature importances:")
    for feat, imp in importances.sort_values(ascending=False).items():
        print(f"   {feat:<25} {imp:.4f}")

    # Save model bundled with feature list so inference never guesses column order
    # Save with gender suffix so W and M team models never overwrite each other
    g = getattr(train_team_model, '_gender', 'W').lower()
    model_path = f'fmr_plyr_{g}_team_model.joblib'
    joblib.dump(
        {'model': best_model, 'features': feature_cols},
        model_path
    )
    print(f"\n💾 FMR PLYR [{g.upper()}] Adjusted Matchup Model saved → {model_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gender', default='W', choices=['W', 'M', 'B', 'N'],
                        help='W = NCAAW (default), M = NCAAM, B = WNBA, N = NBA')
    args = parser.parse_args()
    g = args.gender.upper()
    train_team_model._gender = g
    df_features, feature_cols = load_and_engineer_team_data(gender=g)
    train_team_model(df_features, feature_cols)
