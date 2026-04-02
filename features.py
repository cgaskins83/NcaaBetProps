# features.py
import sqlite3
import pandas as pd
import numpy as np
import logging
import sys

# Logging setup
root = logging.getLogger()
if not root.handlers:
    root.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    root.addHandler(handler)

DB_NAME = "ncaa_wbk_props.db"

# Only drop rows missing these columns — much more surgical than blanket dropna()
REQUIRED_COLS = [
    'player_name', 'game_date', 'points', 'minutes',
    'fga', 'fta', 'tov', 'opponent',
]


def load_raw_data(gender: str = None) -> pd.DataFrame:
    """
    Loads player_logs and LEFT JOINs the games table to pull in
    home_team/away_team — the source of truth for is_home.
    Falls back to plain SELECT if games table doesn't exist yet.

    Args:
        gender: 'W' for womens, 'M' for mens, None for all rows.
                Always filter by gender when training — cross-gender
                opponent defense ratings are meaningless.
    """
    try:
        with sqlite3.connect(DB_NAME) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='games'"
            )
            games_exists = cursor.fetchone() is not None

            if games_exists:
                query = """
                    SELECT
                        pl.*,
                        g.home_team,
                        g.away_team,
                        g.home_score,
                        g.away_score,
                        CASE
                            WHEN pl.team_name = g.home_team THEN 1
                            ELSE 0
                        END AS is_home_derived
                    FROM player_logs pl
                    LEFT JOIN games g ON pl.game_id = g.game_id
                    ORDER BY pl.game_date ASC
                """
                logging.info("🔗 Loading player_logs with games JOIN")
            else:
                query = "SELECT * FROM player_logs ORDER BY game_date ASC"
                logging.warning("⚠️  games table not found — loading player_logs only")

            df = pd.read_sql_query(query, conn)

            # Gender filter — applied after load so JOIN logic is unchanged
            if gender is not None:
                gender_upper = gender.upper()
                if 'gender' in df.columns:
                    df = df[df['gender'] == gender_upper].copy()
                    logging.info(f"🔍 Gender filter applied: {gender_upper} ({len(df)} rows)")
                else:
                    logging.warning("⚠️  gender column not in DB — run database.py to migrate")

            # Use DB is_home if populated, otherwise fall back to JOIN-derived value
            if 'is_home' in df.columns and df['is_home'].notna().mean() > 0.5:
                pass  # already good from backfill
            elif 'is_home_derived' in df.columns:
                df['is_home'] = df['is_home_derived']

            logging.info(f"📦 Loaded {len(df)} rows from database")
            return df

    except Exception as e:
        logging.error(f"Error loading data: {e}")
        return pd.DataFrame()


def _add_player_id(df: pd.DataFrame) -> pd.DataFrame:
    """Generates a stable player_id from player_name if not already in DB."""
    if 'player_id' not in df.columns or df['player_id'].isna().all():
        name_to_id = {name: idx for idx, name in enumerate(df['player_name'].unique())}
        df['player_id'] = df['player_name'].map(name_to_id)
        logging.info(f"🆔 Generated player_id for {len(name_to_id)} unique players")
    return df


def _add_days_rest(df: pd.DataFrame) -> pd.DataFrame:
    """Days between games per player. Clips at 10, defaults to 3 for first game."""
    if 'days_rest' in df.columns and df['days_rest'].notna().mean() > 0.5:
        return df
    df = df.sort_values(['player_id', 'game_date'])
    df['game_date_dt'] = pd.to_datetime(df['game_date'], format='mixed')
    df['days_rest'] = (
        df.groupby('player_id')['game_date_dt']
        .diff().dt.days
        .fillna(3).clip(upper=10).astype(float)
    )
    return df


def _add_game_pace(df: pd.DataFrame) -> pd.DataFrame:
    """Estimates game pace as combined team FGA — proxy for possessions."""
    if 'game_pace' in df.columns and df['game_pace'].notna().mean() > 0.5:
        return df
    if 'fga' in df.columns and 'game_id' in df.columns and 'team_name' in df.columns:
        pace = df.groupby(['game_id', 'team_name'])['fga'].sum().reset_index(name='team_fga')
        game_pace = pace.groupby('game_id')['team_fga'].sum().reset_index(name='game_pace')
        df = df.merge(game_pace, on='game_id', how='left')
        logging.info("⚡ Computed game_pace from combined team FGA")
    else:
        df['game_pace'] = np.nan
    return df


def _add_position_defense(df: pd.DataFrame) -> pd.DataFrame:
    """
    Position-adjusted defensive rating: points allowed per position per opponent
    over the last 5 games. Skips gracefully if no position column.
    """
    if 'position' not in df.columns or df['position'].isna().mean() > 0.5:
        logging.warning("⚠️  position data insufficient — skipping position-adjusted defense")
        return df

    pos_scores = df.groupby(['game_id', 'opponent', 'position'])['points'].sum().reset_index()
    pos_scores = pos_scores.sort_values(['opponent', 'position', 'game_id'])
    pos_scores['opp_def_rating'] = (
        pos_scores.groupby(['opponent', 'position'])['points']
        .transform(lambda x: x.shift(1).rolling(window=5, min_periods=1).mean())
    )
    df = df.merge(
        pos_scores[['game_id', 'opponent', 'position', 'opp_def_rating']],
        on=['game_id', 'opponent', 'position'], how='left'
    )
    logging.info("🛡️  Added position-adjusted defensive ratings")
    return df


def _add_season_averages(df: pd.DataFrame) -> pd.DataFrame:
    """Expanding season-to-date averages with no future leakage."""
    df = df.sort_values(['player_id', 'game_date'])
    for stat in ['points', 'minutes', 'fga']:
        col = f'season_avg_{stat}'
        if col not in df.columns:
            df[col] = (
                df.groupby('player_id')[stat]
                .transform(lambda x: x.shift(1).expanding().mean())
            )
    logging.info("📅 Added season-to-date expanding averages")
    return df


def build_player_features(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    logging.info("⚙️  Calculating rolling averages & Defense Factor...")

    # Enrich with new contextual columns
    df = _add_player_id(df)

    # ------------------------------------------------------------------ #
    # ORIGINAL: Defense Factor (preserved exactly)                        #
    # Gender-aware: opp_defense computed within-gender only.              #
    # Cross-gender defense ratings are meaningless — a mens team's        #
    # points-allowed tells us nothing about a womens player's scoring.    #
    # ------------------------------------------------------------------ #
    team_scores = df.groupby(
        ['game_id', 'team_name', 'game_date']
    )['points'].sum().reset_index(name='team_score')

    matchups = team_scores.merge(team_scores, on='game_id', suffixes=('', '_opp'))
    matchups = matchups[matchups['team_name'] != matchups['team_name_opp']].copy()
    matchups = matchups.rename(columns={'team_score_opp': 'points_allowed'})
    matchups = matchups.sort_values(by=['team_name', 'game_date']).reset_index(drop=True)
    matchups['team_points_allowed_last_5'] = matchups.groupby('team_name')['points_allowed'].transform(
        lambda x: x.shift(1).rolling(window=5, min_periods=1).mean()
    )

    defensive_stats = matchups[['game_id', 'team_name', 'team_points_allowed_last_5']].copy()
    defensive_stats = defensive_stats.rename(columns={
        'team_name': 'opponent',
        'team_points_allowed_last_5': 'opp_points_allowed_last_5'
    })
    df = df.merge(defensive_stats, on=['game_id', 'opponent'], how='left')

    # ------------------------------------------------------------------ #
    # NEW: Additional features                                            #
    # ------------------------------------------------------------------ #
    df = _add_position_defense(df)
    df = _add_game_pace(df)
    df = _add_days_rest(df)
    df = _add_season_averages(df)

    # Improved usage proxy — includes FTA and TOV if available
    fta_col = 'fta_last_3' if 'fta_last_3' in df.columns else None
    tov_col = 'tov_last_3' if 'tov_last_3' in df.columns else None

    # ------------------------------------------------------------------ #
    # ORIGINAL: Rolling averages (preserved exactly)                      #
    # ------------------------------------------------------------------ #
    df = df.sort_values(by=['player_name', 'game_date']).reset_index(drop=True)
    stat_columns = ['points', 'rebounds', 'assists', 'minutes', 'fga', 'fta', 'tov']
    grouped = df.groupby('player_name')

    for stat in stat_columns:
        df[f'{stat}_last_3'] = grouped[stat].transform(
            lambda x: x.shift(1).rolling(window=3, min_periods=1).mean()
        )
        df[f'{stat}_last_5'] = grouped[stat].transform(
            lambda x: x.shift(1).rolling(window=5, min_periods=1).mean()
        )

    # Improved usage proxy (now rolling columns exist)
    if fta_col and tov_col:
        df['usg_proxy'] = (
            df['fga_last_3'] + 0.44 * df['fta_last_3'] + df['tov_last_3']
        ) / (df['minutes_last_3'] + 1)
    else:
        df['usg_proxy'] = df['fga_last_3'] / (df['minutes_last_3'] + 1)

    # Volume and form trend features
    df['volume_proxy'] = df['usg_proxy'] * df['minutes_last_3']
    min_last3 = df['minutes_last_3'].replace(0, np.nan)
    min_last5 = df['minutes_last_5'].replace(0, np.nan)
    df['form_trend'] = (
        df['points_last_3'] / min_last3 - df['points_last_5'] / min_last5
    ).fillna(0)

    # ------------------------------------------------------------------ #
    # FIX: Surgical dropna — only required columns, not blanket           #
    # Original df.dropna() was silently deleting thousands of valid rows  #
    # ------------------------------------------------------------------ #
    rows_before = len(df)
    rolling_cols = [f'{s}_last_3' for s in stat_columns] + \
                   [f'{s}_last_5' for s in stat_columns]
    required = REQUIRED_COLS + rolling_cols + ['opp_points_allowed_last_5']
    drop_on = [c for c in required if c in df.columns]
    df_clean = df.dropna(subset=drop_on).copy()

    rows_dropped = rows_before - len(df_clean)
    logging.info(
        f"🧹 Surgical dropna: removed {rows_dropped} rows "
        f"({rows_before} → {len(df_clean)})"
    )

    # ORIGINAL: Round rolling columns (preserved exactly)
    for col in df_clean.columns:
        if 'last_' in col:
            df_clean[col] = df_clean[col].round(1)

    logging.info(f"✅ Feature Engineering complete. Final dataset shape: {df_clean.shape}")
    return df_clean


if __name__ == "__main__":
    raw_df = load_raw_data()
    if not raw_df.empty:
        features_df = build_player_features(raw_df)
        print("\n--- NEW DEFENSE FACTOR PREVIEW ---")
        print(features_df[['player_name', 'opponent', 'points', 'opp_points_allowed_last_5']].head())
        new_cols = ['is_home', 'days_rest', 'game_pace', 'season_avg_points', 'opp_def_rating']
        available = [c for c in new_cols if c in features_df.columns]
        if available:
            print("\n--- NEW ENGINEERED FEATURES PREVIEW ---")
            print(features_df[['player_name'] + available].head(10))
