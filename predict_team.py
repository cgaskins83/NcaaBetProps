# predict_team.py
import sqlite3
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_score, RandomizedSearchCV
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
    """The AI's Brain: EWMA, Positional Defense, Home/Away, Rest."""
    print("🧠 Engineering advanced player features (EWMA, Positional Def, Rest)...")
    # Defensive guard: ensure game_date is datetime regardless of call path.
    # load_and_prep_data() converts it, but direct calls may pass string dates.
    df = df.copy()
    df['game_date'] = pd.to_datetime(df['game_date'], format='mixed')

    # FIX: is_home now read directly from DB column set by scraper.py.
    # Original string-parsing approach ('opponent'.startswith('@')) was always
    # returning 1 because scraper's team_cleaner strips '@' before saving.
    if 'is_home' not in df.columns:
        # Graceful fallback if running against old data without the column
        df['is_home'] = 0
        print("⚠️  is_home column not found — defaulting to 0. Re-run seed_db.py to fix.")

    # Tournament override: neutral site games have no home court advantage.
    # is_home in the DB for tournament games reflects seeding/bracket position,
    # not actual home court — zero it out so the model does not learn a false signal.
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

    features_list = []

    for player, p_data in df.groupby('player_name'):
        p_data = p_data.sort_values('game_date').copy()
        if len(p_data) < 5:
            continue

        player_position = p_data.iloc[0]['position'] if 'position' in df.columns else None

        # EWMA for the player's entire history (shift applied in loop below)
        # FIX: shift(1) so current game is never included in its own EWMA.
        # Original computed EWMA on full history then used last_game[ewma],
        # which included the current game's value — subtle future leakage.
        p_data['ewma_pts']  = p_data['points'].shift(1).ewm(span=5, adjust=False).mean()
        p_data['ewma_mins'] = p_data['minutes'].shift(1).ewm(span=5, adjust=False).mean()
        p_data['ewma_fga']  = p_data['fga'].shift(1).ewm(span=5, adjust=False).mean()

        for i in range(5, len(p_data)):
            current_game = p_data.iloc[i]
            history      = p_data.iloc[:i]
            last_game    = history.iloc[-1]  # EWMA snapshot before tip-off

            last_5 = history.tail(5)
            pts_std_last_5 = last_5['points'].std()
            if pd.isna(pts_std_last_5):
                pts_std_last_5 = 0

            days_rest = (current_game['game_date'] - history.iloc[-1]['game_date']).days

            opp_def_rating = get_opponent_defense_vs_position(
                opponent_name=current_game['opponent'],
                position=player_position,
                df=history
            )

            features_list.append({
                'points_target':     current_game['points'],
                'ewma_pts':          last_game['ewma_pts'],
                'ewma_mins':         last_game['ewma_mins'],
                'ewma_fga':          last_game['ewma_fga'],
                'is_home':           current_game['is_home'],   # from DB, not string parsing
                'pts_std_last_5':    pts_std_last_5,
                'days_rest':         days_rest,
                'opp_def_vs_position': opp_def_rating
            })

    return pd.DataFrame(features_list).dropna()


def train_and_evaluate_models(df_features):
    """Tunes hyperparameters and trains the Quantile Prop Models."""
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import mean_absolute_error
    print("🏋️ Tuning Hyperparameters (The AI is testing itself)...")

    feature_cols = [c for c in df_features.columns if c != 'points_target']
    X = df_features[feature_cols]
    y = df_features['points_target']

    # FIX: chronological train/test split — original used random shuffle
    # which leaked future game outcomes into the training set
    split_idx = int(len(df_features) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # FIX: TimeSeriesSplit instead of random KFold (cv=3)
    tscv = TimeSeriesSplit(n_splits=5)

    base_model = GradientBoostingRegressor(loss='quantile', alpha=0.50)
    param_grid = {
        'n_estimators':  [100, 150, 200],
        'learning_rate': [0.05, 0.1, 0.15],
        'max_depth':     [2, 3, 4]
    }

    search = RandomizedSearchCV(
        base_model, param_grid, n_iter=10, cv=tscv,
        scoring='neg_mean_absolute_error', random_state=42
    )
    search.fit(X_train, y_train)

    best_params = search.best_params_
    test_mae = mean_absolute_error(y_test, search.best_estimator_.predict(X_test))
    print(f"✅ Optimal Math Found: {best_params}")
    print(f"📊 CV MAE (train):  {-search.best_score_:.2f} points")
    print(f"📊 Test MAE (held-out): {test_mae:.2f} points")

    print("🏗️ Building the Floor, Median, and Ceiling models...")
    # FIX: wider quantile range — 0.15/0.85 captures true edge cases better
    # than the tighter 0.25/0.75 which underestimates blowup/blowout games
    model_low  = GradientBoostingRegressor(loss='quantile', alpha=0.15, **best_params).fit(X, y)
    model_mid  = GradientBoostingRegressor(loss='quantile', alpha=0.50, **best_params).fit(X, y)
    model_high = GradientBoostingRegressor(loss='quantile', alpha=0.85, **best_params).fit(X, y)

    # FIX: save feature list alongside each model so Streamlit never guesses column order
    bundle_low  = {'model': model_low,  'features': feature_cols}
    bundle_mid  = {'model': model_mid,  'features': feature_cols}
    bundle_high = {'model': model_high, 'features': feature_cols}

    g = getattr(train_and_evaluate_models, '_gender', 'W')
    joblib.dump(bundle_low,  f'fmr_plyr_{g.lower()}_floor_model.joblib')
    joblib.dump(bundle_mid,  f'fmr_plyr_{g.lower()}_median_model.joblib')
    joblib.dump(bundle_high, f'fmr_plyr_{g.lower()}_ceiling_model.joblib')

    print(f"💾 Advanced FMR PLYR [{g}] Models saved to disk!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gender', default='W', choices=['W', 'M'],
                        help='W = womens (default), M = mens')
    args = parser.parse_args()
    g = args.gender.upper()

    df_raw = load_and_prep_data(gender=g)
    df_features = engineer_features(df_raw)
    train_and_evaluate_models._gender = g   # pass gender to save step
    train_and_evaluate_models(df_features)
