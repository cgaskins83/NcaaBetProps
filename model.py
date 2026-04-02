# model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from features import load_raw_data, build_player_features
import logging
import sys

# Try to import XGBoost; fall back to RandomForest if not installed
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logging.warning("XGBoost not installed — using RandomForest. Install: pip install xgboost")

# Logging setup
root = logging.getLogger()
if not root.handlers:
    root.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    root.addHandler(handler)


def get_feature_cols(df: pd.DataFrame) -> list:
    """
    Returns feature columns to use for training.
    Original 7 features always included; new optional features added
    only if present and >50% populated — never crashes on missing columns.
    """
    base_features = [
        'minutes_last_3', 'minutes_last_5',
        'points_last_3', 'points_last_5',
        'fga_last_3', 'usg_proxy',
        'opp_points_allowed_last_5',
    ]
    optional_features = [
        'is_home', 'days_rest', 'season_avg_points',
        'volume_proxy', 'form_trend', 'fta_last_3', 'tov_last_3',
        'game_pace', 'opp_def_rating',
    ]
    available_optional = [
        col for col in optional_features
        if col in df.columns and df[col].notna().mean() > 0.5
    ]
    return base_features + available_optional


def build_model():
    """Returns the best available model with sensible hyperparameters."""
    if XGBOOST_AVAILABLE:
        logging.info("🚀 Using XGBoost Regressor")
        return XGBRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=-1, verbosity=0,
        )
    else:
        logging.info("🌲 Using RandomForest Regressor")
        return RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)


def tune_hyperparameters(model, X_train, y_train, tscv):
    """Optional hyperparameter search. Returns best estimator."""
    logging.info("🔍 Tuning hyperparameters...")
    if XGBOOST_AVAILABLE:
        param_grid = {
            'n_estimators': [300, 500, 800],
            'learning_rate': [0.03, 0.05, 0.1],
            'max_depth': [4, 5, 6],
            'subsample': [0.7, 0.8, 0.9],
            'colsample_bytree': [0.7, 0.8],
        }
    else:
        param_grid = {
            'n_estimators': [200, 500, 1000],
            'max_depth': [4, 6, 8, None],
            'min_samples_leaf': [1, 2, 5],
        }
    search = RandomizedSearchCV(
        model, param_grid, n_iter=20, cv=tscv,
        scoring='neg_mean_absolute_error', random_state=42, n_jobs=-1, verbose=0,
    )
    search.fit(X_train, y_train)
    logging.info(f"✅ Best CV MAE from tuning: {-search.best_score_:.2f} points")
    logging.info(f"   Best params: {search.best_params_}")
    return search.best_estimator_


def train_points_model(tune: bool = False, gender: str = 'W'):
    """
    Main training pipeline.
    gender='W' trains the womens model, gender='M' trains the mens model.
    Each saves to separate .joblib files so neither overwrites the other.
    tune=True runs RandomizedSearchCV for better hyperparameters (slower).
    """
    gender = gender.upper()
    logging.info(f"🧠 Loading data and building features [{gender}]...")
    raw_df = load_raw_data(gender=gender)
    df = build_player_features(raw_df)

    if df.empty:
        logging.error("No data available for training.")
        return

    # Create usage proxy after rolling columns are built
    df['usg_proxy'] = df['fga_last_3'] / (df['minutes_last_3'] + 1)

    feature_cols = get_feature_cols(df)
    logging.info(f"📋 Using {len(feature_cols)} features: {feature_cols}")

    model_data = df.dropna(subset=feature_cols + ['points']).copy()
    X = model_data[feature_cols]
    y = model_data['points']

    logging.info(f"🏀 Training model on {len(model_data)} player games...")

    # ------------------------------------------------------------------ #
    # FIX: Chronological train/test split — no future data leakage        #
    # Original used random shuffle which leaked future games into training #
    # ------------------------------------------------------------------ #
    if 'game_date' in model_data.columns:
        logging.info("📅 Using chronological train/test split (no data leakage)")
        model_data_sorted = model_data.sort_values('game_date')
        X = model_data_sorted[feature_cols]
        y = model_data_sorted['points']
        split_idx = int(len(model_data_sorted) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    else:
        logging.info("🔀 Falling back to random split (no game_date column)")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    # Time-series cross-validation for robust accuracy estimate
    tscv = TimeSeriesSplit(n_splits=5)
    base_model = build_model()

    logging.info("📊 Running 5-fold time-series cross-validation...")
    cv_scores = cross_val_score(
        base_model, X_train, y_train,
        cv=tscv, scoring='neg_mean_absolute_error', n_jobs=-1,
    )
    cv_mae_mean = -cv_scores.mean()
    cv_mae_std  = cv_scores.std()
    logging.info(f"📈 CV MAE: {cv_mae_mean:.2f} ± {cv_mae_std:.2f} points")

    if tune:
        model = tune_hyperparameters(base_model, X_train, y_train, tscv)
    else:
        model = base_model
        model.fit(X_train, y_train)

    # Final evaluation on held-out test set
    predictions = model.predict(X_test)
    error = mean_absolute_error(y_test, predictions)

    logging.info(f"✅ Training Complete!")
    logging.info(f"📊 Mean Absolute Error:  {error:.2f} points")
    logging.info(f"📊 Cross-Val MAE:        {cv_mae_mean:.2f} ± {cv_mae_std:.2f} points")

    # Feature importance
    if hasattr(model, 'feature_importances_'):
        importances = pd.Series(model.feature_importances_, index=feature_cols)
        top = importances.sort_values(ascending=False).head(10)
        logging.info("🏆 Top feature importances:")
        for feat, imp in top.items():
            logging.info(f"   {feat:<30} {imp:.4f}")

    # ORIGINAL: sample predictions vs reality (preserved exactly)
    results = X_test.copy()
    results['Actual_Points'] = y_test
    results['Predicted']     = predictions.round(1)
    results['Missed_By']     = abs(results['Actual_Points'] - results['Predicted'])

    print("\n--- THE FINAL EXAM: PREDICTIONS VS REALITY ---")
    print(results[['Actual_Points', 'Predicted', 'Missed_By']].head(10))

    # Save model with gender-specific filename so W and M never overwrite each other
    suffix = gender.upper()
    import joblib, os
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'model_{suffix}.joblib')
    bundle = {'model': model, 'features': feature_cols, 'gender': suffix}
    joblib.dump(bundle, out_path)
    logging.info(f"💾 Model saved → {out_path}")

    return model


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gender', default='W', choices=['W', 'M'],
                        help='W = womens (default), M = mens')
    parser.add_argument('--tune', action='store_true',
                        help='Run hyperparameter search (slower)')
    args = parser.parse_args()
    train_points_model(tune=args.tune, gender=args.gender)
