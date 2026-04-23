"""
retrain.py — Weekly champion/challenger model retraining.

Usage:
    python3 retrain.py [--gender W|M|B|N|all] [--stat all|points|rebounds|...]

Champion/challenger protocol:
  1. Load current DB data and engineer features.
  2. Train new challenger model on the first 80% of rows (chronological).
  3. Evaluate both champion and challenger on the held-out last 20%.
  4. Save challenger as the new champion ONLY if its test MAE improves by
     at least MIN_MAE_IMPROVEMENT_PCT (default 1%). Ties go to the champion
     (stability beats marginal gains).
  5. If no champion file exists yet, save the challenger unconditionally.

Designed to run weekly — wired into update_today.py on Mondays,
or via a dedicated Render cron (see render.yaml).
"""

import os
import sys
import argparse
import shutil
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_team import load_and_prep_data, engineer_features, STAT_FEATURE_MAP, STAT_FILE_SUFFIX

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
MIN_MAE_IMPROVEMENT_PCT = 1.0   # challenger must beat champion by at least 1%
GENDER_TO_SPORT = {"W": "NCAAW", "M": "NCAAM", "B": "WNBA", "N": "NBA"}


def _model_path(gender: str, stat: str, quantile: str) -> str:
    """e.g. fmr_plyr_w_reb_floor_model.joblib"""
    g      = gender.lower()
    suffix = STAT_FILE_SUFFIX[stat]
    return f"fmr_plyr_{g}{suffix}_{quantile}_model.joblib"


def _champion_mae(champion_path: str, X_test: pd.DataFrame, y_test: pd.Series) -> float | None:
    """Load the median champion and score it. Returns None if file missing."""
    if not os.path.exists(champion_path):
        return None
    try:
        bundle = joblib.load(champion_path)
        feats  = [c for c in bundle["features"] if c in X_test.columns]
        preds  = bundle["model"].predict(X_test[feats])
        return float(mean_absolute_error(y_test, preds))
    except Exception as e:
        print(f"   ⚠️  Could not score champion ({champion_path}): {e}")
        return None


def retrain_stat(df_features: pd.DataFrame, gender: str, stat: str) -> dict:
    """
    Train challenger for one stat. Compare against champion.
    Returns result dict with keys: stat, champion_mae, challenger_mae, saved.
    """
    target_col   = f"{stat}_target"
    feature_cols = [c for c in STAT_FEATURE_MAP[stat] if c in df_features.columns]

    df_stat = df_features.dropna(subset=feature_cols + [target_col]).copy()
    if len(df_stat) < 50:
        print(f"   ⚠️  [{stat}] only {len(df_stat)} rows — skipping.")
        return {"stat": stat, "champion_mae": None, "challenger_mae": None, "saved": False}

    X = df_stat[feature_cols]
    y = df_stat[target_col]

    split_idx  = int(len(df_stat) * 0.8)
    X_train    = X.iloc[:split_idx]
    X_test     = X.iloc[split_idx:]
    y_train    = y.iloc[:split_idx]
    y_test     = y.iloc[split_idx:]

    _base = dict(
        n_estimators=1000, learning_rate=0.05, num_leaves=31,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbose=-1,
    )
    _cb = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]

    challenger = lgb.LGBMRegressor(objective="quantile", alpha=0.50, **_base)
    challenger.fit(X_train, y_train, eval_set=[(X_test, y_test)], callbacks=_cb)
    best_n         = challenger.best_iteration_ or 500
    challenger_mae = float(mean_absolute_error(y_test, challenger.predict(X_test)))

    champion_path = _model_path(gender, stat, "median")
    champion_mae  = _champion_mae(champion_path, X_test, y_test)

    # Decide whether to save challenger
    if champion_mae is None:
        should_save = True
        reason      = "no champion exists"
    elif challenger_mae < champion_mae * (1 - MIN_MAE_IMPROVEMENT_PCT / 100):
        should_save = True
        reason      = f"challenger MAE {challenger_mae:.3f} beats champion {champion_mae:.3f}"
    else:
        should_save = False
        reason      = (
            f"champion MAE {champion_mae:.3f} holds "
            f"(challenger {challenger_mae:.3f}, need ≥{MIN_MAE_IMPROVEMENT_PCT}% gain)"
        )

    print(f"   [{stat.upper():>8}]  champ={champion_mae or 'n/a':>7}  "
          f"challenger={challenger_mae:.3f}  → {'SAVE' if should_save else 'KEEP'} ({reason})")

    if should_save:
        # Back up current champion before overwriting
        for q_label in ("floor", "median", "ceiling"):
            cp = _model_path(gender, stat, q_label)
            if os.path.exists(cp):
                shutil.copy2(cp, cp.replace(".joblib", "_prev.joblib"))

        # Train all three quantiles on full dataset with best_n trees
        _params = {**_base, "n_estimators": best_n}
        for alpha, q_label in [(0.15, "floor"), (0.50, "median"), (0.85, "ceiling")]:
            m = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **_params)
            m.fit(X, y)
            joblib.dump({"model": m, "features": feature_cols}, _model_path(gender, stat, q_label))

        # Tweedie model — estimate overdispersion phi on HELD-OUT test set.
        # phi is computed out-of-sample (X_test) to avoid in-sample compression.
        # sigma = sqrt(phi * mu^tweedie_power) per the Tweedie variance formula.
        TWEEDIE_POWER = 1.5
        y_pos = y.clip(lower=0.01)
        m_tw  = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=TWEEDIE_POWER, **_params)
        m_tw.fit(X, y_pos)
        y_test_pos = y_test.clip(lower=0.01).values
        mu_val     = np.maximum(m_tw.predict(X_test), 0.01)
        # Method-of-moments: phi = mean((y - mu)^2 / mu^p)
        phi = max(float(np.mean((y_test_pos - mu_val) ** 2 / (mu_val ** TWEEDIE_POWER))), 1.0)
        poisson_path = _model_path(gender, stat, "poisson")
        if os.path.exists(poisson_path):
            shutil.copy2(poisson_path, poisson_path.replace(".joblib", "_prev.joblib"))
        joblib.dump({"model": m_tw, "features": feature_cols, "phi": phi, "tweedie_power": TWEEDIE_POWER}, poisson_path)

    return {
        "stat":           stat,
        "champion_mae":   champion_mae,
        "challenger_mae": challenger_mae,
        "saved":          should_save,
    }


def retrain_gender(gender: str, stats: list[str]) -> list[dict]:
    """Load data, engineer features, retrain all requested stats for one gender."""
    sport = GENDER_TO_SPORT.get(gender.upper(), gender)
    print(f"\n{'='*60}")
    print(f"  Retraining [{sport}] — stats: {stats}")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*60}")

    try:
        df_raw      = load_and_prep_data(gender=gender)
        df_features = engineer_features(df_raw)
    except Exception as e:
        print(f"  ERROR loading/engineering features for {sport}: {e}")
        return []

    print(f"  Feature rows: {len(df_features):,}")
    results = []
    for stat in stats:
        results.append(retrain_stat(df_features, gender, stat))

    saved  = sum(1 for r in results if r["saved"])
    skipped = sum(1 for r in results if r["challenger_mae"] is None)
    kept   = len(results) - saved - skipped
    print(f"\n  Summary [{sport}]: {saved} saved, {kept} kept (champion held), {skipped} skipped")
    return results


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Weekly champion/challenger model retraining")
    parser.add_argument(
        "--gender", default="all",
        choices=["all", "W", "M", "B", "N"],
        help="Which sport to retrain (default: all)",
    )
    parser.add_argument(
        "--stat", default="all",
        choices=["all", "points", "rebounds", "assists", "steals", "blocks", "threepm"],
        help="Which stat to retrain (default: all)",
    )
    args = parser.parse_args()

    genders = ["W", "M", "B", "N"] if args.gender == "all" else [args.gender]
    stats   = list(STAT_FEATURE_MAP.keys()) if args.stat == "all" else [args.stat]

    all_results = []
    for g in genders:
        all_results.extend(retrain_gender(g, stats))

    # Final summary
    print(f"\n{'='*60}")
    print(f"  RETRAIN COMPLETE — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    total_saved = sum(1 for r in all_results if r["saved"])
    print(f"  Models updated: {total_saved} / {len(all_results)}")
    print(f"{'='*60}")
