"""
poisson_utils.py — Probability and pick'em EV helpers.

Basketball counting stats are discrete non-negative counts, but they are
heavily overdispersed: Var(X) >> mean(X). For a 20-pt player, Poisson
assumes σ≈4.5 but the true σ is closer to 7–8.

The Tweedie model (stored as the "poisson" bundle) estimates the expected
count mu AND the overdispersion factor phi. This module then computes:

    sigma = sqrt(phi * mu)
    P(X > line) ≈ Normal_SF(floor(line) + 0.5, mu, sigma)   [continuity correction]

When phi is missing (old Poisson-only bundles), it falls back to the raw
Poisson CDF for backward compatibility.

Usage:
    from poisson_utils import load_poisson_bundle, predict_mu_sigma, pick_ev
"""

import math
from pathlib import Path

import joblib
import pandas as pd
from scipy.stats import poisson as _poisson
from scipy.stats import norm   as _norm

ROOT_DIR = Path(__file__).parent

STAT_FILE_SUFFIX = {
    'points': '', 'rebounds': '_reb', 'assists': '_ast',
    'steals': '_stl', 'blocks': '_blk', 'threepm': '_3pm',
}

# ── Model loading ─────────────────────────────────────────────────────────────

def load_poisson_bundle(gender: str, stat: str) -> dict | None:
    """Load the Tweedie/Poisson model bundle. Returns None if not yet trained."""
    g      = gender.lower()
    suffix = STAT_FILE_SUFFIX.get(stat, "")
    path   = ROOT_DIR / f"fmr_plyr_{g}{suffix}_poisson_model.joblib"
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None


def predict_mu(bundle: dict, features: dict) -> float | None:
    """
    Predict expected count (mu) from a bundle.
    Returns None if bundle is missing or prediction fails.
    """
    if bundle is None:
        return None
    model     = bundle["model"]
    feat_list = bundle["features"]
    row = {f: features.get(f, 0.0) for f in feat_list}
    try:
        mu = float(model.predict(pd.DataFrame([row]))[0])
        return max(mu, 0.01)
    except Exception:
        return None


def predict_mu_sigma(bundle: dict, features: dict) -> tuple[float | None, float | None]:
    """
    Predict (mu, sigma) from a bundle.

    sigma = sqrt(phi * mu) where phi is the overdispersion factor stored in
    the bundle at training time. phi=1.0 (Poisson) when not present.

    Returns (None, None) if prediction fails.
    """
    mu = predict_mu(bundle, features)
    if mu is None:
        return None, None
    phi   = bundle.get("phi", 1.0) if bundle else 1.0
    power = bundle.get("tweedie_power", 1.0) if bundle else 1.0  # defaults to 1.0 for old bundles
    sigma = math.sqrt(max(phi * (mu ** power), 0.01))
    return mu, sigma


# ── Probability calculations ──────────────────────────────────────────────────

def p_over(mu: float, line: float, sigma: float | None = None) -> float:
    """
    P(stat > line).

    With sigma (Normal approximation + continuity correction):
        P(X > line) ≈ P(N > floor(line) + 0.5)
        Works for both integer and half-point lines.

    Without sigma (legacy Poisson CDF):
        P(X > line) = 1 - Poisson_CDF(floor(line), mu)
    """
    if sigma is not None:
        return float(_norm.sf(math.floor(line) + 0.5, loc=mu, scale=sigma))
    return float(1 - _poisson.cdf(math.floor(line), mu))


def p_under(mu: float, line: float, sigma: float | None = None) -> float:
    """
    P(stat < line).

    With sigma (Normal approximation + continuity correction):
        Half-point (22.5): P(X <= 22) ≈ P(N < 22.5)
        Integer   (22.0): P(X <= 21) ≈ P(N < 21.5)

    Without sigma (legacy Poisson CDF):
        Half-point → CDF(floor(line), mu)
        Integer    → CDF(line - 1, mu)
    """
    if sigma is not None:
        if line != math.floor(line):   # half-point: no push
            return float(_norm.cdf(math.floor(line) + 0.5, loc=mu, scale=sigma))
        else:                          # integer: push at X=line, under = X <= line-1
            return float(_norm.cdf(line - 0.5, loc=mu, scale=sigma))
    if line != math.floor(line):
        return float(_poisson.cdf(math.floor(line), mu))
    else:
        return float(_poisson.cdf(int(line) - 1, mu))


def pick_ev(
    mu: float, line: float, sigma: float | None = None
) -> tuple[float, float, float]:
    """
    Returns (p_ov, p_un, ev) for a single pick'em leg.

    EV = max(p_over, p_under) * 2 - 1
    Assumes standard pick'em payout (2x stake per leg, no juice).

    Positive EV = +expected profit per unit staked per leg.
    """
    po = round(p_over(mu, line, sigma),  4)
    pu = round(p_under(mu, line, sigma), 4)
    ev = round(max(po, pu) * 2 - 1, 4)
    return po, pu, ev


def best_side(mu: float, line: float, sigma: float | None = None) -> str:
    """Returns 'OVER', 'UNDER', or 'PASS' based on which side has higher probability."""
    po, pu, ev = pick_ev(mu, line, sigma)
    if ev <= 0:
        return "PASS"
    return "OVER" if po >= pu else "UNDER"
