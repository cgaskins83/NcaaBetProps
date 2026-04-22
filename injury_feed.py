"""
injury_feed.py — ESPN injury status for all supported sports.

Single source of truth used by pages, the PrizePicks CLI, and the optimizer.
Results are cached in-process for 1 hour to avoid hammering ESPN.

Usage:
    from injury_feed import get_injury_status, get_injury_map

    status = get_injury_status("LeBron James", "NBA")
    # → {"status": "Questionable", "detail": "Left knee"}  or  None

    imap = get_injury_map("WNBA")
    # → {normalized_name: {"status": ..., "detail": ...}, ...}
"""

import time
import unicodedata
import requests

_SPORT_PATHS = {
    "NBA":   "basketball/nba",
    "WNBA":  "basketball/wnba",
    "NCAAM": "basketball/mens-college-basketball",
    "NCAAW": "basketball/womens-college-basketball",
}

# In-process cache: sport → (data_dict, fetch_timestamp)
_cache: dict[str, tuple[dict, float]] = {}
_CACHE_TTL = 3600   # 1 hour

# Statuses that mean "do not bet this player tonight"
RISKY_STATUSES   = {"out", "doubtful"}
# Statuses that warrant a warning but not a hard block
CAUTION_STATUSES = {"questionable", "day-to-day", "probable"}


def _normalize(name: str) -> str:
    """Strip accents, lowercase, remove Jr./II/III suffixes."""
    name = "".join(
        c for c in unicodedata.normalize("NFD", name)
        if unicodedata.category(c) != "Mn"
    )
    for suffix in (" jr.", " jr", " ii", " iii", " iv"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    return name.strip().lower()


def _fetch_raw(sport: str) -> dict:
    path = _SPORT_PATHS.get(sport.upper())
    if not path:
        return {}
    url = f"https://site.api.espn.com/apis/site/v2/sports/{path}/injuries"
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {}


def get_injury_map(sport: str) -> dict[str, dict]:
    """
    Returns {normalized_player_name: {"status": str, "detail": str}}.
    Cached for 1 hour. Status examples: "Out", "Questionable", "Day-To-Day".
    """
    sport = sport.upper()
    now   = time.time()
    cached = _cache.get(sport)
    if cached and (now - cached[1]) < _CACHE_TTL:
        return cached[0]

    raw    = _fetch_raw(sport)
    result = {}
    for team_entry in raw.get("injuries", []):
        for injury in team_entry.get("injuries", []):
            athlete = injury.get("athlete", {})
            name    = athlete.get("displayName") or athlete.get("fullName") or ""
            if not name:
                continue
            status = injury.get("status", "")
            detail = (
                injury.get("shortComment")
                or injury.get("longComment")
                or injury.get("type", {}).get("description", "")
                or ""
            )
            result[_normalize(name)] = {"status": status, "detail": detail}

    _cache[sport] = (result, now)
    return result


def get_injury_status(player_name: str, sport: str) -> dict | None:
    """
    Returns {"status": str, "detail": str} or None if player not on injury report.
    """
    return get_injury_map(sport).get(_normalize(player_name))


def injury_badge(player_name: str, sport: str) -> str:
    """
    Returns a short display string like "🏥 Out" or "⚠️ Questionable"
    for use in table columns and CLI output. Empty string if healthy.
    """
    info = get_injury_status(player_name, sport)
    if not info:
        return ""
    status = info["status"]
    sl     = status.lower()
    if sl in RISKY_STATUSES:
        return f"🏥 {status}"
    if sl in CAUTION_STATUSES:
        return f"⚠️ {status}"
    return status
