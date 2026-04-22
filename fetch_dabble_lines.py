"""
fetch_dabble_lines.py
──────────────────────
Fetches today's Dabble over/under lines and compares them against your model.

FIRST-TIME SETUP:
  1. Open dabble.com in Chrome and log in
  2. Open DevTools (Cmd+Option+I) → Network tab
  3. Click any request to api.dabble.com (or dabble.com/api)
  4. Under Request Headers, copy the full value of the "Authorization:" line
     OR the "Cookie:" line — whichever is present
  5. Also note the exact request URL prefix so you can verify DABBLE_API_BASE below
  6. Run:  python3 fetch_dabble_lines.py --set-token
     Paste the token/cookie when prompted

DAILY USAGE:
  python3 fetch_dabble_lines.py
  python3 fetch_dabble_lines.py --sport WNBA
  python3 fetch_dabble_lines.py --min-edge 2.0
  python3 fetch_dabble_lines.py --save
  python3 fetch_dabble_lines.py --track

NOTE: Dabble's API endpoint may differ from what's configured here.
If you get connection errors, open DevTools on dabble.com, check the Network
tab for the actual API host and path, and update DABBLE_API_BASE and
LINES_ENDPOINT below.
"""

import argparse
import sys
import sqlite3
import unicodedata
import requests
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

SCRIPT_DIR = Path(__file__).parent
APP_DIR    = Path(__file__).parent
TOKEN_FILE = SCRIPT_DIR / ".dabble_token"

sys.path.insert(0, str(APP_DIR))
from config import DB_NAME
from grade import save_prediction
from features_core import get_live_features
from injury_feed import injury_badge, RISKY_STATUSES

# ── Dabble API config — verify these from DevTools if needed ──────────────────
# Open dabble.com → DevTools → Network → filter by XHR/Fetch →
# find the request that returns pick lines and copy the base URL + path.
DABBLE_API_BASE  = "https://api.dabble.com"
LINES_ENDPOINT   = "/v2/pick-ems"          # ← verify this from DevTools
AUTH_STYLE       = "bearer"                # "bearer" or "cookie"

SPORT_SLUGS = {
    "NBA":  "nba",
    "WNBA": "wnba",
    "NFL":  "nfl",
}

# Dabble stat names → app stat names (update after inspecting real response)
STAT_MAP = {
    "Points":           "points",
    "Rebounds":         "rebounds",
    "Assists":          "assists",
    "Steals":           "steals",
    "Blocks":           "blocks",
    "Blocked Shots":    "blocks",
    "3-Pointers Made":  "threepm",
    "Threes Made":      "threepm",
    # Combos
    "Pts+Rebs+Asts":    None,
    "Pts+Rebs":         None,
    "Pts+Asts":         None,
    "Fantasy Points":   None,
}

MODEL_PREFIX = {"NBA": "fmr_plyr_n", "WNBA": "fmr_plyr_b"}
STAT_SUFFIX  = {
    "points": "", "rebounds": "_reb", "assists": "_ast",
    "steals": "_stl", "blocks": "_blk", "threepm": "_3pm",
}


# ─────────────────────────────────────────────────────────────────────────────
# Token management
# ─────────────────────────────────────────────────────────────────────────────

def save_token(raw: str):
    TOKEN_FILE.write_text(raw.strip())
    print(f"✅ Token saved to {TOKEN_FILE}")


def load_token() -> str:
    if not TOKEN_FILE.exists():
        print("❌ No token saved. Run:  python3 fetch_dabble_lines.py --set-token")
        sys.exit(1)
    return TOKEN_FILE.read_text().strip()


def _auth_headers(token: str) -> dict:
    base = {
        "Accept":     "application/json",
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Referer":    "https://dabble.com/",
        "Origin":     "https://dabble.com",
    }
    if AUTH_STYLE == "bearer":
        t = token
        if t.lower().startswith("bearer "):
            t = t[7:].strip()
        base["Authorization"] = f"Bearer {t}"
    else:
        base["Cookie"] = token
    return base


# ─────────────────────────────────────────────────────────────────────────────
# Dabble API
# ─────────────────────────────────────────────────────────────────────────────

def fetch_projections(sport: str, token: str) -> dict:
    url     = f"{DABBLE_API_BASE}{LINES_ENDPOINT}"
    headers = _auth_headers(token)
    params  = {"sport": SPORT_SLUGS.get(sport, sport)}
    r = requests.get(url, headers=headers, params=params, timeout=15)
    if r.status_code == 401:
        print("❌  401 Unauthorized — token expired. Run --set-token to refresh.")
        sys.exit(1)
    if r.status_code == 403:
        print("❌  403 Forbidden — check your token.")
        sys.exit(1)
    if r.status_code == 404:
        print(
            f"❌  404 Not Found — endpoint {url} may be wrong.\n"
            "    Check DevTools on dabble.com to find the correct path,\n"
            "    then update LINES_ENDPOINT in fetch_dabble_lines.py."
        )
        sys.exit(1)
    r.raise_for_status()
    return r.json()


def parse_lines(payload: dict) -> pd.DataFrame:
    """
    Parse Dabble API response. Dabble's response structure may vary —
    this parser handles common shapes and falls back gracefully.

    Expected shape (verify against actual response):
      {
        "data": [
          {
            "player": {"name": "...", "team": "...", "position": "..."},
            "stat":   "Points",
            "line":   22.5,
            "match":  {"home_team": "...", "away_team": "...", "start_time": "..."}
          }, ...
        ]
      }
    """
    # Dabble may wrap in "data", "pick_ems", "lines", or be a bare list
    candidates = (
        payload.get("data")
        or payload.get("pick_ems")
        or payload.get("lines")
        or (payload if isinstance(payload, list) else [])
    )

    rows = []
    for item in candidates:
        # Try common field shapes
        player_obj = item.get("player") or item.get("athlete") or {}
        player     = (
            player_obj.get("name")
            or player_obj.get("display_name")
            or item.get("player_name", "")
        )
        if not player:
            continue

        team     = player_obj.get("team") or item.get("team", "")
        position = player_obj.get("position") or item.get("position", "")

        raw_stat = item.get("stat") or item.get("stat_type") or item.get("category", "")
        app_stat = STAT_MAP.get(raw_stat)

        line = item.get("line") or item.get("stat_value") or item.get("pick_value")

        match_obj = item.get("match") or item.get("game") or {}
        home      = match_obj.get("home_team") or match_obj.get("home", "")
        away      = match_obj.get("away_team") or match_obj.get("away", "")
        if team and home and away:
            opponent = home if team.upper() == away.upper() else away
            is_home  = 1 if team.upper() == home.upper() else 0
        else:
            opponent = ""
            is_home  = 1

        start = match_obj.get("start_time") or match_obj.get("scheduled_at", "")
        try:
            dt_utc    = pd.to_datetime(start, utc=True)
            dt_east   = dt_utc.tz_convert("US/Eastern")
            game_date = dt_east.strftime("%Y-%m-%d")
            game_time = dt_east.strftime("%-I:%M %p ET")
        except Exception:
            game_date = ""
            game_time = ""

        rows.append({
            "player":    player,
            "team":      team,
            "opponent":  opponent,
            "is_home":   is_home,
            "position":  position,
            "raw_stat":  raw_stat,
            "stat":      app_stat,
            "line":      line,
            "game_date": game_date,
            "game_time": game_time,
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers (same as other fetchers)
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_name(name: str) -> str:
    name = "".join(
        c for c in unicodedata.normalize("NFD", name)
        if unicodedata.category(c) != "Mn"
    )
    for suffix in (" jr.", " jr", " ii", " iii", " iv"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    return name.strip().lower()


def _build_name_index(df: pd.DataFrame) -> dict[str, str]:
    return {_normalize_name(n): n for n in df["player_name"].unique()}


def _resolve(name: str, idx: dict) -> str:
    return idx.get(_normalize_name(name), name)


def load_model_bundle(sport: str, stat: str):
    prefix = MODEL_PREFIX.get(sport)
    suffix = STAT_SUFFIX.get(stat, "")
    if not prefix:
        return None, None, None
    try:
        bfl = joblib.load(APP_DIR / f"{prefix}{suffix}_floor_model.joblib")
        bmd = joblib.load(APP_DIR / f"{prefix}{suffix}_median_model.joblib")
        bce = joblib.load(APP_DIR / f"{prefix}{suffix}_ceiling_model.joblib")
        return bfl, bmd, bce
    except Exception:
        return None, None, None


def predict_stat(bundle, features: dict):
    if bundle is None:
        return None
    model, feat_list = bundle["model"], bundle["features"]
    row = {f: features.get(f, 0.0) for f in feat_list}
    return round(float(model.predict(pd.DataFrame([row]))[0]), 1)


def load_db_data(sport: str) -> pd.DataFrame:
    gender = {"NBA": "N", "WNBA": "B"}.get(sport, "N")
    conn   = sqlite3.connect(DB_NAME)
    df     = pd.read_sql_query(f"SELECT * FROM player_logs WHERE gender = '{gender}'", conn)
    conn.close()
    df["game_date"]   = pd.to_datetime(df["game_date"], format="mixed")
    df["player_name"] = df["player_name"].str.strip()
    return df.sort_values(["player_name", "game_date"])


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Dabble lines vs model")
    parser.add_argument("--set-token", action="store_true")
    parser.add_argument("--token",     type=str, default=None)
    parser.add_argument("--sport",     default="NBA", choices=list(SPORT_SLUGS))
    parser.add_argument("--min-edge",  type=float, default=0.0)
    parser.add_argument("--save",      action="store_true")
    parser.add_argument("--track",     action="store_true")
    args = parser.parse_args()

    if args.token:
        save_token(args.token)
        print("\nRun again without --token to fetch lines.")
        return

    if args.set_token:
        print("Paste your Dabble auth token or Cookie header value:")
        print("(DevTools → any api.dabble.com request → Authorization or Cookie header)")
        print("Press Enter when done:\n")
        raw = input().strip()
        save_token(raw)
        print("\nRun again without --set-token to fetch lines.")
        return

    token = load_token()
    sport = args.sport

    print(f"\nFetching {sport} lines from Dabble...")
    payload  = fetch_projections(sport, token)
    lines_df = parse_lines(payload)

    if lines_df.empty:
        print("No lines returned. Either no games today or the token needs refreshing.")
        return

    lines_df = lines_df[lines_df["stat"].notna()].copy()
    print(f"Found {len(lines_df)} single-stat lines\n")

    print("Loading model + DB data...")
    try:
        df_full = load_db_data(sport)
    except Exception as e:
        print(f"Warning: could not load DB ({e})")
        df_full = pd.DataFrame()

    bundles    = {s: load_model_bundle(sport, s) for s in set(STAT_MAP.values()) - {None}}
    name_idx   = _build_name_index(df_full) if not df_full.empty else {}
    feat_cache = {}
    not_in_db  = []
    results    = []

    for _, row in lines_df.iterrows():
        player  = row["player"]
        stat    = row["stat"]
        line    = row["line"]
        is_home = int(row.get("is_home", 1))
        opp     = row.get("opponent", "")

        floor = median = ceiling = edge = None

        if not df_full.empty and stat in bundles:
            db_name = _resolve(player, name_idx)
            p_data  = df_full[df_full["player_name"] == db_name]
            db_opp  = _resolve(opp, name_idx) if opp else opp

            if len(p_data) >= 5:
                cache_key = (db_name, db_opp, is_home)
                if cache_key not in feat_cache:
                    feats = get_live_features(p_data, db_opp, df_full, sport=sport)
                    feats["is_home"] = is_home
                    feat_cache[cache_key] = feats
                feats = feat_cache[cache_key]

                bfl, bmd, bce = bundles[stat]
                floor   = predict_stat(bfl, feats)
                median  = predict_stat(bmd, feats)
                ceiling = predict_stat(bce, feats)
                if median is not None and line is not None:
                    edge = round(median - line, 2)
            else:
                not_in_db.append(player)

        signal    = ""
        inj       = injury_badge(player, sport)
        if edge is not None:
            if edge >= 1.5:    signal = "OVER ▲"
            elif edge <= -1.5: signal = "UNDER ▼"

        results.append({
            "Player":   player,
            "Injury":   inj,
            "Team":     row["team"],
            "Opponent": opp,
            "Stat":     row["raw_stat"],
            "_stat":    stat,
            "Line":     line,
            "Floor":    floor,
            "Median":   median,
            "Ceiling":  ceiling,
            "Edge":     edge,
            "Signal":   signal,
            "GameDate": row.get("game_date", ""),
            "Game":     row.get("game_time", ""),
        })

    out = pd.DataFrame(results)
    if args.min_edge > 0 and not out.empty:
        out = out[out["Edge"].abs() >= args.min_edge]
    if not out.empty and out["Edge"].notna().any():
        out = (out.assign(_ae=out["Edge"].abs())
                  .sort_values("_ae", ascending=False)
                  .drop(columns="_ae"))

    pd.set_option("display.max_rows", 200)
    pd.set_option("display.width",    130)

    if out.empty:
        print(f"No lines with |edge| >= {args.min_edge}")
    else:
        print(out.drop(columns=["_stat", "Opponent"], errors="ignore").to_string(index=False))
        overs  = (out["Signal"] == "OVER ▲").sum()
        unders = (out["Signal"] == "UNDER ▼").sum()
        inj_ct = out["Injury"].str.startswith("🏥").sum()
        print(f"\n  OVER: {overs}  |  UNDER: {unders}  |  No DB data: {len(set(not_in_db))}", end="")
        if inj_ct:
            print(f"  |  🏥 Out/Doubtful: {inj_ct}", end="")
        print()

    if args.track and not out.empty:
        trackable = out[
            out["Signal"].isin(["OVER ▲", "UNDER ▼"]) &
            out["Median"].notna() &
            out["Opponent"].astype(str).str.strip().ne("") &
            ~out["Injury"].str.startswith("🏥")
        ]
        saved = 0
        for _, r in trackable.iterrows():
            pid = save_prediction(
                sport=sport, player=r["Player"], team=r["Team"],
                opponent=r["Opponent"], stat=r["_stat"], line=r["Line"],
                pred_floor=r["Floor"], pred_median=r["Median"], pred_ceiling=r["Ceiling"],
                game_date=r["GameDate"].replace("-", "/") if r["GameDate"] else None,
            )
            if pid:
                saved += 1
        print(f"\n📌 Tracked {saved} prediction(s)")

    if args.save and not out.empty:
        fname = SCRIPT_DIR / f"lines_Dabble_{sport}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        out.drop(columns=["_stat"], errors="ignore").to_csv(fname, index=False)
        print(f"\nSaved → {fname}")


if __name__ == "__main__":
    main()
