"""
fetch_underdog_lines.py
────────────────────────
Fetches today's Underdog Fantasy over/under lines and compares them
against your model projections.

FIRST-TIME SETUP:
  1. Open app.underdogfantasy.com in Chrome and log in
  2. Open DevTools (Cmd+Option+I) → Network tab
  3. Click any request to api.underdogfantasy.com
  4. Under Request Headers, copy the value of the "Authorization:" line
     (it starts with "Bearer eyJ...")
  5. Run:  python3 fetch_underdog_lines.py --set-token
     Paste the token when prompted, press Enter

DAILY USAGE:
  python3 fetch_underdog_lines.py              # NBA only
  python3 fetch_underdog_lines.py --sport WNBA
  python3 fetch_underdog_lines.py --min-edge 2.0
  python3 fetch_underdog_lines.py --save       # also write CSV
  python3 fetch_underdog_lines.py --track      # save signals to model_predictions

Tokens expire — re-run --set-token if you get 401/403 errors.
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

SCRIPT_DIR  = Path(__file__).parent
APP_DIR     = Path(__file__).parent
TOKEN_FILE  = SCRIPT_DIR / ".underdog_token"

sys.path.insert(0, str(APP_DIR))
from config import DB_NAME
from grade import save_prediction
from features_core import get_live_features
from injury_feed import injury_badge, RISKY_STATUSES

# ── Underdog sport slugs ───────────────────────────────────────────────────────
SPORT_SLUGS = {
    "NBA":  "NBA",
    "WNBA": "WNBA",
    "NFL":  "NFL",
}

# ── Underdog stat → app stat ───────────────────────────────────────────────────
STAT_MAP = {
    "Points":          "points",
    "Rebounds":        "rebounds",
    "Assists":         "assists",
    "Steals":          "steals",
    "Blocked Shots":   "blocks",
    "Blocks":          "blocks",
    "3-Pointers Made": "threepm",
    "3PT Made":        "threepm",
    # Combo props — no single-stat model
    "Pts+Rebs+Asts":   None,
    "Pts+Rebs":        None,
    "Pts+Asts":        None,
    "Rebs+Asts":       None,
    "Fantasy Points":  None,
}

MODEL_PREFIX = {"NBA": "fmr_plyr_n", "WNBA": "fmr_plyr_b"}
STAT_SUFFIX  = {
    "points": "", "rebounds": "_reb", "assists": "_ast",
    "steals": "_stl", "blocks": "_blk", "threepm": "_3pm",
}


# ─────────────────────────────────────────────────────────────────────────────
# Token management
# ─────────────────────────────────────────────────────────────────────────────

def save_token(token: str):
    # Strip "Bearer " prefix if user pasted the full header value
    token = token.strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    TOKEN_FILE.write_text(token)
    print(f"✅ Token saved to {TOKEN_FILE}")


def load_token() -> str:
    if not TOKEN_FILE.exists():
        print("❌ No token saved. Run:  python3 fetch_underdog_lines.py --set-token")
        sys.exit(1)
    return TOKEN_FILE.read_text().strip()


# ─────────────────────────────────────────────────────────────────────────────
# Underdog Fantasy API
# ─────────────────────────────────────────────────────────────────────────────

def fetch_projections(sport: str, token: str) -> dict:
    url = "https://api.underdogfantasy.com/v3/over_under_lines"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept":        "application/json",
        "User-Agent":    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Referer":       "https://app.underdogfantasy.com/",
        "Origin":        "https://app.underdogfantasy.com",
    }
    params = {"sport_id": SPORT_SLUGS.get(sport, sport)}
    r = requests.get(url, headers=headers, params=params, timeout=15)
    if r.status_code == 401:
        print("❌  401 Unauthorized — token expired. Run --set-token to refresh.")
        sys.exit(1)
    if r.status_code == 403:
        print("❌  403 Forbidden — check your token.")
        sys.exit(1)
    r.raise_for_status()
    return r.json()


def parse_lines(payload: dict, sport: str) -> pd.DataFrame:
    """
    Parse Underdog API response into a flat DataFrame.

    Underdog response shape:
      over_under_lines[]:  id, stat_value, appearance_id, status, over_under_id
      over_unders[]:       id, title (stat name), appearance_id
      appearances[]:       id, player_id, match_id, position, team (abbr)
      players[]:           id, first_name, last_name, sport_id, team_name
      matches[] / games[]: id, scheduled_at, home_team, away_team (or home_team_id)
    """
    lines       = payload.get("over_under_lines", [])
    over_unders = {ou["id"]: ou for ou in payload.get("over_unders", [])}
    appearances = {ap["id"]: ap for ap in payload.get("appearances", [])}
    players     = {p["id"]:  p  for p in payload.get("players", [])}
    # Underdog uses either "matches" or "games" key depending on API version
    raw_matches = payload.get("matches", []) or payload.get("games", [])
    matches     = {m["id"]: m for m in raw_matches}

    rows = []
    for line in lines:
        # Only pre-game lines that are still open
        if line.get("status") not in ("pending", "pre_game", None, ""):
            continue

        ou  = over_unders.get(line.get("over_under_id", ""), {})
        app = appearances.get(line.get("appearance_id") or ou.get("appearance_id", ""), {})
        pl  = players.get(app.get("player_id", ""), {})
        m   = matches.get(app.get("match_id", ""), {})

        # Skip non-target sport
        if pl.get("sport_id", "") and pl["sport_id"].upper() != sport.upper():
            continue

        ud_stat   = ou.get("title") or ou.get("appearance_stat", {}).get("display_stat", "")
        app_stat  = STAT_MAP.get(ud_stat)   # None = combo/unsupported

        first = pl.get("first_name", "")
        last  = pl.get("last_name", "")
        name  = f"{first} {last}".strip() or f"ID:{app.get('player_id', '?')}"

        player_team = (app.get("team") or pl.get("team_name") or "").strip()

        # Resolve opponent from match
        home = (m.get("home_team") or m.get("home_team_abbreviation") or "").strip()
        away = (m.get("away_team") or m.get("away_team_abbreviation") or "").strip()
        if player_team and home and away:
            opponent = home if player_team.upper() == away.upper() else away
            is_home  = 1 if player_team.upper() == home.upper() else 0
        else:
            opponent = ""
            is_home  = 1

        scheduled = m.get("scheduled_at", "")
        try:
            dt_utc   = pd.to_datetime(scheduled, utc=True)
            dt_east  = dt_utc.tz_convert("US/Eastern")
            game_date = dt_east.strftime("%Y-%m-%d")
            game_time = dt_east.strftime("%-I:%M %p ET")
        except Exception:
            game_date = ""
            game_time = ""

        rows.append({
            "player":    name,
            "team":      player_team,
            "opponent":  opponent,
            "is_home":   is_home,
            "position":  app.get("position", ""),
            "ud_stat":   ud_stat,
            "stat":      app_stat,
            "line":      line.get("stat_value"),
            "game_date": game_date,
            "game_time": game_time,
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Name normalization (mirrors grade.py / fetch_prizepicks_lines.py)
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


def _resolve_player_name(name: str, index: dict[str, str]) -> str:
    return index.get(_normalize_name(name), name)


# ─────────────────────────────────────────────────────────────────────────────
# Model helpers
# ─────────────────────────────────────────────────────────────────────────────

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
    df     = pd.read_sql_query(
        f"SELECT * FROM player_logs WHERE gender = '{gender}'", conn
    )
    conn.close()
    df["game_date"]   = pd.to_datetime(df["game_date"], format="mixed")
    df["player_name"] = df["player_name"].str.strip()
    return df.sort_values(["player_name", "game_date"])


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Underdog Fantasy lines vs model")
    parser.add_argument("--set-token", action="store_true",
                        help="Save a new Bearer token interactively")
    parser.add_argument("--token", type=str, default=None,
                        help="Save this token string directly")
    parser.add_argument("--sport",    default="NBA", choices=list(SPORT_SLUGS))
    parser.add_argument("--min-edge", type=float, default=0.0)
    parser.add_argument("--save",     action="store_true")
    parser.add_argument("--track",    action="store_true",
                        help="Save signals to model_predictions for grading")
    args = parser.parse_args()

    if args.token:
        save_token(args.token)
        print("\nRun again without --token to fetch lines.")
        return

    if args.set_token:
        print("Paste your Underdog Fantasy Bearer token")
        print("(DevTools → any api.underdogfantasy.com request → Authorization header)")
        print("Press Enter when done:\n")
        token_raw = input().strip()
        save_token(token_raw)
        print("\nRun again without --set-token to fetch lines.")
        return

    token = load_token()
    sport = args.sport

    print(f"\nFetching {sport} lines from Underdog Fantasy...")
    payload  = fetch_projections(sport, token)
    lines_df = parse_lines(payload, sport)

    if lines_df.empty:
        print("No lines returned. Either no games today or the token needs refreshing.")
        return

    lines_df = lines_df[lines_df["stat"].notna()].copy()
    print(f"Found {len(lines_df)} single-stat lines\n")

    # ── Load model ────────────────────────────────────────────────────────────
    print("Loading model + DB data...")
    try:
        df_full = load_db_data(sport)
    except Exception as e:
        print(f"Warning: could not load DB ({e})")
        df_full = pd.DataFrame()

    bundles   = {s: load_model_bundle(sport, s) for s in set(STAT_MAP.values()) - {None}}
    name_idx  = _build_name_index(df_full) if not df_full.empty else {}
    not_in_db = []

    results = []
    feat_cache = {}

    for _, row in lines_df.iterrows():
        player  = row["player"]
        stat    = row["stat"]
        line    = row["line"]
        is_home = int(row.get("is_home", 1))
        opp     = row.get("opponent", "")

        floor = median = ceiling = edge = None

        if not df_full.empty and stat in bundles:
            db_name = _resolve_player_name(player, name_idx)
            p_data  = df_full[df_full["player_name"] == db_name]
            db_opp  = _resolve_player_name(opp, name_idx) if opp else opp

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
        inj_badge = injury_badge(player, sport)
        if edge is not None:
            if edge >= 1.5:    signal = "OVER ▲"
            elif edge <= -1.5: signal = "UNDER ▼"

        results.append({
            "Player":   player,
            "Injury":   inj_badge,
            "Team":     row["team"],
            "Opponent": opp,
            "Stat":     row["ud_stat"],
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

    # ── Display ───────────────────────────────────────────────────────────────
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.width",    130)
    pd.set_option("display.max_colwidth", 22)

    if out.empty:
        print(f"No lines with |edge| >= {args.min_edge}")
    else:
        print(out.drop(columns=["_stat", "Opponent"], errors="ignore").to_string(index=False))
        overs   = (out["Signal"] == "OVER ▲").sum()
        unders  = (out["Signal"] == "UNDER ▼").sum()
        injured = out["Injury"].str.startswith("🏥").sum()
        print(f"\n  OVER: {overs}  |  UNDER: {unders}  |  No DB data: {len(set(not_in_db))}", end="")
        if injured:
            print(f"  |  🏥 Out/Doubtful: {injured}", end="")
        print()

    # ── Track ─────────────────────────────────────────────────────────────────
    if args.track and not out.empty:
        trackable = out[
            out["Signal"].isin(["OVER ▲", "UNDER ▼"]) &
            out["Median"].notna() &
            out["Opponent"].astype(str).str.strip().ne("") &
            ~out["Injury"].str.startswith("🏥")
        ]
        saved = 0
        for _, r in trackable.iterrows():
            pred_id = save_prediction(
                sport=sport, player=r["Player"], team=r["Team"],
                opponent=r["Opponent"], stat=r["_stat"], line=r["Line"],
                pred_floor=r["Floor"], pred_median=r["Median"], pred_ceiling=r["Ceiling"],
                game_date=r["GameDate"].replace("-", "/") if r["GameDate"] else None,
            )
            if pred_id:
                saved += 1
        print(f"\n📌 Tracked {saved} prediction(s)")

    # ── Save ──────────────────────────────────────────────────────────────────
    if args.save and not out.empty:
        fname = SCRIPT_DIR / f"lines_UD_{sport}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        out.drop(columns=["_stat"], errors="ignore").to_csv(fname, index=False)
        print(f"\nSaved → {fname}")


if __name__ == "__main__":
    main()
