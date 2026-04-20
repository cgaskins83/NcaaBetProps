"""
fetch_prizepicks_lines.py
─────────────────────────
Fetches today's PrizePicks NBA/WNBA lines and compares them against your model.

FIRST-TIME SETUP (takes 30 seconds):
  1. Open app.prizepicks.com in Chrome and log in
  2. Open DevTools (Cmd+Option+I) → Network tab
  3. Refresh the page, click any request to api.prizepicks.com
  4. Under Request Headers, copy the full value of the "Cookie:" line
  5. Run:  python3 fetch_prizepicks_lines.py --set-cookie
     Paste the cookie when prompted, press Enter twice

DAILY USAGE:
  python3 fetch_prizepicks_lines.py              # NBA only
  python3 fetch_prizepicks_lines.py --sport WNBA
  python3 fetch_prizepicks_lines.py --min-edge 2.0  # only show edges >= 2.0
  python3 fetch_prizepicks_lines.py --odds-type demon
  python3 fetch_prizepicks_lines.py --save       # also write lines_NBA_YYYYMMDD.csv

Cookies expire (~24h) — re-run --set-cookie if you get 401/403 errors.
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

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = Path(__file__).parent
APP_DIR     = Path("/Users/KiKo/Documents/Projects/NcaaBetProps")
COOKIE_FILE = SCRIPT_DIR / ".prizepicks_cookie"

sys.path.insert(0, str(APP_DIR))
from config import DB_NAME
from grade import save_prediction

# ── PrizePicks league IDs ─────────────────────────────────────────────────────
LEAGUE_IDS = {
    "NBA":  7,
    "WNBA": 9,
}

# ── PrizePicks stat name → app internal stat name ─────────────────────────────
STAT_MAP = {
    "Points":        "points",
    "Rebounds":      "rebounds",
    "Assists":       "assists",
    "Steals":        "steals",
    "Blocked Shots": "blocks",
    "3-PT Made":     "threepm",
    # Combo props — no single-stat model
    "Pts+Rebs+Asts": None,
    "Pts+Rebs":      None,
    "Pts+Asts":      None,
    "Rebs+Asts":     None,
    "Fantasy Score": None,
}

# ── Model file prefixes per sport ─────────────────────────────────────────────
MODEL_PREFIX = {"NBA": "fmr_plyr_n", "WNBA": "fmr_plyr_b"}
STAT_SUFFIX  = {
    "points": "", "rebounds": "_reb", "assists": "_ast",
    "steals": "_stl", "blocks": "_blk", "threepm": "_3pm",
}


# ─────────────────────────────────────────────────────────────────────────────
# Cookie management
# ─────────────────────────────────────────────────────────────────────────────

def save_cookie(cookie: str):
    COOKIE_FILE.write_text(cookie.strip())
    print(f"✅ Cookie saved to {COOKIE_FILE}")


def load_cookie() -> str:
    if not COOKIE_FILE.exists():
        print("❌ No cookie saved. Run:  python3 fetch_prizepicks_lines.py --set-cookie")
        sys.exit(1)
    return COOKIE_FILE.read_text().strip()


# ─────────────────────────────────────────────────────────────────────────────
# PrizePicks API
# ─────────────────────────────────────────────────────────────────────────────

def fetch_projections(league_id: int, cookie: str) -> dict:
    url = "https://api.prizepicks.com/projections"
    params = {
        "league_id":   league_id,
        "per_page":    250,
        "in_game":     "false",
        "single_stat": "true",
        "include":     "new_player,game",
    }
    headers = {
        "Accept":       "application/json",
        "User-Agent":   "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Referer":      "https://app.prizepicks.com/",
        "Origin":       "https://app.prizepicks.com",
        "Cookie":       cookie,
    }
    r = requests.get(url, params=params, headers=headers, timeout=15)
    if r.status_code == 401:
        print("❌  401 Unauthorized — cookie expired. Run --set-cookie to refresh.")
        sys.exit(1)
    if r.status_code == 403:
        print("❌  403 Forbidden — bot protection triggered. Try refreshing your cookie.")
        sys.exit(1)
    r.raise_for_status()
    return r.json()


def parse_lines(payload: dict) -> pd.DataFrame:
    projections = payload.get("data", [])
    included    = payload.get("included", [])

    # Build player lookup from included: player_id → {name, team, position}
    player_lookup = {}
    # Build game lookup from included: game_id → {away_team, home_team}
    game_lookup = {}
    for item in included:
        if item["type"] == "new_player":
            a = item["attributes"]
            player_lookup[item["id"]] = {
                "name":     a.get("display_name") or a.get("name", "Unknown"),
                "team":     a.get("team", ""),
                "position": a.get("position", ""),
            }
        elif item["type"] == "game":
            a     = item["attributes"]
            teams = a.get("metadata", {}).get("game_info", {}).get("teams", {})
            game_lookup[item["id"]] = {
                "away_team": teams.get("away", {}).get("abbreviation", "") or a.get("away_team", ""),
                "home_team": teams.get("home", {}).get("abbreviation", "") or a.get("home_team", ""),
            }

    rows = []
    for proj in projections:
        a = proj["attributes"]
        if a.get("is_live"):
            continue
        if a.get("status") not in ("pre_game", "scheduled", None):
            continue

        pp_stat   = a.get("stat_type", "")
        app_stat  = STAT_MAP.get(pp_stat)  # None = combo/unsupported
        player_id = proj["relationships"].get("new_player", {}).get("data", {}).get("id")
        game_id   = proj["relationships"].get("game", {}).get("data", {}).get("id")
        pinfo     = player_lookup.get(player_id, {})
        ginfo     = game_lookup.get(game_id, {})

        player_team = pinfo.get("team") or a.get("description", "")
        away        = ginfo.get("away_team", "")
        home        = ginfo.get("home_team", "")
        # Opponent is whichever team in the matchup is not this player's team
        if player_team and away and home:
            opponent = home if player_team == away else away
            is_home  = 1 if player_team == home else 0
        else:
            opponent = ""
            is_home  = 1   # unknown — default neutral

        rows.append({
            "player":    pinfo.get("name", f"ID:{player_id}"),
            "team":      player_team,
            "opponent":  opponent,
            "is_home":   is_home,
            "position":  pinfo.get("position", ""),
            "pp_stat":   pp_stat,
            "stat":      app_stat,
            "line":      a.get("line_score"),
            "odds_type": a.get("odds_type", "standard"),
            "start_time": a.get("start_time", ""),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["start_time"] = pd.to_datetime(df["start_time"], utc=True, errors="coerce")
    eastern = df["start_time"].dt.tz_convert("US/Eastern")
    df["game_date_et"] = eastern.dt.strftime("%Y-%m-%d")
    df["game_time"]    = eastern.dt.strftime("%-I:%M %p ET")
    return df.drop(columns=["start_time"])


# ─────────────────────────────────────────────────────────────────────────────
# Model features + predictions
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


def _normalize_name(name: str) -> str:
    """
    Canonical form used for fuzzy matching between PrizePicks and DB names.
    Strips accents (Jokić→Jokic), lowercases, removes suffixes (Jr./II/III).
    """
    # Strip unicode accents
    name = "".join(
        c for c in unicodedata.normalize("NFD", name)
        if unicodedata.category(c) != "Mn"
    )
    # Remove generational suffixes
    for suffix in (" jr.", " jr", " ii", " iii", " iv"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    return name.strip().lower()


def _build_name_index(df: pd.DataFrame) -> dict[str, str]:
    """
    Maps normalized DB player names → the actual player_name string in the DB.
    Lets us resolve "Nikola Jokić" (PP) → "Nikola Jokic" (DB) at lookup time.
    """
    index = {}
    for name in df["player_name"].unique():
        index[_normalize_name(name)] = name
    return index


def _resolve_player_name(pp_name: str, name_index: dict[str, str]) -> str:
    """Return the DB player_name that best matches the PrizePicks display name."""
    key = _normalize_name(pp_name)
    return name_index.get(key, pp_name)   # fall back to original if no match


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


def load_current_rosters(sport: str) -> dict[str, str]:
    """
    Returns {normalized_player_name: team_abbr} from current_rosters table.
    Falls back to empty dict if table doesn't exist yet (run update_rosters.py first).
    """
    try:
        conn = sqlite3.connect(DB_NAME)
        rows = conn.execute(
            "SELECT player_name, team_abbr FROM current_rosters WHERE sport = ?", (sport,)
        ).fetchall()
        conn.close()
        return {_normalize_name(r[0]): r[1] for r in rows}
    except Exception:
        return {}


def build_features(p_data: pd.DataFrame, df_full: pd.DataFrame, is_home: int = 1, sport: str = "NBA") -> dict:
    """Minimal feature builder matching predict_team.py's engineer_features output."""
    p     = p_data.sort_values("game_date").copy()
    last5 = p.tail(5)
    last3 = p.tail(3)

    def ewma(col):
        return float(p[col].ewm(span=5, adjust=False).mean().iloc[-1]) if col in p.columns else 0.0

    mins3 = max(float(last3["minutes"].mean()), 1.0)
    mins5 = max(float(last5["minutes"].mean()), 1.0)
    pts3  = float(last3["points"].mean())
    pts5  = float(last5["points"].mean())
    fga3  = float(last3["fga"].mean())  if "fga" in last3.columns else 0.0
    fta3  = float(last3["fta"].mean())  if "fta" in last3.columns else 0.0
    tov3  = float(last3["tov"].mean())  if "tov" in last3.columns else 0.0

    days_rest = int((p.iloc[-1]["game_date"] - p.iloc[-2]["game_date"]).days) if len(p) >= 2 else 2
    days_rest = min(days_rest, 10)

    # Current-season slice — NBA season starts Oct 1; WNBA starts May 1
    last_game  = p.iloc[-1]["game_date"]
    if sport == "WNBA":
        season_start = last_game.replace(month=5, day=1)
    else:
        # If we're before Oct 1, season started Oct 1 of the prior year
        oct1 = last_game.replace(month=10, day=1)
        season_start = oct1 if last_game >= oct1 else oct1.replace(year=oct1.year - 1)
    p_season = p[p["game_date"] >= season_start]
    if len(p_season) < 5:
        p_season = p   # not enough season data yet, fall back to full history

    season_avg = float(p_season["points"].mean())
    home_hist  = p_season[p_season["is_home"] == 1]
    away_hist  = p_season[p_season["is_home"] == 0]
    home_avg   = float(home_hist["points"].mean()) if len(home_hist) >= 3 else season_avg
    away_avg   = float(away_hist["points"].mean()) if len(away_hist) >= 3 else season_avg

    # Opponent features — opponent unknown at fetch time, use league averages
    # WNBA pace ~86 per 40 min (slower than NBA ~100 per 48 min); def rtg also lower
    if sport == "WNBA":
        opp_pace        = 86.0
        opp_adj_def_rtg = 100.0
        opp_def         = 100.0
    else:
        opp_pace        = 100.0
        opp_adj_def_rtg = 110.0
        opp_def         = 110.0

    usg = (fga3 + 0.44 * fta3 + tov3) / (mins3 + 1.0)

    return {
        "ewma_pts":            ewma("points"),
        "ewma_mins":           ewma("minutes"),
        "ewma_fga":            ewma("fga"),
        "ewma_reb":            ewma("rebounds"),
        "ewma_ast":            ewma("assists"),
        "ewma_stl":            ewma("steals"),
        "ewma_blk":            ewma("blocks"),
        "ewma_3pm":            ewma("threepm"),
        "is_home":             is_home,
        "is_b2b":              1 if days_rest <= 1 else 0,
        "pts_std_last_5":      float(last5["points"].std() or 0),
        "reb_std_last_5":      float(last5["rebounds"].std() or 0) if "rebounds" in last5.columns else 0.0,
        "ast_std_last_5":      float(last5["assists"].std()  or 0) if "assists"  in last5.columns else 0.0,
        "stl_std_last_5":      float(last5["steals"].std()   or 0) if "steals"   in last5.columns else 0.0,
        "blk_std_last_5":      float(last5["blocks"].std()   or 0) if "blocks"   in last5.columns else 0.0,
        "threepm_std_last_5":  float(last5["threepm"].std()  or 0) if "threepm"  in last5.columns else 0.0,
        "days_rest":           days_rest,
        "opp_def_vs_position": opp_def,
        "opp_adj_def_rtg":     opp_adj_def_rtg,
        "opp_pace":            opp_pace,
        "fta_last_3":          fta3,
        "tov_last_3":          tov3,
        "volume_proxy":        usg * mins3,
        "form_trend":          (pts3 / mins3) - (pts5 / mins5),
        "season_avg_pts":      season_avg,
        "season_avg_reb":      float(p_season["rebounds"].mean()) if "rebounds" in p_season.columns else 0.0,
        "season_avg_ast":      float(p_season["assists"].mean())  if "assists"  in p_season.columns else 0.0,
        "season_avg_stl":      float(p_season["steals"].mean())   if "steals"   in p_season.columns else 0.0,
        "season_avg_blk":      float(p_season["blocks"].mean())   if "blocks"   in p_season.columns else 0.0,
        "season_avg_3pm":      float(p_season["threepm"].mean())  if "threepm"  in p_season.columns else 0.0,
        "player_home_avg_pts": home_avg,
        "player_away_avg_pts": away_avg,
        "home_away_split":     home_avg - away_avg,
    }


def predict_stat(bundle, features: dict):
    if bundle is None:
        return None
    model, feat_list = bundle["model"], bundle["features"]
    row = {f: features.get(f, 0.0) for f in feat_list}
    return round(float(model.predict(pd.DataFrame([row]))[0]), 1)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="PrizePicks lines vs model")
    parser.add_argument("--set-cookie", action="store_true",
                        help="Save a new browser cookie interactively")
    parser.add_argument("--cookie", type=str, default=None,
                        help="Save this cookie string directly (alternative to --set-cookie)")
    parser.add_argument("--sport",     default="NBA", choices=list(LEAGUE_IDS))
    parser.add_argument("--min-edge",  type=float, default=0.0,
                        help="Only show |model - line| >= this value")
    parser.add_argument("--odds-type", default=None,
                        choices=["standard", "demon", "goblin"],
                        help="Filter by PrizePicks line type")
    parser.add_argument("--save",      action="store_true",
                        help="Save results to CSV")
    parser.add_argument("--track",     action="store_true",
                        help="Save all OVER/UNDER signals to model_predictions for grading")
    args = parser.parse_args()

    # ── Cookie setup ──────────────────────────────────────────────────────────
    if args.cookie:
        save_cookie(args.cookie)
        print("\nRun the script again without --cookie to fetch lines.")
        return

    if args.set_cookie:
        print("Paste your PrizePicks cookie (from DevTools → Request Headers → Cookie:)")
        print("Press Enter twice when done:\n")
        lines = []
        while True:
            line = input()
            if line == "" and lines:
                break
            lines.append(line)
        save_cookie(" ".join(lines))
        print("\nRun the script again without --set-cookie to fetch lines.")
        return

    cookie = load_cookie()
    sport  = args.sport

    # ── Fetch lines ───────────────────────────────────────────────────────────
    print(f"\nFetching {sport} lines from PrizePicks...")
    payload  = fetch_projections(LEAGUE_IDS[sport], cookie)
    lines_df = parse_lines(payload)

    if lines_df.empty:
        print("No lines returned. Either no games today or the cookie needs refreshing.")
        return

    # Keep only single-stat props with a matching model stat
    lines_df = lines_df[lines_df["stat"].notna()].copy()

    if args.odds_type:
        lines_df = lines_df[lines_df["odds_type"] == args.odds_type]

    print(f"Found {len(lines_df)} single-stat lines\n")

    # ── Load model data ───────────────────────────────────────────────────────
    print("Loading model + DB data...")
    try:
        df_full = load_db_data(sport)
    except Exception as e:
        print(f"Warning: could not load DB ({e}) — predictions unavailable")
        df_full = pd.DataFrame()

    # Pre-load model bundles
    bundles = {}
    for stat in set(STAT_MAP.values()) - {None}:
        bfl, bmd, bce = load_model_bundle(sport, stat)
        bundles[stat] = (bfl, bmd, bce)

    # Build name index once for the full dataset
    name_index      = _build_name_index(df_full) if not df_full.empty else {}
    # current_rosters gives authoritative team as of today (populated by update_rosters.py)
    roster_map      = load_current_rosters(sport)

    # ── Score each line ───────────────────────────────────────────────────────
    results      = []
    feat_cache   = {}   # (player, is_home) → features (recompute if home/away differs)
    not_in_db    = []
    new_team_warn = []

    for _, row in lines_df.iterrows():
        player  = row["player"]
        stat    = row["stat"]
        line    = row["line"]
        is_home = int(row.get("is_home", 1))
        pp_team = row.get("team", "")

        floor = median = ceiling = edge = None

        if not df_full.empty and stat in bundles:
            # Resolve PrizePicks name → DB name (handles Jr./II/III and accents)
            db_name = _resolve_player_name(player, name_index)
            p_data  = df_full[df_full["player_name"] == db_name]

            if len(p_data) >= 5:
                # ── New-team warning ───────────────────────────────────────────
                # Prefer current_rosters (authoritative); fall back to last 5 game logs
                roster_team = roster_map.get(_normalize_name(player), "")
                if roster_team and pp_team and _normalize_name(roster_team) != _normalize_name(pp_team):
                    new_team_warn.append(player)
                elif not roster_team and pp_team:
                    # current_rosters not populated — check game log history
                    last5_teams = p_data.tail(5)["team_name"].unique()
                    if not any(_normalize_name(t) == _normalize_name(pp_team) for t in last5_teams):
                        new_team_warn.append(player)

                cache_key = (db_name, is_home)
                if cache_key not in feat_cache:
                    feat_cache[cache_key] = build_features(p_data, df_full,
                                                           is_home=is_home, sport=sport)
                feats = feat_cache[cache_key]

                bfl, bmd, bce = bundles[stat]
                floor   = predict_stat(bfl, feats)
                median  = predict_stat(bmd, feats)
                ceiling = predict_stat(bce, feats)

                if median is not None and line is not None:
                    edge = round(median - line, 2)
            else:
                not_in_db.append(player)

        signal = ""
        if edge is not None:
            if edge >= 1.5:    signal = "OVER ▲"
            elif edge <= -1.5: signal = "UNDER ▼"

        results.append({
            "Player":    player,
            "Team":      row["team"],
            "Opponent":  row.get("opponent", ""),
            "_is_home":  is_home,        # internal — used for display context
            "Stat":      row["pp_stat"],
            "_stat":     stat,           # internal stat name — used by --track
            "Type":      row["odds_type"],
            "Line":      line,
            "Floor":     floor,
            "Median":    median,
            "Ceiling":   ceiling,
            "Edge":      edge,
            "Signal":    signal,
            "GameDate":  row.get("game_date_et", ""),
            "Game":      row["game_time"],
        })

    out = pd.DataFrame(results)

    # Apply min-edge filter
    if args.min_edge > 0 and not out.empty:
        out = out[out["Edge"].abs() >= args.min_edge]

    # Sort by absolute edge
    if not out.empty and out["Edge"].notna().any():
        out = (out.assign(_ae=out["Edge"].abs())
                  .sort_values("_ae", ascending=False)
                  .drop(columns="_ae"))

    # ── Display ───────────────────────────────────────────────────────────────
    pd.set_option("display.max_rows",   200)
    pd.set_option("display.width",      130)
    pd.set_option("display.max_colwidth", 22)

    if out.empty:
        print(f"No lines with |edge| >= {args.min_edge}")
    else:
        print(out.drop(columns=["_stat", "Opponent", "_is_home"], errors="ignore").to_string(index=False))
        overs   = (out["Signal"] == "OVER ▲").sum()
        unders  = (out["Signal"] == "UNDER ▼").sum()
        no_edge = out["Signal"].isin(["", None]).sum()
        no_data = out["Median"].isna().sum()
        print(f"\n  OVER: {overs}  |  UNDER: {unders}  |  No edge: {no_edge}  |  No DB data: {no_data}")
        if not_in_db:
            missing = sorted(set(not_in_db))
            print(f"  Insufficient history <5 games ({len(missing)}): {', '.join(missing[:8])}"
                  + (" ..." if len(missing) > 8 else ""))
        if new_team_warn:
            warned = sorted(set(new_team_warn))
            print(f"  ⚠️  New team (last 5 games on different team): {', '.join(warned[:8])}"
                  + (" ..." if len(warned) > 8 else ""))

    # ── Track predictions → model_predictions table ───────────────────────────
    if args.track and not out.empty:
        trackable = out[
            out["Signal"].isin(["OVER ▲", "UNDER ▼"]) &
            out["Median"].notna() &
            out["Opponent"].astype(str).str.strip().ne("")   # skip if opponent unknown — would never grade
        ]
        skipped_no_opp = (out["Signal"].isin(["OVER ▲", "UNDER ▼"]) & out["Median"].notna()).sum() - len(trackable)
        saved = 0
        for _, r in trackable.iterrows():
            pred_id = save_prediction(
                sport     = sport,
                player    = r["Player"],
                team      = r["Team"],
                opponent  = r["Opponent"],
                stat      = r["_stat"],
                line      = r["Line"],
                pred_floor   = r["Floor"],
                pred_median  = r["Median"],
                pred_ceiling = r["Ceiling"],
                game_date = r["GameDate"].replace("-", "/") if r["GameDate"] else None,
            )
            if pred_id:
                saved += 1
        print(f"\n📌 Tracked {saved} prediction(s) → model_predictions (graded automatically after games)")
        if skipped_no_opp:
            print(f"   ⚠️  Skipped {skipped_no_opp} signal(s) — opponent unknown, cannot auto-grade")

    # ── Save ──────────────────────────────────────────────────────────────────
    if args.save and not out.empty:
        # Drop internal columns before writing CSV
        csv_out = out.drop(columns=["_stat", "_is_home"], errors="ignore")
        fname = SCRIPT_DIR / f"lines_{sport}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        csv_out.to_csv(fname, index=False)
        print(f"\nSaved → {fname}")


if __name__ == "__main__":
    main()
