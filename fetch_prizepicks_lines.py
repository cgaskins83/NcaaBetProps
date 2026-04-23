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
import os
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
# On Render, PP_COOKIE_FILE points to the persistent disk so the cookie
# survives redeploys. Locally falls back to the repo root.
COOKIE_FILE = Path(os.environ.get("PP_COOKIE_FILE", str(SCRIPT_DIR / ".prizepicks_cookie")))

sys.path.insert(0, str(APP_DIR))
from config import DB_NAME
from grade import save_prediction
from features_core import get_live_features
from injury_feed import get_injury_map, injury_badge, RISKY_STATUSES
from poisson_utils import load_poisson_bundle as _load_poisson_bundle, predict_mu_sigma, pick_ev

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
MODEL_PREFIX  = {"NBA": "fmr_plyr_n", "WNBA": "fmr_plyr_b"}
SPORT_GENDER  = {"NBA": "n", "WNBA": "b"}
STAT_SUFFIX   = {
    "points": "", "rebounds": "_reb", "assists": "_ast",
    "steals": "_stl", "blocks": "_blk", "threepm": "_3pm",
}


# ─────────────────────────────────────────────────────────────────────────────
# Cookie management
# ─────────────────────────────────────────────────────────────────────────────

def _sanitize_cookie(cookie: str) -> str:
    """Strip newlines and carriage returns — some browsers copy cookies with
    embedded newlines in values (e.g. GA cookie), which Python's requests
    library rejects as invalid header content."""
    return cookie.replace("\r\n", "").replace("\n", "").replace("\r", "").strip()


def save_cookie(cookie: str):
    COOKIE_FILE.write_text(_sanitize_cookie(cookie))
    print(f"✅ Cookie saved to {COOKIE_FILE}")


def load_cookie() -> str:
    if not COOKIE_FILE.exists():
        print("❌ No cookie saved. Run:  python3 fetch_prizepicks_lines.py --set-cookie")
        sys.exit(1)
    return _sanitize_cookie(COOKIE_FILE.read_text())


# ─────────────────────────────────────────────────────────────────────────────
# PrizePicks API
# ─────────────────────────────────────────────────────────────────────────────

def fetch_projections(league_id: int, cookie: str, odds_type: str = "standard") -> dict:
    url = "https://api.prizepicks.com/projections"
    params = {
        "league_id":   league_id,
        "per_page":    250,
        "in_game":     "false",
        "single_stat": "true",
        "include":     "new_player,game",
        "odds_type":   odds_type,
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
    payload  = fetch_projections(LEAGUE_IDS[sport], cookie, odds_type=args.odds_type or "standard")
    lines_df = parse_lines(payload)

    if lines_df.empty:
        print("No lines returned. Either no games today or the cookie needs refreshing.")
        return

    # Keep only single-stat props with a matching model stat
    lines_df = lines_df[lines_df["stat"].notna()].copy()

    print(f"Found {len(lines_df)} single-stat lines\n")

    # ── Load model data ───────────────────────────────────────────────────────
    print("Loading model + DB data...")
    try:
        df_full = load_db_data(sport)
    except Exception as e:
        print(f"Warning: could not load DB ({e}) — predictions unavailable")
        df_full = pd.DataFrame()

    # Pre-load quantile model bundles
    bundles = {}
    for stat in set(STAT_MAP.values()) - {None}:
        bfl, bmd, bce = load_model_bundle(sport, stat)
        bundles[stat] = (bfl, bmd, bce)

    # Pre-load Poisson model bundles (for exact P(hit) and pick'em EV)
    gender_code = SPORT_GENDER.get(sport, "n")
    poisson_bundles = {}
    for stat in set(STAT_MAP.values()) - {None}:
        poisson_bundles[stat] = _load_poisson_bundle(gender_code, stat)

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

        floor = median = ceiling = edge = p_hit = p_ev = None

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

                # Resolve opponent name from PrizePicks payload to DB team name
                pp_opponent = row.get("opponent", "")
                db_opponent = _resolve_player_name(pp_opponent, name_index) if pp_opponent else pp_opponent

                cache_key = (db_name, db_opponent, is_home)
                if cache_key not in feat_cache:
                    feats = get_live_features(
                        p_data, db_opponent, df_full, sport=sport
                    )
                    # Override is_home with the value from the PrizePicks payload
                    # (more reliable than the last-game DB lookup for tonight's game)
                    feats["is_home"] = is_home
                    feat_cache[cache_key] = feats
                feats = feat_cache[cache_key]

                bfl, bmd, bce = bundles[stat]
                floor   = predict_stat(bfl, feats)
                median  = predict_stat(bmd, feats)
                ceiling = predict_stat(bce, feats)

                if median is not None and line is not None:
                    edge = round(median - line, 2)

                # EV via Normal(mu, sqrt(phi*mu)) — corrects for overdispersion
                p_bun = poisson_bundles.get(stat)
                if p_bun is not None and feats is not None and line is not None:
                    mu, sigma = predict_mu_sigma(p_bun, feats)
                    if mu is not None:
                        po, pu, ev_val = pick_ev(mu, line, sigma)
                        p_ev  = ev_val
                        p_hit = po if (edge is None or edge >= 0) else pu
            else:
                not_in_db.append(player)

        signal = ""
        if edge is not None:
            if edge >= 1.5:    signal = "OVER ▲"
            elif edge <= -1.5: signal = "UNDER ▼"

        inj_badge = injury_badge(player, sport)

        results.append({
            "Player":    player,
            "Injury":    inj_badge,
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
            "P(hit)":    round(p_hit, 3) if p_hit is not None else None,
            "EV":        round(p_ev,  3) if p_ev  is not None else None,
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
        if "EV" in out.columns and out["EV"].notna().any():
            top_ev = out[out["EV"].notna()].nlargest(3, "EV")
            if not top_ev.empty:
                print("\n  🎯 Top EV picks:")
                for _, r in top_ev.iterrows():
                    side = "OVER" if (r["Edge"] is not None and r["Edge"] >= 0) else "UNDER"
                    print(f"     {r['Player']} {r['Stat']} {side} {r['Line']} | P(hit)={r['P(hit)']:.1%} | EV={r['EV']:+.3f}")
        overs    = (out["Signal"] == "OVER ▲").sum()
        unders   = (out["Signal"] == "UNDER ▼").sum()
        no_edge  = out["Signal"].isin(["", None]).sum()
        no_data  = out["Median"].isna().sum()
        injured  = out["Injury"].str.startswith("🏥").sum()
        print(f"\n  OVER: {overs}  |  UNDER: {unders}  |  No edge: {no_edge}  |  No DB data: {no_data}", end="")
        if injured:
            print(f"  |  🏥 Out/Doubtful: {injured} (excluded from --track)", end="")
        print()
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
            out["Opponent"].astype(str).str.strip().ne("") &   # skip if opponent unknown — would never grade
            ~out["Injury"].str.startswith("🏥")               # skip Out/Doubtful players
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
                p_hit     = r["P(hit)"] if "P(hit)" in r.index and pd.notna(r["P(hit)"]) else None,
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
