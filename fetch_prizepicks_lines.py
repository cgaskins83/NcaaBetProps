"""
fetch_prizepicks_lines.py
Fetches today's NBA/WNBA prop lines from PrizePicks and stores them
in your CLNcaabets SQLite database. Run this daily before games tip off.
"""

import requests
import sqlite3
import json
from datetime import date
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
DB_PATH = Path(__file__).parent / "cln_ncaabets.db"   # adjust if your db name differs
PRIZEPICKS_URL = "https://api.prizepicks.com/projections"
TARGET_LEAGUES = {"NBA", "WNBA"}
TARGET_STATS   = {"points", "assists", "rebounds", "pts+reb+ast", "3-pt made"}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
    "Accept": "application/json",
}

# ── DB setup ──────────────────────────────────────────────────────────────────
CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS prop_lines (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    fetch_date    TEXT    NOT NULL,
    league        TEXT    NOT NULL,
    player_name   TEXT    NOT NULL,
    team          TEXT,
    stat_type     TEXT    NOT NULL,
    line_value    REAL    NOT NULL,
    game_time     TEXT,
    pp_player_id  TEXT,
    raw_json      TEXT,
    created_at    TEXT    DEFAULT (datetime('now')),
    UNIQUE(fetch_date, player_name, stat_type)   -- no duplicate lines per day
);
"""

# ── Fetch ─────────────────────────────────────────────────────────────────────
def fetch_lines() -> list[dict]:
    """Pull raw projections from PrizePicks API."""
    try:
        resp = requests.get(PRIZEPICKS_URL, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as e:
        print(f"[ERROR] Failed to fetch PrizePicks data: {e}")
        return []

    projections = data.get("data", [])
    included    = {item["id"]: item for item in data.get("included", [])}

    lines = []
    for proj in projections:
        attrs = proj.get("attributes", {})
        league = attrs.get("league", "").upper()

        if league not in TARGET_LEAGUES:
            continue

        stat_type = attrs.get("stat_type", "").lower()
        if not any(s in stat_type for s in TARGET_STATS):
            continue

        # resolve player name from included resources
        player_name = attrs.get("name", "Unknown")
        rel_player  = proj.get("relationships", {}).get("new_player", {})
        player_id   = rel_player.get("data", {}).get("id")
        if player_id and player_id in included:
            player_attrs = included[player_id].get("attributes", {})
            player_name  = player_attrs.get("name", player_name)

        lines.append({
            "league":       league,
            "player_name":  player_name,
            "team":         attrs.get("team", None),
            "stat_type":    attrs.get("stat_type", ""),
            "line_value":   float(attrs.get("line_score", 0)),
            "game_time":    attrs.get("start_time", None),
            "pp_player_id": player_id,
            "raw_json":     json.dumps(attrs),
        })

    return lines


# ── Store ─────────────────────────────────────────────────────────────────────
def store_lines(lines: list[dict]) -> tuple[int, int]:
    """Insert lines into DB. Returns (inserted, skipped)."""
    today = date.today().isoformat()
    inserted = skipped = 0

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(CREATE_TABLE)
        for line in lines:
            try:
                conn.execute("""
                    INSERT INTO prop_lines
                        (fetch_date, league, player_name, team, stat_type,
                         line_value, game_time, pp_player_id, raw_json)
                    VALUES
                        (:fetch_date, :league, :player_name, :team, :stat_type,
                         :line_value, :game_time, :pp_player_id, :raw_json)
                """, {**line, "fetch_date": today})
                inserted += 1
            except sqlite3.IntegrityError:
                skipped += 1  # already fetched today — skip quietly
        conn.commit()

    return inserted, skipped


# ── Report ────────────────────────────────────────────────────────────────────
def print_summary(lines: list[dict], inserted: int, skipped: int):
    today = date.today().isoformat()
    print(f"\n{'─'*50}")
    print(f"  PrizePicks Line Fetch — {today}")
    print(f"{'─'*50}")
    print(f"  Lines fetched : {len(lines)}")
    print(f"  Inserted      : {inserted}")
    print(f"  Skipped (dup) : {skipped}")

    if lines:
        print(f"\n  Sample lines:")
        for l in lines[:5]:
            print(f"  {l['league']:4} | {l['player_name']:<22} | "
                  f"{l['stat_type']:<15} | O/U {l['line_value']}")
    print(f"{'─'*50}\n")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("Fetching PrizePicks lines...")
    lines = fetch_lines()

    if not lines:
        print("[WARN] No lines returned. Check the endpoint or your filters.")
        return

    inserted, skipped = store_lines(lines)
    print_summary(lines, inserted, skipped)


if __name__ == "__main__":
    main()
