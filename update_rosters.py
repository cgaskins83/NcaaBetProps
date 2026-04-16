"""
update_rosters.py
─────────────────
Pulls current NBA and WNBA rosters from ESPN's public API and upserts them
into the `current_rosters` table. Run this any time trades or signings happen.

USAGE:
  python3 update_rosters.py          # NBA + WNBA
  python3 update_rosters.py --nba    # NBA only
  python3 update_rosters.py --wnba   # WNBA only (run before May season start)
"""

import argparse
import sqlite3
import unicodedata
from datetime import datetime

import requests

from config import DB_NAME


# ── ESPN API endpoints ────────────────────────────────────────────────────────
ESPN = {
    "NBA":  "https://site.api.espn.com/apis/site/v2/sports/basketball/nba",
    "WNBA": "https://site.api.espn.com/apis/site/v2/sports/basketball/wnba",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}


# ── DB helpers ────────────────────────────────────────────────────────────────

def ensure_table(conn: sqlite3.Connection):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS current_rosters (
            player_name  TEXT NOT NULL,
            team_name    TEXT NOT NULL,
            team_abbr    TEXT NOT NULL,
            sport        TEXT NOT NULL,
            position     TEXT,
            updated_at   TEXT NOT NULL,
            PRIMARY KEY (player_name, sport)
        )
    """)
    conn.commit()


def _normalize(name: str) -> str:
    """Lowercase + strip accents — same logic as fetch_prizepicks_lines.py."""
    name = "".join(
        c for c in unicodedata.normalize("NFD", name)
        if unicodedata.category(c) != "Mn"
    )
    for suffix in (" jr.", " jr", " ii", " iii", " iv"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    return name.strip().lower()


# ── ESPN fetchers ─────────────────────────────────────────────────────────────

def fetch_teams(sport: str) -> list[dict]:
    """Return list of {id, name, abbreviation} for every franchise."""
    url = f"{ESPN[sport]}/teams"
    r = requests.get(url, headers=HEADERS, params={"limit": 50}, timeout=15)
    r.raise_for_status()
    sports_data = r.json().get("sports", [{}])[0]
    leagues_data = sports_data.get("leagues", [{}])[0]
    return [
        {
            "id":   t["team"]["id"],
            "name": t["team"]["displayName"],
            "abbr": t["team"]["abbreviation"],
        }
        for t in leagues_data.get("teams", [])
    ]


def fetch_roster(sport: str, team_id: str) -> list[dict]:
    """Return list of {name, position} for a given team."""
    url = f"{ESPN[sport]}/teams/{team_id}/roster"
    r = requests.get(url, headers=HEADERS, timeout=15)
    if r.status_code == 404:
        return []
    r.raise_for_status()
    athletes = r.json().get("athletes", [])
    players = []
    for group in athletes:
        # ESPN groups players by position category
        if isinstance(group, dict) and "items" in group:
            items = group["items"]
        elif isinstance(group, dict) and "displayName" in group:
            # flat list format
            items = [group]
        else:
            continue
        for p in items:
            players.append({
                "name":     p.get("displayName", p.get("fullName", "")),
                "position": p.get("position", {}).get("abbreviation", "") if isinstance(p.get("position"), dict) else "",
            })
    return players


# ── Main ──────────────────────────────────────────────────────────────────────

def update_sport(sport: str, conn: sqlite3.Connection) -> int:
    print(f"\n{'─'*50}")
    print(f"  {sport} — fetching team list...")
    teams = fetch_teams(sport)
    print(f"  Found {len(teams)} teams")

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    upserted = 0

    for team in teams:
        roster = fetch_roster(sport, team["id"])
        for player in roster:
            name = player["name"].strip()
            if not name:
                continue
            conn.execute("""
                INSERT INTO current_rosters (player_name, team_name, team_abbr, sport, position, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(player_name, sport) DO UPDATE SET
                    team_name  = excluded.team_name,
                    team_abbr  = excluded.team_abbr,
                    position   = excluded.position,
                    updated_at = excluded.updated_at
            """, (name, team["name"], team["abbr"], sport, player["position"], now))
            upserted += 1

        print(f"    {team['abbr']:5s}  {team['name']:<30s}  {len(roster):3d} players")

    conn.commit()
    return upserted


def show_recent_moves(sport: str, conn: sqlite3.Connection):
    """Cross-reference current_rosters against last logged team in player_logs."""
    gender = "N" if sport == "NBA" else "B"
    rows = conn.execute("""
        SELECT cr.player_name, cr.team_abbr AS current_team,
               pl.team_name AS last_logged_team
        FROM current_rosters cr
        JOIN (
            SELECT player_name, team_name
            FROM player_logs
            WHERE gender = ?
            GROUP BY player_name
            HAVING game_date = MAX(game_date)
        ) pl ON lower(pl.player_name) = lower(cr.player_name)
        WHERE cr.sport = ?
          AND lower(cr.team_abbr) != lower(pl.team_name)
          AND lower(cr.team_name) != lower(pl.team_name)
        ORDER BY cr.player_name
    """, (gender, sport)).fetchall()

    if not rows:
        print(f"\n  No team mismatches detected for {sport} — rosters look clean.")
    else:
        print(f"\n  ⚠️  {sport} players whose DB history is from a DIFFERENT team ({len(rows)}):")
        print(f"  {'Player':<28s} {'Current':>8s}  {'Last in DB'}")
        print(f"  {'─'*28} {'─'*8}  {'─'*20}")
        for r in rows:
            print(f"  {r[0]:<28s} {r[1]:>8s}  {r[2]}")


def main():
    parser = argparse.ArgumentParser(description="Update NBA/WNBA rosters from ESPN")
    parser.add_argument("--nba",  action="store_true", help="NBA only")
    parser.add_argument("--wnba", action="store_true", help="WNBA only")
    args = parser.parse_args()

    if args.nba:
        sports = ["NBA"]
    elif args.wnba:
        sports = ["WNBA"]
    else:
        sports = ["NBA", "WNBA"]

    with sqlite3.connect(DB_NAME) as conn:
        conn.row_factory = sqlite3.Row
        ensure_table(conn)

        total = 0
        for sport in sports:
            n = update_sport(sport, conn)
            total += n
            print(f"\n  ✅ {sport}: upserted {n} player-team records")
            show_recent_moves(sport, conn)

        print(f"\n{'─'*50}")
        print(f"  Done. {total} total records in current_rosters.")
        print(f"  Run this script any time a trade happens.\n")


if __name__ == "__main__":
    main()
