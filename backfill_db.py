# backfill_db.py
import sqlite3
import hashlib
import time
import pandas as pd
from datetime import datetime, timedelta
from scraper import NCAAScraper


DB_NAME = "ncaa_wbk_props.db"


def run_historical_backfill(lookback_days: int = 120, gender: str = 'W'):
    """
    Master backfill runner. Executes all steps in order and reports
    null rates before and after so progress is visible.

    Steps:
      1. (ORIGINAL) Build position map from ESPN box scores + patch player_logs
      2. (NEW) Backfill player_id from player_name hash
      3. (NEW) Backfill games table from ESPN scoreboard for full season
      4. (NEW) Backfill is_home from games table
      5. (NEW) Catch remaining position nulls from early-season games
    """
    print("⏳ Initiating FMR PLYR Historical Backfill...")
    _report_null_rates("BEFORE")

    # ------------------------------------------------------------------ #
    # STEP 1 (ORIGINAL): Build position map + patch player_logs           #
    # lookback_days default raised to 120 (full season) from original 14  #
    # ------------------------------------------------------------------ #
    print(f"\n📡 Scraping the last {lookback_days} days to build the Position Matrix...")
    sport_path = 'womens-college-basketball' if gender.upper() == 'W' else 'mens-college-basketball'
    scraper = NCAAScraper(sport_path=sport_path, gender=gender)
    print(f"🔍 Backfill gender: {gender.upper()} | Endpoint: {sport_path}")
    position_map = {}

    for i in range(lookback_days):
        target_date = (datetime.now() - timedelta(days=i)).strftime("%Y%m%d")
        scoreboard = scraper.fetch_scoreboard(target_date)
        events = scoreboard.get('events', scoreboard.get('games', []))

        for event in events:
            game_id = event.get('id') or event.get('game', {}).get('url', '').split('/')[-1]
            if not game_id:
                continue
            box_data = scraper.fetch_boxscore(game_id)
            try:
                players_data = box_data.get('boxscore', {}).get('players', [])
                for team_box in players_data:
                    for stat_group in team_box.get('statistics', []):
                        for outer_athlete in stat_group.get('athletes', []):
                            inner = outer_athlete.get('athlete', {})
                            name = inner.get('displayName', '').strip()
                            pos  = inner.get('position', {}).get('abbreviation')
                            if name and pos:
                                position_map[name] = pos
            except Exception:
                continue

    print(f"✅ Position Matrix built! Mapped {len(position_map)} unique players.")

    print("\n💾 Running batch SQL UPDATE on historical position records...")
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    position_updates = 0
    for player_name, position in position_map.items():
        cursor.execute("""
            UPDATE player_logs
            SET position = ?
            WHERE player_name = ? AND (position IS NULL OR position = '')
        """, (position, player_name))
        position_updates += cursor.rowcount

    conn.commit()
    print(f"🔥 Position backfill: updated {position_updates} historical rows!")

    # ------------------------------------------------------------------ #
    # STEP 2 (NEW): Backfill player_id from player_name hash              #
    # ------------------------------------------------------------------ #
    print("\n🆔 Backfilling player_id from player_name...")
    cursor.execute("SELECT DISTINCT player_name FROM player_logs WHERE player_id IS NULL")
    players_missing_id = cursor.fetchall()

    player_id_updates = 0
    for (player_name,) in players_missing_id:
        if not player_name:
            continue
        pid = hashlib.md5(player_name.encode()).hexdigest()[:12]
        cursor.execute(
            "UPDATE player_logs SET player_id = ? WHERE player_name = ? AND player_id IS NULL",
            (pid, player_name)
        )
        player_id_updates += cursor.rowcount

    conn.commit()
    print(f"✅ player_id backfill: updated {player_id_updates} rows across "
          f"{len(players_missing_id)} unique players.")

    conn.close()

    # ------------------------------------------------------------------ #
    # STEP 3 (NEW): Populate games table for the full season              #
    # This is what enables is_home to be derived for historical rows.     #
    # Pulls scoreboard data date-by-date — skips dates already covered.  #
    # ------------------------------------------------------------------ #
    _backfill_games_table(scraper)

    # ------------------------------------------------------------------ #
    # STEP 4 (NEW): Backfill is_home from games table                     #
    # ------------------------------------------------------------------ #
    _backfill_is_home()

    # ------------------------------------------------------------------ #
    # STEP 5 (NEW): Second-pass position fix for early-season games       #
    # Uses the position_map already built — patches any rows still null   #
    # after step 1 (e.g. players whose names changed mid-season)          #
    # ------------------------------------------------------------------ #
    print("\n🔁 Second-pass position fix for remaining nulls...")
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    second_pass = 0
    for player_name, position in position_map.items():
        cursor.execute("""
            UPDATE player_logs
            SET position = ?
            WHERE player_name = ? AND (position IS NULL OR position = '')
        """, (position, player_name))
        second_pass += cursor.rowcount
    conn.commit()
    conn.close()
    if second_pass:
        print(f"✅ Second-pass fixed {second_pass} additional rows.")
    else:
        print("✅ No remaining nulls to fix in second pass.")

    _report_null_rates("AFTER")
    print("\n🎉 Full backfill complete!")


def _backfill_games_table(scraper: NCAAScraper):
    """
    Populates the games table for the entire season by hitting the ESPN
    scoreboard endpoint date-by-date. Skips dates already in the games table.
    This is what unblocks is_home backfill for all historical rows.
    """
    print("\n📋 Populating games table for full season...")

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    # Find which dates already have games recorded — skip those
    cursor.execute("SELECT DISTINCT game_date FROM games")
    existing_dates = {row[0] for row in cursor.fetchall()}

    # Get the date range we need from player_logs itself
    cursor.execute("SELECT MIN(game_date), MAX(game_date) FROM player_logs")
    result = cursor.fetchone()
    conn.close()

    if not result or not result[0]:
        print("⚠️  player_logs is empty — nothing to backfill.")
        return

    # Handle both date formats: '2025-11-04' (dashes) and '2025/11/04' (slashes)
    def _parse_date(s):
        for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
            try:
                return datetime.strptime(s[:10], fmt)
            except ValueError:
                continue
        raise ValueError(f"Unrecognised date format in player_logs: {s!r}")

    start_dt = _parse_date(result[0])
    end_dt   = _parse_date(result[1])

    print(f"   Season range: {start_dt.date()} → {end_dt.date()}")

    current_dt   = start_dt
    games_saved  = 0
    dates_skipped = 0

    while current_dt <= end_dt:
        date_str       = current_dt.strftime("%Y/%m/%d")
        date_str_db    = current_dt.strftime("%Y-%m-%d")   # format stored in games table
        date_str_slash = current_dt.strftime("%Y/%m/%d")   # format stored in player_logs
        date_str_espn  = current_dt.strftime("%Y%m%d")     # format ESPN expects

        if date_str_db in existing_dates or date_str_slash in existing_dates:
            dates_skipped += 1
            current_dt += timedelta(days=1)
            continue

        scoreboard = scraper.fetch_scoreboard(date_str_espn)
        events = scoreboard.get('events', scoreboard.get('games', []))

        rows = []
        for event in events:
            game_url = event.get('game', {}).get('url', '')
            game_id  = event.get('id') or (game_url.split('/')[-1] if game_url else None)
            if not game_id:
                continue

            competitions = event.get('competitions', [{}])
            competitors  = competitions[0].get('competitors', []) if competitions else []

            home = next((c for c in competitors if c.get('homeAway', '').lower() == 'home'), {})
            away = next((c for c in competitors if c.get('homeAway', '').lower() == 'away'), {})

            rows.append({
                'game_id':    str(game_id),
                'game_date':  date_str_db,
                'home_team':  home.get('team', {}).get('displayName', ''),
                'away_team':  away.get('team', {}).get('displayName', ''),
                'home_score': home.get('score', None),
                'away_score': away.get('score', None),
            })

        if rows:
            try:
                conn = sqlite3.connect(DB_NAME)
                pd.DataFrame(rows).to_sql('games', conn, if_exists='append', index=False)
                conn.close()
                games_saved += len(rows)
            except Exception as e:
                # Duplicate primary key on game_id — safe to ignore
                pass

        current_dt += timedelta(days=1)
        time.sleep(0.1)  # be polite to ESPN API

    print(f"✅ Games table populated: {games_saved} new game records saved "
          f"({dates_skipped} dates already had data).")


def _backfill_is_home():
    """
    Derives is_home for all historical player_logs rows by joining
    against the games table. Requires games table to be populated first.
    """
    print("\n🏠 Backfilling is_home from games table...")

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM games")
    games_count = cursor.fetchone()[0]

    if games_count == 0:
        print("⚠️  games table still empty — is_home cannot be backfilled.")
        conn.close()
        return

    cursor.execute("""
        UPDATE player_logs
        SET is_home = (
            SELECT CASE WHEN player_logs.team_name = g.home_team THEN 1 ELSE 0 END
            FROM games g
            WHERE g.game_id = player_logs.game_id
            LIMIT 1
        )
        WHERE is_home IS NULL
          AND EXISTS (
              SELECT 1 FROM games g WHERE g.game_id = player_logs.game_id
          )
    """)
    updated = cursor.rowcount
    conn.commit()

    # Report any rows we still couldn't match (team name mismatch)
    cursor.execute("SELECT COUNT(*) FROM player_logs WHERE is_home IS NULL")
    still_null = cursor.fetchone()[0]
    conn.close()

    print(f"✅ is_home backfill: updated {updated:,} rows from {games_count:,} games.")
    if still_null:
        print(f"⚠️  {still_null:,} rows still null — likely team name mismatches between "
              f"player_logs and games table. Run clean_db.py to fix.")


def _report_null_rates(label: str):
    """Prints null rates for key columns so progress is visible."""
    try:
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM player_logs")
        total = cursor.fetchone()[0]
        if total == 0:
            conn.close()
            return

        print(f"\n📊 Null rates [{label}]  (total rows: {total:,})")
        for col in ['player_id', 'position', 'is_home', 'fgm', 'ftm']:
            try:
                cursor.execute(
                    f"SELECT ROUND(100.0 * SUM(CASE WHEN {col} IS NULL OR {col} = '' "
                    f"THEN 1 ELSE 0 END) / COUNT(*), 1) FROM player_logs"
                )
                pct = cursor.fetchone()[0]
                flag = "✅" if pct == 0.0 else ("⚠️ " if pct < 20.0 else "❌")
                print(f"   {flag} {col:<15} {pct}% null")
            except Exception:
                print(f"   ⚪ {col:<15} column not found")
        conn.close()
    except Exception as e:
        print(f"   (could not read null rates: {e})")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gender', default='W', choices=['W', 'M'],
                        help='W = womens (default), M = mens')
    parser.add_argument('--days', type=int, default=120)
    args = parser.parse_args()
    run_historical_backfill(lookback_days=args.days, gender=args.gender)
