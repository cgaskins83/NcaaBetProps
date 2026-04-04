# seed_nba.py
# One-time historical scrape for NBA.
# Uses ESPN's NBA endpoint and stamps rows with gender='N'.
# Run ONCE to build the NBA historical dataset.
# After that, update_today.py handles daily updates.
#
# Usage:
#   python seed_nba.py              # last 180 days (covers most of current NBA season)
#   python seed_nba.py --days 365   # full season + prior season

import time
import sqlite3
import argparse
from datetime import datetime, timedelta
from database import setup_database
from scraper import NCAAScraper

DB_NAME = "ncaa_wbk_props.db"


def seed_nba_data(lookback_days: int = 180):
    print(f"🏀 NBA — Historical Seed Starting ({lookback_days} days)...")
    setup_database()

    scraper = NCAAScraper(sport_path="nba", gender="N")

    total_saved   = 0
    total_skipped = 0

    for i in range(lookback_days - 1, -1, -1):
        target_date = (datetime.now() - timedelta(days=i)).strftime("%Y/%m/%d")
        espn_date   = target_date.replace("/", "")

        scoreboard = scraper.fetch_scoreboard(espn_date)
        events     = scoreboard.get('events', scoreboard.get('games', []))

        if not events:
            continue

        for event in events:
            game_url = event.get('game', {}).get('url', '')
            game_id  = event.get('id') or (game_url.split('/')[-1] if game_url else None)
            if not game_id:
                continue

            # Only pull completed games
            status = event.get('status', {}).get('type', {}).get('name', '')
            if status != 'STATUS_FINAL':
                continue

            # Skip if already in DB (idempotent)
            conn   = sqlite3.connect(DB_NAME)
            exists = conn.execute(
                "SELECT 1 FROM player_logs WHERE game_id=? AND gender='N' LIMIT 1",
                (str(game_id),)
            ).fetchone()
            conn.close()
            if exists:
                total_skipped += 1
                continue

            boxscore  = scraper.fetch_boxscore(game_id)
            player_df = scraper.parse_players_from_boxscore(boxscore, game_id, target_date)

            if not player_df.empty:
                try:
                    conn = sqlite3.connect(DB_NAME)
                    player_df.to_sql('player_logs', conn, if_exists='append', index=False)
                    conn.close()
                    total_saved += len(player_df)
                except Exception:
                    pass  # duplicate log_id — already have this game

        time.sleep(0.25)

        if i % 20 == 0:
            print(f"  Progress: {lookback_days - i}/{lookback_days} days "
                  f"| Saved: {total_saved:,} rows | Skipped: {total_skipped} duplicate games")

    print(f"\n✅ NBA seed complete — {total_saved:,} player-game rows saved.")
    print("Next steps:")
    print("  1. python3 predict_team.py --gender N    # train player prop models")
    print("  2. python3 predict_matchup.py --gender N # train spread model")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--days', type=int, default=180,
                        help='How many days back to scrape (default: 180)')
    args = parser.parse_args()
    seed_nba_data(lookback_days=args.days)
