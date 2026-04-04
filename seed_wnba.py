# seed_wnba.py
# One-time historical scrape for WNBA.
# Uses ESPN's WNBA endpoint and stamps rows with gender='B'.
# Run ONCE to build the WNBA historical dataset.
# After that, your cron job / update_today.py handles daily updates.
#
# Usage:
#   python seed_wnba.py              # last 120 days (covers a full WNBA season)
#   python seed_wnba.py --days 200   # extend lookback for more history

import time
import sqlite3
import argparse
from datetime import datetime, timedelta
from database import setup_database
from scraper import NCAAScraper

DB_NAME = "ncaa_wbk_props.db"


def seed_wnba_data(lookback_days: int = 120):
    print(f"🏀 WNBA — Historical Seed Starting ({lookback_days} days)...")
    setup_database()

    scraper = NCAAScraper(sport_path="wnba", gender="B")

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

            # Skip if already in DB (idempotent)
            conn   = sqlite3.connect(DB_NAME)
            exists = conn.execute(
                "SELECT 1 FROM player_logs WHERE game_id=? AND gender='B' LIMIT 1",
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

        if i % 10 == 0:
            print(f"  Progress: {lookback_days - i}/{lookback_days} days "
                  f"| Saved: {total_saved:,} rows | Skipped: {total_skipped} duplicate games")

    print(f"\n✅ WNBA seed complete — {total_saved:,} player-game rows saved.")
    print("Next steps:")
    print("  1. python3 predict_team.py --gender B    # train player prop models")
    print("  2. python3 predict_matchup.py --gender B # train spread model")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--days', type=int, default=120,
                        help='How many days back to scrape (default: 120)')
    args = parser.parse_args()
    seed_wnba_data(lookback_days=args.days)
