# seed_ncaam.py
# One-time historical scrape for NCAA Men's Basketball.
# Mirrors seed_db.py exactly but uses the mens ESPN endpoint.
# Run ONCE to build the mens historical dataset.
# After that, your cron job should call scraper with gender='M'.

import time
import sqlite3
import pandas as pd
from datetime import datetime, timedelta
from database import setup_database
from scraper import NCAAScraper

DB_NAME = "ncaa_wbk_props.db"
LOOKBACK_DAYS = 120   # full season


def seed_mens_data():
    print("🏀 NCAA Men's Basketball — Historical Seed Starting...")
    setup_database()

    scraper = NCAAScraper(
        sport_path="mens-college-basketball",
        gender="M"
    )

    total_saved = 0
    total_skipped = 0

    for i in range(LOOKBACK_DAYS - 1, -1, -1):
        target_date = (datetime.now() - timedelta(days=i)).strftime("%Y/%m/%d")
        espn_date   = target_date.replace("/", "")

        scoreboard = scraper.fetch_scoreboard(espn_date)
        events = scoreboard.get('events', scoreboard.get('games', []))

        if not events:
            continue

        for event in events:
            game_url = event.get('game', {}).get('url', '')
            game_id  = event.get('id') or (game_url.split('/')[-1] if game_url else None)
            if not game_id:
                continue

            # Skip if already in DB (idempotent)
            conn = sqlite3.connect(DB_NAME)
            exists = conn.execute(
                "SELECT 1 FROM player_logs WHERE game_id=? AND gender='M' LIMIT 1",
                (str(game_id),)
            ).fetchone()
            conn.close()
            if exists:
                total_skipped += 1
                continue

            boxscore = scraper.fetch_boxscore(game_id)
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
            print(f"  Progress: {LOOKBACK_DAYS - i}/{LOOKBACK_DAYS} days "
                  f"| Saved: {total_saved:,} rows | Skipped: {total_skipped} duplicate games")

    print(f"\n✅ Mens seed complete — {total_saved:,} player-game rows saved.")
    print("Next steps:")
    print("  1. python3 backfill_db.py --gender M")
    print("  2. python3 clean_db.py")
    print("  3. python3 predict_team.py --gender M")


if __name__ == "__main__":
    seed_mens_data()
