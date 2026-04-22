import pandas as pd
import sqlite3
import logging
import sys
from datetime import datetime, timedelta
from scraper import NCAAScraper
from grade import grade_pending_predictions

# Setup logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

from config import DB_NAME

def get_existing_game_ids():
    """Checks the DB so we don't scrape the same game twice."""
    try:
        with sqlite3.connect(DB_NAME) as conn:
            df = pd.read_sql_query("SELECT DISTINCT game_id FROM player_logs", conn)
            return set(df['game_id'].tolist())
    except Exception:
        return set()

def update_daily(force_refresh=False, sport_path='womens-college-basketball', gender='W'):
    scraper = NCAAScraper(sport_path=sport_path, gender=gender)
    existing_ids = get_existing_game_ids() if not force_refresh else set()
    
    if force_refresh:
        logging.info("🚀 FORCE MODE: Ignoring existing IDs to refresh recent data.")

    # We check the last 3 days to catch any late-night or weekend games
    today = datetime.now()
    date_objs = [today - timedelta(days=i) for i in range(30)]
    
    new_records_count = 0
    
    for d_obj in date_objs:
        # Format for display/DB and format for ESPN API
        date_str_db = d_obj.strftime("%Y/%m/%d")
        date_str_api = d_obj.strftime("%Y%m%d") 
        
        logging.info(f"🔍 Checking {date_str_db} via ESPN API...")
        scoreboard = scraper.fetch_scoreboard(date_str_db)
        
        # ESPN hides games in the 'events' list
        events = scoreboard.get('events', [])
        logging.info(f"   -> Found {len(events)} total games on the schedule.")
        
        for event in events:
            g_id = str(event.get('id'))
            
            # 1. Skip if we already have it (unless forcing)
            if g_id in existing_ids:
                continue

            # 2. Only pull games that are actually over
            status = event.get('status', {}).get('type', {}).get('name', '')
            if status != 'STATUS_FINAL':
                # logging.info(f"   ⏩ Skipping {g_id}: Status is {status}")
                continue

            logging.info(f"   🚀 Fetching NEW Game: {g_id}")
            box_data = scraper.fetch_boxscore(g_id)
            
            if not box_data:
                logging.warning(f"   ⚠️ Could not retrieve boxscore for {g_id}")
                continue
            
            # Use our new ESPN-compatible parser in scraper.py
            df = scraper.parse_players_from_boxscore(box_data, g_id, date_str_db)
            
            if not df.empty:
                try:
                    with sqlite3.connect(DB_NAME) as conn:
                        # Clean out old version if it exists to prevent duplicates
                        conn.execute("DELETE FROM player_logs WHERE game_id = ?", (g_id,))
                        
                        # Save the new data
                        df.to_sql('player_logs', conn, if_exists='append', index=False)
                        new_records_count += len(df)
                        logging.info(f"   ✅ Saved {len(df)} player rows for Game {g_id}")
                except Exception as e:
                    logging.error(f"   ❌ Database error: {e}")

    logging.info(f"🏁 UPDATE COMPLETE! Total new rows processed: {new_records_count}")

    # Auto-grade any tracked predictions that now have actual results
    try:
        graded = grade_pending_predictions()
        if graded:
            logging.info(f"✅ Auto-graded {graded} model prediction(s).")
    except Exception as e:
        logging.warning(f"⚠️  Prediction grading failed (non-fatal): {e}")

if __name__ == "__main__":
    # Usage: 'python update_today.py' or 'python update_today.py --force'
    force = "--force" in sys.argv

    # ── Auto-refresh pick'em platform tokens ───────────────────────────────────
    # Runs before data updates so fresh tokens are ready for any CLI calls
    # made during or after the update. Silently skips platforms with no creds.
    try:
        from token_manager import refresh_all, token_age_hours
        # Only refresh if token is older than 20 hours (avoids hammering login API)
        needs_refresh = any(
            (token_age_hours(p) or 999) > 20
            for p in ["prizepicks", "underdog", "dabble"]
        )
        if needs_refresh:
            logging.info("=== Refreshing pick'em platform tokens ===")
            results = refresh_all(silent_if_no_creds=True)
            for platform, ok in results.items():
                if ok:
                    logging.info(f"   ✅ {platform.title()} token refreshed")
                elif ok is False:
                    pass  # no creds stored — silent skip
        else:
            logging.info("=== Platform tokens still fresh — skipping refresh ===")
    except Exception as exc:
        logging.warning(f"=== Token refresh failed (non-fatal): {exc} ===")
    sports = [
        ("NCAAW", 'womens-college-basketball', 'W'),
        ("NCAAM", 'mens-college-basketball',   'M'),
        ("WNBA",  'wnba',                      'B'),
        ("NBA",   'nba',                        'N'),
    ]
    for name, path, gender in sports:
        logging.info(f"=== {name} Update ===")
        try:
            update_daily(force_refresh=force, sport_path=path, gender=gender)
        except Exception as exc:
            logging.error(f"=== {name} update failed: {exc} — continuing to next sport ===")

    # ── Weekly model retraining (Mondays only) ─────────────────────────────────
    # Run after all sports have been updated so the training data is fresh.
    # Render cron fires daily at noon UTC; the weekday check keeps retraining weekly.
    if datetime.now().weekday() == 0:   # 0 = Monday
        logging.info("=== Monday retraining run ===")
        try:
            from retrain import retrain_gender, GENDER_TO_SPORT
            all_stats = ['points', 'rebounds', 'assists', 'steals', 'blocks', 'threepm']
            for _, _, gender in sports:
                retrain_gender(gender, all_stats)
            logging.info("=== Retraining complete ===")
        except Exception as exc:
            logging.error(f"=== Retraining failed (non-fatal): {exc} ===")