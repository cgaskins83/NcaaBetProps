# dry_run.py
import logging
import sys
from scraper import NCAAScraper

# 1. Setup bulletproof logging to avoid the 'levelname' error
root = logging.getLogger()
root.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
root.addHandler(handler)

def test_api_connection():
    logging.info("🚀 Starting Dry Run: Testing API Connection...")
    
    scraper = NCAAScraper()
    
    # We'll test with a recent date (yesterday)
    test_date = "2026/02/10" 
    
    # 2. Test Scoreboard (The daily list of games)
    logging.info(f"Step 1: Fetching scoreboard for {test_date}...")
    scoreboard = scraper.fetch_scoreboard(test_date)
    games = scoreboard.get('games', [])
    
    if not games:
        logging.error("❌ Failed: No games found. Check your API URL or internet connection.")
        return
    
    logging.info(f"✅ Success: Found {len(games)} games.")
    
    # 3. Test Boxscore (Taking the first game as a sample)
    sample_game = games[0]
    game_url = sample_game.get('game', {}).get('url', '')
    game_id = game_url.split('/')[-1] if game_url else None
    
    if not game_id:
        logging.error("❌ Failed: Could not extract Game ID from the URL.")
        return

    logging.info(f"Step 2: Fetching boxscore for Game ID: {game_id}...")
    boxscore = scraper.fetch_boxscore(game_id)
    
    # 4. Test Parsing (Turning JSON into a DataFrame)
    logging.info("Step 3: Attempting to parse player data...")
    player_df = scraper.parse_players_from_boxscore(boxscore, game_id, test_date)
    
    if player_df.empty:
        logging.error("❌ Failed: Parser returned an empty DataFrame.")
    else:
        logging.info(f"✅ Success! Parsed {len(player_df)} player records.")
        print("\n--- SAMPLE DATA PREVIEW ---")
        print(player_df[['player_name', 'points', 'minutes']].head())
        print("\n🎉 Dry run complete. Your scraper is ready for the full season!")

if __name__ == "__main__":
    test_api_connection()