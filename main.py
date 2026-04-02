# main.py
from database import setup_database, save_dataframe_to_db
from scraper import NCAAScraper
from features import load_raw_data, build_player_features
from model import train_points_model
from config import logging


def main():
    logging.info("--- WBB Prop Predictor Initializing ---")

    # 1. Ensure DB is ready
    setup_database()

    # 2. Scrape a sample date for testing
    scraper = NCAAScraper()
    test_date = "2025/11/15"

    scoreboard = scraper.fetch_scoreboard(test_date)
    games = scoreboard.get('events', scoreboard.get('games', []))

    if games:
        logging.info(f"Found {len(games)} games on {test_date}. Parsing...")
        for game in games:
            game_url = game.get('game', {}).get('url', '')
            game_id  = game.get('id') or (game_url.split('/')[-1] if game_url else None)
            if game_id:
                boxscore = scraper.fetch_boxscore(game_id)
                player_df = scraper.parse_players_from_boxscore(boxscore, game_id, test_date)
                if not player_df.empty:
                    try:
                        save_dataframe_to_db(player_df, 'player_logs')
                    except Exception:
                        pass  # ignore duplicates

    # 3. Engineer features and train
    logging.info("Building features and training model...")
    raw_df = load_raw_data()
    if not raw_df.empty:
        train_points_model()


if __name__ == "__main__":
    main()
