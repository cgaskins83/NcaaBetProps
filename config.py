# config.py
import logging

# Set up global logging for the stream/terminal
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

DB_NAME = "ncaa_wbk_props.db"
API_BASE_URL = "https://ncaa-api.henrygd.me"
RATE_LIMIT_DELAY = 0.25  # seconds to sleep to avoid getting banned
SPORT_PATH = "basketball-women/d1"