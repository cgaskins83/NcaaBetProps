# config.py
import logging
import os

# Set up global logging for the stream/terminal
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# DB_PATH env var lets Render point to the persistent disk without code changes.
# Local dev falls back to the repo root.
_ROOT = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.environ.get("DB_PATH", os.path.join(_ROOT, "ncaa_wbk_props.db"))
API_BASE_URL = "https://ncaa-api.henrygd.me"
RATE_LIMIT_DELAY = 0.25  # seconds to sleep to avoid getting banned
SPORT_PATH = "basketball-women/d1"