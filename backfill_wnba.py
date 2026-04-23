"""
backfill_wnba.py — Backfill historical WNBA game logs from ESPN's API.

Usage:
    python3 backfill_wnba.py                     # 2019-2022 (default)
    python3 backfill_wnba.py --start 2016        # back to 2016
    python3 backfill_wnba.py --start 2021 --end 2022  # specific range
    python3 backfill_wnba.py --check             # report what's already in DB

Fetches ESPN scoreboard + boxscore endpoints for every date in each WNBA season.
Inserts rows into player_logs with gender='B', skipping games already in the DB.

WNBA regular season + playoffs approximate date ranges:
    2016: May 13 – Oct 20
    2017: May 12 – Oct 17
    2018: May 18 – Oct 10
    2019: May 24 – Oct 10
    2020: Jul 25 – Oct 06  (bubble season)
    2021: May 14 – Oct 17
    2022: May 06 – Oct 09
    2023: May 05 – Oct 10
    2024: May 14 – Oct 20
    2025: May 16 – Oct 19
"""

import argparse
import logging
import sqlite3
import sys
import time
from datetime import date, timedelta

import pandas as pd

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from scraper import NCAAScraper
from config import DB_NAME

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# Approximate full-season date windows (inclusive).
# Wide enough to cover late playoffs; the API returns [] for off-season dates so
# over-shooting is harmless (just a few extra API calls).
WNBA_SEASONS = {
    2016: (date(2016, 5, 13), date(2016, 10, 20)),
    2017: (date(2017, 5, 12), date(2017, 10, 17)),
    2018: (date(2018, 5, 18), date(2018, 10, 10)),
    2019: (date(2019, 5, 24), date(2019, 10, 10)),
    2020: (date(2020, 7, 25), date(2020, 10,  6)),   # bubble
    2021: (date(2021, 5, 14), date(2021, 10, 17)),
    2022: (date(2022, 5,  6), date(2022, 10,  9)),
    2023: (date(2023, 5,  5), date(2023, 10, 10)),
    2024: (date(2024, 5, 14), date(2024, 10, 20)),
    2025: (date(2025, 5, 16), date(2025, 10, 19)),
}


def get_existing_game_ids() -> set:
    try:
        with sqlite3.connect(DB_NAME) as conn:
            df = pd.read_sql("SELECT DISTINCT game_id FROM player_logs WHERE gender='B'", conn)
            return set(df["game_id"].astype(str).tolist())
    except Exception:
        return set()


def report_db_coverage():
    """Print what WNBA seasons are already in the DB."""
    with sqlite3.connect(DB_NAME) as conn:
        try:
            df = pd.read_sql(
                "SELECT substr(game_date,1,4) as yr, COUNT(*) as rows, "
                "COUNT(DISTINCT player_name) as players "
                "FROM player_logs WHERE gender='B' GROUP BY yr ORDER BY yr",
                conn,
            )
        except Exception:
            log.warning("No WNBA data in DB yet.")
            return
    print("\nCurrent WNBA coverage in DB:")
    print(df.to_string(index=False))
    print()


def backfill_season(year: int, scraper: NCAAScraper, existing_ids: set) -> int:
    """Fetch all games for one WNBA season. Returns count of new rows inserted."""
    if year not in WNBA_SEASONS:
        log.warning(f"Year {year} not in WNBA_SEASONS map — skipping.")
        return 0

    start_dt, end_dt = WNBA_SEASONS[year]
    log.info(f"=== WNBA {year}: {start_dt} → {end_dt} ===")

    current   = start_dt
    new_rows  = 0
    api_calls = 0

    while current <= end_dt:
        date_api = current.strftime("%Y%m%d")
        date_db  = current.strftime("%Y/%m/%d")

        scoreboard = scraper.fetch_scoreboard(date_api)
        api_calls += 1
        events = scoreboard.get("events", [])

        for event in events:
            g_id   = str(event.get("id", ""))
            status = event.get("status", {}).get("type", {}).get("name", "")

            if not g_id or status != "STATUS_FINAL":
                continue
            if g_id in existing_ids:
                continue

            log.info(f"  [{date_db}] Fetching game {g_id}…")
            box_data = scraper.fetch_boxscore(g_id)
            api_calls += 1

            if not box_data:
                log.warning(f"  ⚠️  No boxscore for {g_id}")
                continue

            df = scraper.parse_players_from_boxscore(box_data, g_id, date_db)
            if df.empty:
                continue

            try:
                with sqlite3.connect(DB_NAME) as conn:
                    conn.execute("DELETE FROM player_logs WHERE game_id = ?", (g_id,))
                    df.to_sql("player_logs", conn, if_exists="append", index=False)
                    new_rows += len(df)
                    existing_ids.add(g_id)
                    log.info(f"  ✅  Saved {len(df)} rows for game {g_id}")
            except Exception as e:
                log.error(f"  ❌  DB error for {g_id}: {e}")

        # Polite pacing: 10 requests/sec max
        if api_calls % 10 == 0:
            time.sleep(1.0)
        else:
            time.sleep(0.1)

        current += timedelta(days=1)

    log.info(f"=== WNBA {year} done — {new_rows:,} new rows ===")
    return new_rows


def main():
    parser = argparse.ArgumentParser(description="Backfill historical WNBA game logs from ESPN")
    parser.add_argument("--start", type=int, default=2019,
                        help="First season year to backfill (default: 2019)")
    parser.add_argument("--end",   type=int, default=2022,
                        help="Last season year to backfill (default: 2022)")
    parser.add_argument("--check", action="store_true",
                        help="Report current DB coverage and exit")
    args = parser.parse_args()

    report_db_coverage()
    if args.check:
        return

    years = list(range(args.start, args.end + 1))
    log.info(f"Backfilling WNBA seasons: {years}")

    scraper     = NCAAScraper(sport_path="wnba", gender="B")
    existing    = get_existing_game_ids()
    log.info(f"Already in DB: {len(existing):,} WNBA game IDs")

    total = 0
    for year in years:
        total += backfill_season(year, scraper, existing)

    report_db_coverage()
    log.info(f"✅ Backfill complete — {total:,} new rows added across {len(years)} season(s)")


if __name__ == "__main__":
    main()
