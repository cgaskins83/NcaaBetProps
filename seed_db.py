# seed_db.py
import time
import pandas as pd
import sqlite3
import sys
from datetime import datetime, timedelta
from scraper import NCAAScraper
from database import setup_database

import logging
root = logging.getLogger()
root.setLevel(logging.INFO)
for handler in root.handlers[:]:
    root.removeHandler(handler)
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
root.addHandler(handler)

DB_NAME = "ncaa_wbk_props.db"


def get_existing_game_ids() -> set:
    """Checks the database so we don't scrape the same games twice."""
    try:
        with sqlite3.connect(DB_NAME) as conn:
            query = "SELECT DISTINCT game_id FROM player_logs"
            df = pd.read_sql_query(query, conn)
            return set(df['game_id'].astype(str))
    except Exception:
        return set()


# ---------------------------------------------------------------------------
# Team name cleaner for games table — must stay in sync with scraper.py so
# the JOIN between player_logs.team_name and games.home_team always works.
# ---------------------------------------------------------------------------
_GAMES_TEAM_CLEANER = {
    "Abilene Christian Wildcats": "Abilene Christian",
    "Air Force Falcons": "Air Force", "Akron Zips": "Akron",
    "Alabama A&M Bulldogs": "Alabama A&M", "Alabama Crimson Tide": "Alabama",
    "Alabama State Hornets": "Alabama St.", "Alabama State Lady Hornets": "Alabama St.",
    "Appalachian State Mountaineers": "App State",
    "Arizona State Sun Devils": "Arizona St.", "Arizona Wildcats": "Arizona",
    "Arkansas Razorbacks": "Arkansas", "Arkansas State Red Wolves": "Arkansas St.",
    "Army Black Knights": "Army West Point", "Auburn Tigers": "Auburn",
    "Austin Peay Governors": "Austin Peay", "Ball State Cardinals": "Ball St.",
    "Baylor Bears": "Baylor", "Bethune-Cookman Wildcats": "Bethune-Cookman",
    "Boise State Broncos": "Boise St.", "Boston College Eagles": "Boston College",
    "BYU Cougars": "BYU", "Cal State Northridge Matadors": "CS Northridge",
    "California Golden Bears": "California", "Canisius Golden Griffins": "Canisius",
    "Central Connecticut Blue Devils": "Central Conn.",
    "Charleston Cougars": "Col. of Charleston", "Charlotte 49ers": "Charlotte",
    "Cincinnati Bearcats": "Cincinnati", "Clemson Tigers": "Clemson",
    "Coastal Carolina Chanticleers": "Coastal Carolina",
    "Colorado Buffaloes": "Colorado", "Colorado State Rams": "Colorado St.",
    "Columbia Lions": "Columbia", "UConn Huskies": "UConn",
    "Connecticut Huskies": "UConn", "Coppin State Eagles": "Coppin State",
    "Cornell Big Red": "Cornell", "Creighton Bluejays": "Creighton",
    "Davidson Wildcats": "Davidson", "DePaul Blue Demons": "DePaul",
    "Detroit Mercy Titans": "Detroit Mercy", "Drake Bulldogs": "Drake",
    "Drexel Dragons": "Drexel", "Duke Blue Devils": "Duke",
    "East Tennessee State Buccaneers": "ETSU", "Florida Gators": "Florida",
    "Florida State Seminoles": "Florida State", "Georgia Bulldogs": "Georgia",
    "Georgia Lady Bulldogs": "Georgia", "Georgia Southern Eagles": "Georgia Southern",
    "Georgia Tech Yellow Jackets": "Georgia Tech", "Gonzaga Bulldogs": "Gonzaga",
    "Hampton Pirates": "Hampton", "Hampton Lady Pirates": "Hampton",
    "Harvard Crimson": "Harvard", "Hawaii Rainbow Warriors": "Hawaii",
    "Hawaii Rainbow Wahine": "Hawaii", "Houston Cougars": "Houston",
    "Houston Christian Huskies": "Houston Christian", "Howard Bison": "Howard",
    "Illinois Fighting Illini": "Illinois", "Illinois State Redbirds": "Illinois St.",
    "Indiana Hoosiers": "Indiana", "Iowa Hawkeyes": "Iowa",
    "Iowa State Cyclones": "Iowa State", "Jackson State Tigers": "Jackson St.",
    "James Madison Dukes": "James Madison", "Kansas Jayhawks": "Kansas",
    "Kansas State Wildcats": "Kansas State", "Kent State Golden Flashes": "Kent St.",
    "Kentucky Wildcats": "Kentucky", "Le Moyne Dolphins": "Le Moyne",
    "Liberty Flames": "Liberty", "Lindenwood Lions": "Lindenwood",
    "Little Rock Trojans": "Little Rock",
    "Louisiana Ragin' Cajuns": "Louisiana", "Louisiana Ragin Cajuns": "Louisiana",
    "Louisville Cardinals": "Louisville", "LSU Tigers": "LSU",
    "Marquette Golden Eagles": "Marquette", "Marshall Thundering Herd": "Marshall",
    "Maryland Terrapins": "Maryland", "McNeese Cowboys": "McNeese",
    "McNeese Cowgirls": "McNeese", "Memphis Tigers": "Memphis",
    "Miami Hurricanes": "Miami", "Michigan Wolverines": "Michigan",
    "Michigan State Spartans": "Michigan St.", "Milwaukee Panthers": "Milwaukee",
    "Minnesota Golden Gophers": "Minnesota",
    "Mississippi State Bulldogs": "Mississippi St.",
    "Missouri State Bears": "Missouri St.", "Missouri Tigers": "Missouri",
    "Monmouth Hawks": "Monmouth", "Montana Grizzlies": "Montana",
    "Montana Lady Griz": "Montana",
    "Mount St. Mary's Mountaineers": "Mount St. Mary's",
    "Murray State Racers": "Murray St.", "Navy Midshipmen": "Navy",
    "NC State Wolfpack": "NC State", "Nebraska Cornhuskers": "Nebraska",
    "New Mexico Lobos": "New Mexico", "New Mexico State Aggies": "New Mexico St.",
    "North Carolina Tar Heels": "North Carolina",
    "North Carolina A&T Aggies": "North Carolina A&T",
    "North Dakota Fighting Hawks": "North Dakota",
    "North Dakota State Bison": "North Dakota St.",
    "North Texas Mean Green": "North Texas", "Northeastern Huskies": "Northeastern",
    "Northern Illinois Huskies": "Northern Illinois",
    "Northern Iowa Panthers": "Northern Iowa",
    "Northern Kentucky Norse": "Northern Ky.", "Northwestern Wildcats": "Northwestern",
    "Notre Dame Fighting Irish": "Notre Dame", "Ohio State Buckeyes": "Ohio State",
    "Oklahoma Sooners": "Oklahoma", "Oklahoma State Cowboys": "Oklahoma St.",
    "Oklahoma State Cowgirls": "Oklahoma St.", "Ole Miss Rebels": "Ole Miss",
    "Oregon Ducks": "Oregon", "Oregon State Beavers": "Oregon St.",
    "Penn State Nittany Lions": "Penn State", "Pittsburgh Panthers": "Pittsburgh",
    "Portland State Vikings": "Portland St.", "Princeton Tigers": "Princeton",
    "Providence Friars": "Providence", "Purdue Boilermakers": "Purdue",
    "Rhode Island Rams": "Rhode Island", "Richmond Spiders": "Richmond",
    "Rutgers Scarlet Knights": "Rutgers", "Sacramento State Hornets": "Sacramento St.",
    "Saint Mary's Gaels": "Saint Mary's (CA)", "Sam Houston Bearkats": "Sam Houston",
    "Samford Bulldogs": "Samford", "San Diego State Aztecs": "San Diego St.",
    "Seton Hall Pirates": "Seton Hall", "SMU Mustangs": "SMU",
    "South Carolina Gamecocks": "South Carolina",
    "South Dakota State Jackrabbits": "South Dakota St.",
    "Southeast Missouri State Redhawks": "SE Missouri St.",
    "Southeastern Louisiana Lions": "SE Louisiana",
    "Southern Indiana Screaming Eagles": "Southern Ind.",
    "Southern Miss Golden Eagles": "Southern Miss",
    "St. John's Red Storm": "St. John's", "Stanford Cardinal": "Stanford",
    "Stony Brook Seawolves": "Stony Brook", "Syracuse Orange": "Syracuse",
    "TCU Horned Frogs": "TCU", "Temple Owls": "Temple",
    "Tennessee Lady Volunteers": "Tennessee", "Tennessee Volunteers": "Tennessee",
    "Tennessee Martin Skyhawks": "UT Martin", "Texas A&M Aggies": "Texas A&M",
    "Texas A&M Corpus Christi Islanders": "A&M-Corpus Christi",
    "Texas Longhorns": "Texas", "Texas Tech Red Raiders": "Texas Tech",
    "Texas Tech Lady Raiders": "Texas Tech", "Tulane Green Wave": "Tulane",
    "Tulsa Golden Hurricane": "Tulsa", "UCF Knights": "UCF",
    "UCLA Bruins": "UCLA", "USC Trojans": "USC",
    "USC Upstate Spartans": "USC Upstate", "UT Martin Skyhawks": "UT Martin",
    "Utah Utes": "Utah", "Utah State Aggies": "Utah St.",
    "UTSA Roadrunners": "UTSA", "UTSA Roadrunner": "UTSA",
    "Vanderbilt Commodores": "Vanderbilt", "Villanova Wildcats": "Villanova",
    "Virginia Cavaliers": "Virginia", "Virginia Tech Hokies": "Virginia Tech",
    "Wake Forest Demon Deacons": "Wake Forest", "Washington Huskies": "Washington",
    "Washington State Cougars": "Washington St.",
    "West Virginia Mountaineers": "West Virginia",
    "Wichita State Shockers": "Wichita St.", "Wisconsin Badgers": "Wisconsin",
    "Wright State Raiders": "Wright St.", "Xavier Musketeers": "Xavier",
}


def save_games_table(scoreboard_data: dict, date_str: str, conn):
    """
    Populates the games table from the scoreboard response.
    Team names are normalized so the JOIN with player_logs.team_name works.
    """
    rows = []
    for game in scoreboard_data.get('events', scoreboard_data.get('games', [])):
        game_url = game.get('game', {}).get('url', '')
        game_id = (
            game.get('id')
            or (game_url.split('/')[-1] if game_url else None)
        )
        if not game_id:
            continue

        competitions = game.get('competitions', [{}])
        competitors = competitions[0].get('competitors', []) if competitions else []

        home = next((c for c in competitors if c.get('homeAway', '').lower() == 'home'), {})
        away = next((c for c in competitors if c.get('homeAway', '').lower() == 'away'), {})

        raw_home = home.get('team', {}).get('displayName', '')
        raw_away = away.get('team', {}).get('displayName', '')

        rows.append({
            'game_id':    str(game_id),
            'game_date':  date_str,
            'home_team':  _GAMES_TEAM_CLEANER.get(raw_home, raw_home),
            'away_team':  _GAMES_TEAM_CLEANER.get(raw_away, raw_away),
            'home_score': home.get('score', None),
            'away_score': away.get('score', None),
        })

    if rows:
        try:
            pd.DataFrame(rows).to_sql('games', conn, if_exists='append', index=False)
            logging.info(f"  📋 Saved {len(rows)} game records to games table.")
        except Exception as e:
            logging.warning(f"  ⚠️  games table insert skipped (likely duplicates): {e}")


def backfill_season(start_date: str, end_date: str):
    logging.info(f"🚀 Starting Mass Ingestion from {start_date} to {end_date}")

    setup_database()
    scraper = NCAAScraper()
    existing_games = get_existing_game_ids()

    current_dt = datetime.strptime(start_date, "%Y/%m/%d")
    end_dt = datetime.strptime(end_date, "%Y/%m/%d")
    total_added = 0

    while current_dt <= end_dt:
        date_str = current_dt.strftime("%Y/%m/%d")
        logging.info(f"📅 Fetching games for {date_str}...")

        scoreboard = scraper.fetch_scoreboard(date_str)
        games = scoreboard.get('events', scoreboard.get('games', []))

        if games:
            daily_records = []
            for game in games:
                game_url = game.get('game', {}).get('url', '')
                game_id = (
                    game.get('id')
                    or (game_url.split('/')[-1] if game_url else None)
                )

                if not game_id or str(game_id) in existing_games:
                    continue

                boxscore = scraper.fetch_boxscore(game_id)
                if boxscore:
                    player_df = scraper.parse_players_from_boxscore(boxscore, game_id, date_str)
                    if not player_df.empty:
                        daily_records.append(player_df)
                        existing_games.add(str(game_id))

            if daily_records:
                daily_df = pd.concat(daily_records, ignore_index=True)
                try:
                    with sqlite3.connect(DB_NAME) as conn:
                        daily_df.to_sql('player_logs', conn, if_exists='append', index=False)
                        # FIX: also populate the games table so features.py JOIN works
                        save_games_table(scoreboard, date_str, conn)
                    games_count = len(daily_records)
                    total_added += games_count
                    logging.info(f"✅ Saved {games_count} games ({len(daily_df)} player logs) for {date_str}.")
                except Exception as e:
                    logging.error(f"❌ DB Save Failed for {date_str}: {e}")

        current_dt += timedelta(days=1)

    logging.info(f"🎉 Backfill Complete! Added {total_added} total new games to the database.")


if __name__ == "__main__":
    START = "2025/11/04"
    END = "2026/02/23"
    backfill_season(START, END)
