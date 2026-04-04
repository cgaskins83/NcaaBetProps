# scraper.py
import requests
import pandas as pd
import hashlib
import logging


class NCAAScraper:
    # sport_path options:
    #   'womens-college-basketball' (default, NCAAW)
    #   'mens-college-basketball'   (NCAAM)
    def __init__(self, sport_path: str = 'womens-college-basketball', gender: str = 'W'):
        self.sport_path = sport_path
        self.gender     = gender.upper()  # 'W' or 'M' — stamped on every row
        self.base_url   = (
            f"https://site.api.espn.com/apis/site/v2/sports/basketball"
            f"/{sport_path}/scoreboard"
        )
        self._summary_base = (
            f"https://site.api.espn.com/apis/site/v2/sports/basketball"
            f"/{sport_path}/summary"
        )

    def _get_with_retry(self, url, retries=3, backoff=2.0):
        """GET with exponential back-off; handles rate-limits (429) and transient errors."""
        import time
        for attempt in range(retries):
            try:
                r = requests.get(url, timeout=10)
                if r.status_code == 429:
                    wait = backoff * (2 ** attempt)
                    logging.warning(f"Rate-limited (429). Waiting {wait:.0f}s before retry {attempt+1}/{retries}")
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                return r.json()
            except Exception as e:
                if attempt == retries - 1:
                    logging.error(f"Request failed after {retries} attempts: {url} -> {e}")
                    return {}
                wait = backoff * (2 ** attempt)
                logging.warning(f"Request error (attempt {attempt+1}/{retries}): {e}. Retrying in {wait:.0f}s")
                time.sleep(wait)
        return {}

    def fetch_scoreboard(self, date_str):
        clean_date = date_str.replace("/", "")
        url = f"{self.base_url}?dates={clean_date}"
        return self._get_with_retry(url)

    def fetch_boxscore(self, game_id):
        url = f"{self._summary_base}?event={game_id}"
        return self._get_with_retry(url)

    def safe_int(self, val):
        """
        Parses ESPN stat values.
        ESPN returns made-attempt pairs like '7-15' for FG and FT fields.
        For those, index [1] = ATTEMPTS. For plain ints (PTS, REB etc.) casts normally.
        """
        if not val or val == "--": return 0
        if "-" in str(val):
            try: return int(str(val).split("-")[1])   # returns ATTEMPTS
            except: return 0
        try: return int(float(val))
        except: return 0

    def safe_int_made(self, val):
        """
        Returns the MAKES portion of ESPN's 'made-attempt' string like '7-15'.
        Index [0] = makes.  Use for fgm / ftm columns.
        """
        if not val or val == "--": return 0
        if "-" in str(val):
            try: return int(str(val).split("-")[0])   # returns MAKES
            except: return 0
        try: return int(float(val))
        except: return 0

    def get_stat(self, stats_list, idx_map, label):
        """Safety net: checks label exists AND list is long enough. Returns ATTEMPTS for pair fields."""
        if label not in idx_map:
            return 0
        index = idx_map[label]
        if index >= len(stats_list):
            return 0
        return self.safe_int(stats_list[index])

    def get_stat_made(self, stats_list, idx_map, label):
        """Same safety net as get_stat but returns the MAKES value for pair fields."""
        if label not in idx_map:
            return 0
        index = idx_map[label]
        if index >= len(stats_list):
            return 0
        return self.safe_int_made(stats_list[index])

    def parse_players_from_boxscore(self, data, game_id, date_str):
        all_players = []
        boxscore = data.get('boxscore', {})
        players_data = boxscore.get('players', [])

        competitors = data.get('header', {}).get('competitions', [{}])[0].get('competitors', [])
        team_map = {str(c.get('id')): c.get('team', {}).get('displayName') for c in competitors}

        # FIX: Derive is_home from ESPN's homeAway field — reliable source of truth.
        # Original code parsed '@' from opponent strings which scraper's team_cleaner strips out,
        # causing is_home to always be 1.
        home_team_id = None
        for c in competitors:
            if c.get('homeAway', '').lower() == 'home':
                home_team_id = str(c.get('id'))
                break

        # ==========================================
        # 1. THE TEAM MAPPING DICTIONARY (original, preserved exactly)
        # ==========================================
        team_cleaner = {
            "Charlotte 49ers": "Charlotte",
            "Cincinnati Bearcats": "Cincinnati",
            "Clemson Tigers": "Clemson",
            "Coastal Carolina Chanticleers": "Coastal Carolina",
            "Colorado Buffaloes": "Colorado",
            "Columbia Lions": "Columbia",
            "Cornell Big Red": "Cornell",
            "Creighton Bluejays": "Creighton",
            "Drexel Dragons": "Drexel",
            "Florida Gators": "Florida",
            "Hampton Lady Pirates": "Hampton",
            "Houston Cougars": "Houston",
            "Sam Houston Bearkats": "Sam Houston",
            "Illinois State Redbirds": "Illinois St.",
            "Indiana Hoosiers": "Indiana",
            "Kansas Jayhawks": "Kansas",
            "Kentucky Wildcats": "Kentucky",
            "Lindenwood Lions": "Lindenwood",
            "Little Rock Trojans": "Little Rock",
            "Louisville Cardinals": "Louisville",
            "Marquette Golden Eagles": "Marquette",
            "Maryland Terrapins": "Maryland",
            "Michigan State Spartans": "Michigan State",
            "Michigan Wolverines": "Michigan",
            "Minnesota Golden Gophers": "Minnesota",
            "Missouri State Bears": "Missouri St.",
            "Missouri Tigers": "Missouri",
            "Monmouth Hawks": "Monmouth",
            "NC State Wolfpack": "NC State",
            "Nebraska Cornhuskers": "Nebraska",
            "North Carolina Tar Heels": "North Carolina",
            "North Texas Mean Green": "North Texas",
            "Northeastern Huskies": "Northeastern",
            "Northwestern Wildcats": "Northwestern",
            "Oklahoma Sooners": "Oklahoma",
            "Oklahoma State Cowgirls": "Oklahoma St.",
            "Ole Miss Rebels": "Ole Miss",
            "Oregon Ducks": "Oregon",
            "Pittsburgh Panthers": "Pittsburgh",
            "Princeton Tigers": "Princeton",
            "Providence Friars": "Providence",
            "Stony Brook Seawolves": "Stony Brook",
            "Syracuse Orange": "Syracuse",
            "Tennessee Lady Volunteers": "Tennessee",
            "Texas A&M Aggies": "Texas A&M",
            "Texas Tech Lady Raiders": "Texas Tech",
            "Towson Tigers": "Towson",
            "Tulane Green Wave": "Tulane",
            "UT Martin Skyhawks": "UT Martin",
            "Utah Utes": "Utah",
            "Vanderbilt Commodores": "Vanderbilt",
            "Villanova Wildcats": "Villanova",
            "Virginia Cavaliers": "Virginia",
            "Virginia Tech Hokies": "Virginia Tech",
            "Wake Forest Demon Deacons": "Wake Forest",
            "Washington Huskies": "Washington",
            "Washington Adventist Shock": "Washington Adventist",
            "West Virginia Mountaineers": "West Virginia",
            "William & Mary Tribe": "William & Mary",
            "William Peace Pacers": "William Peace",
            "Wisconsin Badgers": "Wisconsin",
            "Xavier Musketeers": "Xavier",
            "LSU Tigers": "LSU",
            "USC Trojans": "USC",
            "UConn Huskies": "UConn",
            "South Carolina Gamecocks": "South Carolina",
            "Penn State Nittany Lions": "Penn State",
            "Texas Longhorns": "Texas",
            "Stanford Cardinal": "Stanford",
            "UCLA Bruins": "UCLA",
            "Notre Dame Fighting Irish": "Notre Dame",
            "Coppin State Eagles": "Coppin State",
            "coppin state": "Coppin State",
            # Teams in clean_db.py that were missing here — kept in sync
            "Alabama Crimson Tide": "Alabama",
            "Baylor Bears": "Baylor",
            "Duke Blue Devils": "Duke",
            "Georgia Bulldogs": "Georgia",
            "Mississippi State Bulldogs": "Mississippi St",
            "SMU Mustangs": "SMU",
            "TCU Horned Frogs": "TCU",
            "UTSA Roadrunner": "UTSA",
            # ---- NCAAM mascot name variants (ESPN inconsistency) ----
            "Duke Blue Devils": "Duke",
            "Kansas Jayhawks": "Kansas",
            "Kentucky Wildcats": "Kentucky",
            "Auburn Tigers": "Auburn",
            "Tennessee Volunteers": "Tennessee",
            "Houston Cougars": "Houston",
            "Iowa State Cyclones": "Iowa State",
            "Florida Gators": "Florida",
            "Texas Tech Red Raiders": "Texas Tech",
            "Marquette Golden Eagles": "Marquette",
            "St. John's Red Storm": "St. John's",
            "Michigan State Spartans": "Michigan St.",
            "Purdue Boilermakers": "Purdue",
            "Gonzaga Bulldogs": "Gonzaga",
            "BYU Cougars": "BYU",
            "Cincinnati Bearcats": "Cincinnati",
            "Creighton Bluejays": "Creighton",
            "Illinois Fighting Illini": "Illinois",
            "Mississippi State Bulldogs": "Mississippi St.",
            "Wisconsin Badgers": "Wisconsin",
            "Arizona Wildcats": "Arizona",
            "Colorado State Rams": "Colorado St.",
            "New Mexico Lobos": "New Mexico",
            "Arkansas Razorbacks": "Arkansas",
            "Missouri Tigers": "Missouri",
            "Vanderbilt Commodores": "Vanderbilt",
            "West Virginia Mountaineers": "West Virginia",
            "Oklahoma Sooners": "Oklahoma",
            "TCU Horned Frogs": "TCU",
            "Utah Utes": "Utah",
            "Oregon Ducks": "Oregon",
            "Indiana Hoosiers": "Indiana",
            "Ohio State Buckeyes": "Ohio State",
            "Penn State Nittany Lions": "Penn State",
            "Nebraska Cornhuskers": "Nebraska",
            "Minnesota Golden Gophers": "Minnesota",
            "Northwestern Wildcats": "Northwestern",
            "Rutgers Scarlet Knights": "Rutgers",
            "Maryland Terrapins": "Maryland",
            "Iowa Hawkeyes": "Iowa",
            "Michigan Wolverines": "Michigan",
            "Xavier Musketeers": "Xavier",
            "Butler Bulldogs": "Butler",
            "Providence Friars": "Providence",
            "Seton Hall Pirates": "Seton Hall",
            "DePaul Blue Demons": "DePaul",
            "Georgetown Hoyas": "Georgetown",
            "Villanova Wildcats": "Villanova",
            "Wichita State Shockers": "Wichita St.",
            "Memphis Tigers": "Memphis",
            "Temple Owls": "Temple",
            "SMU Mustangs": "SMU",
            "UCF Knights": "UCF",
            "Tulane Green Wave": "Tulane",
            "North Carolina Tar Heels": "North Carolina",
            "NC State Wolfpack": "NC State",
            "Wake Forest Demon Deacons": "Wake Forest",
            "Pittsburgh Panthers": "Pittsburgh",
            "Virginia Cavaliers": "Virginia",
            "Virginia Tech Hokies": "Virginia Tech",
            "Syracuse Orange": "Syracuse",
            "Notre Dame Fighting Irish": "Notre Dame",
            "Boston College Eagles": "Boston College",
            "Miami Hurricanes": "Miami",
            "Clemson Tigers": "Clemson",
            "Georgia Tech Yellow Jackets": "Georgia Tech",
            "Florida State Seminoles": "Florida State",
            "Louisville Cardinals": "Louisville",
            "Stanford Cardinal": "Stanford",
            "California Golden Bears": "California",
            "USC Trojans": "USC",
            "UCLA Bruins": "UCLA",
            "Washington Huskies": "Washington",
            "Oregon State Beavers": "Oregon State",
            "Arizona State Sun Devils": "Arizona State",
            "Colorado Buffaloes": "Colorado",
            "Utah Utes": "Utah",
        }

        # ==========================================
        # 2. THE PLAYER MAPPING DICTIONARY (original, preserved exactly)
        # ==========================================
        player_cleaner = {
            "Nakia Cheathman": "Nakia Cheatham",
            "Mariona Cos Morales": "Mariona Cos-Morales",
            "Ciera Pearson": "Cierra Pearson",
            "Aver Rogers": "Avery Rogers",
            "Debora Dos Santos": "Debora Reis Dos Santos",
            "Phoenix Stotjin": "Phoenix Stotijn",
            "Flau'Jae Johnson": "Flau'jae Johnson",
            "Jovana Nikolic": "Jovana Nikolić",
            "Meja JÃ€gerskog": "Meja Jägerskog",
            "Lemyiah Harris": "Iemyiah Harris",
            "Ja-Siiyah Holmes": "Ja'Siiyah Holmes",
            "JÃºlia Puente-Valverde": "Júlia Puente-Valverde",
            "Angela Dugalic": "Angela Dugalić",
            "Blanca Quinonez": "Blanca Quiñonez",
            "Jordan Grenn-Wallace": "Jordan Green-Wallace",
            "J. Watkins": "JuJu Watkins",
            "F. Johnson": "Flau'jae Johnson",
            "A. Morrow": "Aneesah Morrow",
            "H. Hidalgo": "Hannah Hidalgo",
            "P. Bueckers": "Paige Bueckers"
        }

        for team_box in players_data:
            team_id = str(team_box.get('team', {}).get('id'))
            raw_team_name = team_box.get('team', {}).get('displayName', 'Unknown Team')
            raw_opp_name = next((v for k, v in team_map.items() if k != team_id), "Unknown Opponent")

            team_name = team_cleaner.get(raw_team_name, raw_team_name).strip()
            opp_name = team_cleaner.get(raw_opp_name, raw_opp_name).strip()

            # FIX: use ESPN's homeAway field, not string parsing on opponent name
            is_home = 1 if team_id == home_team_id else 0

            for stat_group in team_box.get('statistics', []):
                labels = stat_group.get('labels', [])
                if not labels: continue

                idx = {label: i for i, label in enumerate(labels)}

                for outer_athlete in stat_group.get('athletes', []):
                    if outer_athlete.get('didNotPlay'): continue

                    stats = outer_athlete.get('stats', [])
                    if not stats: continue

                    inner_athlete = outer_athlete.get('athlete', {})
                    raw_player_name = inner_athlete.get('displayName', 'Unknown Player').strip()
                    clean_player_name = player_cleaner.get(raw_player_name, raw_player_name)
                    player_position = inner_athlete.get('position', {}).get('abbreviation', None)

                    # FIX: generate a stable log_id so the DB primary key is always populated.
                    # Hash of game_id + player_name is deterministic — same game never double-inserts.
                    log_id = hashlib.md5(
                        f"{game_id}_{clean_player_name}".encode()
                    ).hexdigest()

                    all_players.append({
                        'log_id':      log_id,             # FIX: was missing → caused PK violations
                        'game_id':     str(game_id),
                        'gender':      self.gender,        # 'W' or 'M' — set by NCAAScraper(gender=)
                        'game_date':   date_str,
                        'player_name': clean_player_name,
                        'position':    player_position,    # already scraped — now explicit
                        'team_name':   team_name,
                        'opponent':    opp_name,
                        'is_home':     is_home,            # FIX: from ESPN field, not string parsing
                        'points':      self.get_stat(stats, idx, 'PTS'),
                        'rebounds':    self.get_stat(stats, idx, 'REB'),
                        'assists':     self.get_stat(stats, idx, 'AST'),
                        'minutes':     self.get_stat(stats, idx, 'MIN'),
                        # fga / fta = ATTEMPTS  (safe_int takes index [1] of "made-attempt" pair)
                        'fga':         self.get_stat(stats, idx, 'FG'),
                        'fta':         self.get_stat(stats, idx, 'FT'),
                        # fgm / ftm = MAKES  (safe_int_made takes index [0])
                        'fgm':         self.get_stat_made(stats, idx, 'FG'),
                        'ftm':         self.get_stat_made(stats, idx, 'FT'),
                        'tov':         self.get_stat(stats, idx, 'TO'),
                        'orb':         self.get_stat(stats, idx, 'OREB'),
                        'steals':      self.get_stat(stats, idx, 'STL'),
                        'blocks':      self.get_stat(stats, idx, 'BLK'),
                        # ESPN returns 3PT as "made-attempt" pair e.g. "3-7"
                        'threepm':     self.get_stat_made(stats, idx, '3PT'),
                        'threepa':     self.get_stat(stats, idx, '3PT'),
                    })

        return pd.DataFrame(all_players)
