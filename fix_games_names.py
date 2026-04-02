"""
fix_games_names.py
------------------
One-time fix: normalizes home_team / away_team in the games table to match
the clean short names already stored in player_logs.

The mismatch: scraper.py's team_cleaner runs on player_logs rows at scrape time,
but save_games_table() stores the raw ESPN displayName (e.g. "Alabama Crimson Tide")
directly into games. The is_home JOIN therefore never finds a match.

Run once, then re-run backfill_db.py to patch is_home.
"""

import sqlite3
import sys
import os

DB = sys.argv[1] if len(sys.argv) > 1 else "ncaa_wbk_props.db"

# Full combined cleaner — scraper.py + clean_db.py + all known ESPN variants
TEAM_CLEANER = {
    # ── Standard mascot-name variants ──────────────────────────────────────
    "Abilene Christian Wildcats": "Abilene Christian",
    "Air Force Falcons": "Air Force",
    "Akron Zips": "Akron",
    "Alabama A&M Bulldogs": "Alabama A&M",
    "Alabama Crimson Tide": "Alabama",
    "Alabama State Lady Hornets": "Alabama St.",
    "Alabama State Hornets": "Alabama St.",
    "Albany Great Danes": "Albany",
    "Alcorn State Braves": "Alcorn",
    "American University Eagles": "American",
    "Appalachian State Mountaineers": "App State",
    "Arizona State Sun Devils": "Arizona St.",
    "Arizona Wildcats": "Arizona",
    "Arkansas Pine Bluff Golden Lions": "Ark.-Pine Bluff",
    "Arkansas Razorbacks": "Arkansas",
    "Arkansas State Red Wolves": "Arkansas St.",
    "Army Black Knights": "Army West Point",
    "Auburn Tigers": "Auburn",
    "Austin Peay Governors": "Austin Peay",
    "Ball State Cardinals": "Ball St.",
    "Baylor Bears": "Baylor",
    "Belmont Bruins": "Belmont",
    "Bethune-Cookman Wildcats": "Bethune-Cookman",
    "Binghamton Bearcats": "Binghamton",
    "Boise State Broncos": "Boise St.",
    "Boston College Eagles": "Boston College",
    "Bowling Green Falcons": "Bowling Green",
    "Bradley Braves": "Bradley",
    "Brown Bears": "Brown",
    "Buffalo Bulls": "Buffalo",
    "Butler Bulldogs": "Butler",
    "BYU Cougars": "BYU",
    "Cal State Northridge Matadors": "CS Northridge",
    "Cal State Fullerton Titans": "CS Fullerton",
    "Cal State Bakersfield Roadrunners": "CSU Bakersfield",
    "California Golden Bears": "California",
    "Campbell Fighting Camels": "Campbell",
    "Canisius Golden Griffins": "Canisius",
    "Central Connecticut Blue Devils": "Central Conn.",
    "Charleston Cougars": "Col. of Charleston",
    "Charlotte 49ers": "Charlotte",
    "Chattanooga Mocs": "Chattanooga",
    "Cincinnati Bearcats": "Cincinnati",
    "Clemson Tigers": "Clemson",
    "Cleveland State Vikings": "Cleveland St.",
    "Coastal Carolina Chanticleers": "Coastal Carolina",
    "Colorado Buffaloes": "Colorado",
    "Colorado State Rams": "Colorado St.",
    "Columbia Lions": "Columbia",
    "Connecticut Huskies": "UConn",
    "UConn Huskies": "UConn",
    "Coppin State Eagles": "Coppin State",
    "Cornell Big Red": "Cornell",
    "Creighton Bluejays": "Creighton",
    "Dartmouth Big Green": "Dartmouth",
    "Davidson Wildcats": "Davidson",
    "Dayton Flyers": "Dayton",
    "Delaware Fightin Blue Hens": "Delaware",
    "DePaul Blue Demons": "DePaul",
    "Detroit Mercy Titans": "Detroit Mercy",
    "Drake Bulldogs": "Drake",
    "Drexel Dragons": "Drexel",
    "Duke Blue Devils": "Duke",
    "Duquesne Dukes": "Duquesne",
    "East Tennessee State Buccaneers": "ETSU",
    "Eastern Illinois Panthers": "Eastern Illinois",
    "Eastern Kentucky Colonels": "Eastern Kentucky",
    "Eastern Michigan Eagles": "Eastern Michigan",
    "Eastern Washington Eagles": "Eastern Washington",
    "Elon Phoenix": "Elon",
    "Fairfield Stags": "Fairfield",
    "Fairleigh Dickinson Knights": "FDU",
    "Florida A&M Rattlers": "Florida A&M",
    "Florida Atlantic Owls": "Florida Atlantic",
    "Florida Gators": "Florida",
    "Florida Gulf Coast Eagles": "FGCU",
    "Florida International Panthers": "FIU",
    "Florida State Seminoles": "Florida State",
    "Fordham Rams": "Fordham",
    "Fresno State Bulldogs": "Fresno St.",
    "Furman Paladins": "Furman",
    "Gardner-Webb Runnin' Bulldogs": "Gardner-Webb",
    "George Mason Patriots": "George Mason",
    "George Washington Colonials": "GW",
    "Georgetown Hoyas": "Georgetown",
    "Georgia Bulldogs": "Georgia",
    "Georgia Lady Bulldogs": "Georgia",
    "Georgia Southern Eagles": "Georgia Southern",
    "Georgia State Panthers": "Georgia State",
    "Georgia Tech Yellow Jackets": "Georgia Tech",
    "Gonzaga Bulldogs": "Gonzaga",
    "Grambling Tigers": "Grambling",
    "Grand Canyon Antelopes": "Grand Canyon",
    "Hampton Pirates": "Hampton",
    "Hampton Lady Pirates": "Hampton",
    "Harvard Crimson": "Harvard",
    "Hawaii Rainbow Warriors": "Hawaii",
    "Hawaii Rainbow Wahine": "Hawaii",
    "High Point Panthers": "High Point",
    "Hofstra Pride": "Hofstra",
    "Holy Cross Crusaders": "Holy Cross",
    "Houston Baptist Huskies": "Houston Christian",
    "Houston Christian Huskies": "Houston Christian",
    "Houston Cougars": "Houston",
    "Howard Bison": "Howard",
    "Idaho Vandals": "Idaho",
    "Illinois Fighting Illini": "Illinois",
    "Illinois State Redbirds": "Illinois St.",
    "Incarnate Word Cardinals": "Incarnate Word",
    "Indiana Hoosiers": "Indiana",
    "Indiana State Sycamores": "Indiana St.",
    "Iona Gaels": "Iona",
    "Iowa Hawkeyes": "Iowa",
    "Iowa State Cyclones": "Iowa State",
    "Jackson State Tigers": "Jackson St.",
    "Jacksonville Dolphins": "Jacksonville",
    "Jacksonville State Gamecocks": "Jacksonville St.",
    "James Madison Dukes": "James Madison",
    "Kansas City Roos": "UMKC",
    "Kansas Jayhawks": "Kansas",
    "Kansas State Wildcats": "Kansas State",
    "Kennesaw State Owls": "Kennesaw St.",
    "Kent State Golden Flashes": "Kent St.",
    "Kentucky Wildcats": "Kentucky",
    "La Salle Explorers": "La Salle",
    "Lafayette Leopards": "Lafayette",
    "Lamar Cardinals": "Lamar",
    "Lehigh Mountain Hawks": "Lehigh",
    "Le Moyne Dolphins": "Le Moyne",
    "Liberty Flames": "Liberty",
    "Lindenwood Lions": "Lindenwood",
    "Little Rock Trojans": "Little Rock",
    "Long Beach State Beach": "Long Beach St.",
    "Long Island University Sharks": "LIU",
    "Longwood Lancers": "Longwood",
    "Louisiana Ragin' Cajuns": "Louisiana",
    "Louisiana Monroe Warhawks": "ULM",
    "Louisiana Tech Bulldogs": "Louisiana Tech",
    "Louisville Cardinals": "Louisville",
    "Loyola Chicago Ramblers": "Loyola Chicago",
    "Loyola Maryland Greyhounds": "Loyola Maryland",
    "LSU Tigers": "LSU",
    "Manhattan Jaspers": "Manhattan",
    "Marist Red Foxes": "Marist",
    "Marquette Golden Eagles": "Marquette",
    "Marshall Thundering Herd": "Marshall",
    "Maryland Terrapins": "Maryland",
    "Massachusetts Minutemen": "UMass",
    "Massachusetts Minutewomen": "UMass",
    "McNeese Cowboys": "McNeese",
    "McNeese Cowgirls": "McNeese",
    "Memphis Tigers": "Memphis",
    "Miami Hurricanes": "Miami",
    "Miami (OH) Redhawks": "Miami (OH)",
    "Michigan Wolverines": "Michigan",
    "Michigan State Spartans": "Michigan St.",
    "Middle Tennessee Blue Raiders": "Middle Tennessee",
    "Milwaukee Panthers": "Milwaukee",
    "Minnesota Golden Gophers": "Minnesota",
    "Mississippi State Bulldogs": "Mississippi St.",
    "Mississippi Valley State Delta Devilettes": "MVSU",
    "Missouri State Bears": "Missouri St.",
    "Missouri Tigers": "Missouri",
    "Monmouth Hawks": "Monmouth",
    "Montana Grizzlies": "Montana",
    "Montana Lady Griz": "Montana",
    "Montana State Bobcats": "Montana St.",
    "Morehead State Eagles": "Morehead St.",
    "Morgan State Bears": "Morgan St.",
    "Mount St. Mary's Mountaineers": "Mount St. Mary's",
    "Murray State Racers": "Murray St.",
    "Navy Midshipmen": "Navy",
    "NC State Wolfpack": "NC State",
    "Nebraska Cornhuskers": "Nebraska",
    "Nevada Wolf Pack": "Nevada",
    "Nevada Las Vegas Rebels": "UNLV",
    "New Hampshire Wildcats": "New Hampshire",
    "New Mexico Lobos": "New Mexico",
    "New Mexico State Aggies": "New Mexico St.",
    "New Orleans Privateers": "New Orleans",
    "Niagara Purple Eagles": "Niagara",
    "Nicholls Colonels": "Nicholls",
    "Norfolk State Spartans": "Norfolk St.",
    "North Carolina A&T Aggies": "North Carolina A&T",
    "North Carolina Central Eagles": "North Carolina Central",
    "North Carolina Tar Heels": "North Carolina",
    "North Dakota Fighting Hawks": "North Dakota",
    "North Dakota State Bison": "North Dakota St.",
    "North Florida Ospreys": "North Florida",
    "North Texas Mean Green": "North Texas",
    "Northeastern Huskies": "Northeastern",
    "Northern Arizona Lumberjacks": "Northern Arizona",
    "Northern Illinois Huskies": "Northern Illinois",
    "Northern Iowa Panthers": "Northern Iowa",
    "Northern Kentucky Norse": "Northern Ky.",
    "Northwestern Wildcats": "Northwestern",
    "Northwestern State Demons": "Northwestern St.",
    "Notre Dame Fighting Irish": "Notre Dame",
    "Oakland Golden Grizzlies": "Oakland",
    "Ohio Bobcats": "Ohio",
    "Ohio State Buckeyes": "Ohio State",
    "Oklahoma Sooners": "Oklahoma",
    "Oklahoma State Cowboys": "Oklahoma St.",
    "Oklahoma State Cowgirls": "Oklahoma St.",
    "Ole Miss Rebels": "Ole Miss",
    "Oral Roberts Golden Eagles": "Oral Roberts",
    "Oregon Ducks": "Oregon",
    "Oregon State Beavers": "Oregon St.",
    "Pacific Tigers": "Pacific",
    "Penn State Nittany Lions": "Penn State",
    "Pepperdine Waves": "Pepperdine",
    "Pittsburgh Panthers": "Pittsburgh",
    "Portland Pilots": "Portland",
    "Portland State Vikings": "Portland St.",
    "Prairie View A&M Panthers": "Prairie View",
    "Presbyterian Blue Hose": "Presbyterian",
    "Princeton Tigers": "Princeton",
    "Providence Friars": "Providence",
    "Purdue Boilermakers": "Purdue",
    "Purdue Fort Wayne Mastodons": "Purdue Fort Wayne",
    "Queens University Royals": "Queens University",
    "Quinnipiac Bobcats": "Quinnipiac",
    "Radford Highlanders": "Radford",
    "Rhode Island Rams": "Rhode Island",
    "Rice Owls": "Rice",
    "Richmond Spiders": "Richmond",
    "Rider Broncs": "Rider",
    "Robert Morris Colonials": "Robert Morris",
    "Rutgers Scarlet Knights": "Rutgers",
    "Sacramento State Hornets": "Sacramento St.",
    "Saint Joseph's Hawks": "Saint Joseph's",
    "Saint Louis Billikens": "Saint Louis",
    "Saint Mary's Gaels": "Saint Mary's (CA)",
    "Sam Houston Bearkats": "Sam Houston",
    "Samford Bulldogs": "Samford",
    "San Diego State Aztecs": "San Diego St.",
    "San Diego Toreros": "San Diego",
    "San Francisco Dons": "San Francisco",
    "San Jose State Spartans": "San Jose St.",
    "Seattle University Redhawks": "Seattle",
    "Seton Hall Pirates": "Seton Hall",
    "Siena Saints": "Siena",
    "SMU Mustangs": "SMU",
    "South Alabama Jaguars": "South Alabama",
    "South Carolina Gamecocks": "South Carolina",
    "South Carolina State Bulldogs": "South Carolina St.",
    "South Dakota Coyotes": "South Dakota",
    "South Dakota State Jackrabbits": "South Dakota St.",
    "South Florida Bulls": "South Florida",
    "Southeast Missouri State Redhawks": "SE Missouri St.",
    "Southeastern Louisiana Lions": "SE Louisiana",
    "Southern Illinois Salukis": "Southern Illinois",
    "Southern Illinois Edwardsville Cougars": "SIU Edwardsville",
    "Southern Indiana Screaming Eagles": "Southern Ind.",
    "Southern Miss Golden Eagles": "Southern Miss",
    "Southern University Jaguars": "Southern",
    "St. Bonaventure Bonnies": "St. Bonaventure",
    "St. Francis Brooklyn Terriers": "St. Francis (BKN)",
    "St. John's Red Storm": "St. John's",
    "St. Peter's Peacocks": "St. Peter's",
    "Stanford Cardinal": "Stanford",
    "Stephen F. Austin Lumberjacks": "SFA",
    "Stetson Hatters": "Stetson",
    "Stony Brook Seawolves": "Stony Brook",
    "Syracuse Orange": "Syracuse",
    "TCU Horned Frogs": "TCU",
    "Temple Owls": "Temple",
    "Tennessee Lady Volunteers": "Tennessee",
    "Tennessee Volunteers": "Tennessee",
    "Tennessee Martin Skyhawks": "UT Martin",
    "Tennessee State Tigers": "Tennessee St.",
    "Tennessee Tech Golden Eagles": "Tennessee Tech",
    "Texas A&M Aggies": "Texas A&M",
    "Texas A&M Corpus Christi Islanders": "A&M-Corpus Christi",
    "Texas Longhorns": "Texas",
    "Texas Southern Tigers": "Texas Southern",
    "Texas State Bobcats": "Texas State",
    "Texas Tech Red Raiders": "Texas Tech",
    "Texas Tech Lady Raiders": "Texas Tech",
    "Toledo Rockets": "Toledo",
    "Towson Tigers": "Towson",
    "Troy Trojans": "Troy",
    "Tulane Green Wave": "Tulane",
    "Tulsa Golden Hurricane": "Tulsa",
    "UAB Blazers": "UAB",
    "UC Davis Aggies": "UC Davis",
    "UC Irvine Anteaters": "UC Irvine",
    "UC Riverside Highlanders": "UC Riverside",
    "UC San Diego Tritons": "UC San Diego",
    "UC Santa Barbara Gauchos": "UCSB",
    "UCF Knights": "UCF",
    "UCLA Bruins": "UCLA",
    "UMass Lowell River Hawks": "UMass Lowell",
    "UNC Asheville Bulldogs": "UNC Asheville",
    "UNC Greensboro Spartans": "UNC Greensboro",
    "UNC Wilmington Seahawks": "UNCW",
    "UNLV Lady Rebels": "UNLV",
    "USC Trojans": "USC",
    "USC Upstate Spartans": "USC Upstate",
    "UT Arlington Mavericks": "UT Arlington",
    "UT Martin Skyhawks": "UT Martin",
    "Utah Utes": "Utah",
    "Utah State Aggies": "Utah St.",
    "Utah Valley Wolverines": "Utah Valley",
    "UTEP Miners": "UTEP",
    "UTSA Roadrunners": "UTSA",
    "UTSA Roadrunner": "UTSA",
    "Valparaiso Beacons": "Valparaiso",
    "Vanderbilt Commodores": "Vanderbilt",
    "Vermont Catamounts": "Vermont",
    "Villanova Wildcats": "Villanova",
    "Virginia Cavaliers": "Virginia",
    "Virginia Military Institute Keydets": "VMI",
    "Virginia Tech Hokies": "Virginia Tech",
    "Wagner Seahawks": "Wagner",
    "Wake Forest Demon Deacons": "Wake Forest",
    "Washington Huskies": "Washington",
    "Washington State Cougars": "Washington St.",
    "Weber State Wildcats": "Weber St.",
    "West Virginia Mountaineers": "West Virginia",
    "Western Illinois Leathernecks": "Western Illinois",
    "Western Kentucky Hilltoppers": "Western Kentucky",
    "Western Michigan Broncos": "Western Michigan",
    "Wichita State Shockers": "Wichita St.",
    "William & Mary Tribe": "William & Mary",
    "Winthrop Eagles": "Winthrop",
    "Wisconsin Badgers": "Wisconsin",
    "Wofford Terriers": "Wofford",
    "Wright State Raiders": "Wright St.",
    "Wyoming Cowboys": "Wyoming",
    "Xavier Musketeers": "Xavier",
    "Yale Bulldogs": "Yale",
    "Youngstown State Penguins": "Youngstown St.",
}


def fix_games_table(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM games")
    total_games = cursor.fetchone()[0]
    print(f"Games table has {total_games:,} rows")

    home_updated = 0
    away_updated = 0
    for raw, clean in TEAM_CLEANER.items():
        cursor.execute(
            "UPDATE games SET home_team = ? WHERE home_team = ?", (clean, raw)
        )
        home_updated += cursor.rowcount
        cursor.execute(
            "UPDATE games SET away_team = ? WHERE away_team = ?", (clean, raw)
        )
        away_updated += cursor.rowcount

    conn.commit()
    print(f"✅ Updated {home_updated:,} home_team + {away_updated:,} away_team values")

    # Now re-run is_home backfill
    print("\n🏠 Re-running is_home backfill...")
    cursor.execute("""
        UPDATE player_logs
        SET is_home = (
            SELECT CASE WHEN player_logs.team_name = g.home_team THEN 1 ELSE 0 END
            FROM games g
            WHERE g.game_id = player_logs.game_id
            LIMIT 1
        )
        WHERE is_home IS NULL
          AND EXISTS (
              SELECT 1 FROM games g WHERE g.game_id = player_logs.game_id
          )
    """)
    patched = cursor.rowcount
    conn.commit()

    still_null = conn.execute(
        "SELECT COUNT(*) FROM player_logs WHERE is_home IS NULL"
    ).fetchone()[0]
    total = conn.execute("SELECT COUNT(*) FROM player_logs").fetchone()[0]

    conn.close()
    print(f"✅ is_home patched: {patched:,} rows")
    print(f"{'✅' if still_null == 0 else '⚠️ '} Still null: {still_null:,} / {total:,}")
    if still_null > 0:
        print("   Remaining nulls = games with no matching game_id in games table")
        print("   (exhibitions, DII games, or games before your seed start date)")


if __name__ == "__main__":
    if not os.path.exists(DB):
        print(f"❌ Database not found: {DB}")
        sys.exit(1)
    fix_games_table(DB)
