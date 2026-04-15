import sqlite3
import difflib
from itertools import combinations
from config import DB_NAME

def find_duplicates():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    # ==========================================
    # PHASE 1: TEAM NAME AUDIT
    # ==========================================
    print("🏟️ Scanning database for potential duplicate TEAMS...\n")
    
    # Get all unique teams
    cursor.execute("SELECT DISTINCT team_name FROM player_logs ORDER BY team_name")
    teams_raw = cursor.fetchall()
    team_names = [t[0] for t in teams_raw if t[0]] # Filter out any blank teams
    
    found_team_issues = False

    # Pairs that are genuinely different teams — suppress false positive warnings
    TEAM_WHITELIST = {
        frozenset(p) for p in [
            ("Alabama", "Alabama A&M"), ("Alabama", "Alabama St."), ("Alabama", "South Alabama"),
            ("Arizona", "Arizona St."), ("Arkansas", "Arkansas St."), ("Arkansas", "East Texas A&M"),
            ("California", "California (PA)"), ("California", "California Baptist"),
            ("California", "Southern California"), ("Charlotte", "JWU Charlotte"),
            ("Chicago St.", "Chico St."), ("Colorado", "Colorado St."),
            ("Colorado", "Northern Colorado Bears"), ("Columbia", "Columbia (MO)"),
            ("Columbia", "Columbia (SC)"), ("Columbia", "Columbia Int'l"),
            ("Columbia", "Dist. Columbia"), ("Delaware", "Delaware St."),
            ("Denver", "MSU Denver"), ("Detroit Mercy", "Mercy"),
            ("East Texas A&M", "Texas"), ("East Texas A&M", "Texas A&M"),
            ("Eastern Washington Eagles", "Washington"), ("Florida", "Florida A&M"),
            ("Florida", "Florida St."), ("Florida", "Florida Tech"), ("Florida", "North Florida"),
            ("Ga. Southern", "Ga. Southwestern"), ("George Washington", "Washington"),
            ("Georgetown", "Georgetown (KY)"), ("Georgia", "Georgia St."),
            ("Georgia", "Georgia Tech"), ("Georgia", "Georgian Court"),
            ("Georgia", "West Georgia Wolves"), ("Gwynedd Mercy", "Mercy"),
            ("Hawaii", "Hawaii Hilo"), ("Houston", "Houston Christian"),
            ("Houston", "Sam Houston"), ("Idaho", "Idaho St."),
            ("Illinois", "Illinois St."), ("Indiana", "Indiana St."),
            ("Iowa", "Iowa St."), ("Jacksonville", "Jacksonville St."),
            ("Kansas", "Kansas City"), ("Kansas", "Kansas St."),
            ("Kentucky", "Kentucky St."), ("Kentucky", "Northern Kentucky Norse"),
            ("LIFE Pacific", "Pacific"), ("Liberty", "West Liberty"),
            ("Louisiana", "Louisiana Tech"), ("Louisiana", "SE Louisiana Lady Lions"),
            ("Loyola Maryland", "Maryland"), ("Mercy", "Mercyhurst"),
            ("Michigan", "Michigan St."), ("Michigan", "Michigan State"),
            ("Missouri", "Missouri St."), ("Montana", "Montana St."),
            ("Montana", "Montana Western"), ("New Mexico", "New Mexico St."),
            ("North Carolina", "North Carolina A&T Aggies"),
            ("North Carolina", "North Carolina Central Eagles"),
            ("North Carolina", "South Carolina"), ("North Dakota", "North Dakota St."),
            ("North Dakota St.", "South Dakota St."), ("North Texas", "Texas"),
            ("Northeastern", "Northwestern"), ("Northwestern", "Northwestern St."),
            ("Notre Dame", "Notre Dame (MD)"), ("Oakland", "Oakland City"),
            ("Ohio", "Ohio St."), ("Oklahoma", "Oklahoma St."),
            ("Oregon", "Oregon St."), ("Pacific", "Seattle Pacific"),
            ("Pacific", "Warner Pacific"), ("Penn", "Penn St."),
            ("Portland", "Portland St."), ("Portland", "Portland State Vikings"),
            ("Purdue", "Purdue Fort Wayne"), ("Saint Mary's (CA)", "Saint Mary's (MN)"),
            ("San Diego", "San Diego St."), ("San Diego", "UC San Diego"),
            ("South Carolina", "South Carolina St."), ("South Dakota", "South Dakota Mines"),
            ("South Dakota", "South Dakota St."), ("St. Mary's (MD)", "St. Mary's (TX)"),
            ("St. Thomas (MN)", "St. Thomas (TX)"), ("Tennessee", "Tennessee St."),
            ("Tennessee", "Tennessee Tech"), ("Texas", "Texas A&M"),
            ("Texas", "Texas Col."), ("Texas", "Texas Southern"),
            ("Texas", "Texas St."), ("Texas", "Texas Tech"), ("Texas", "Texas-Dallas"),
            ("Utah", "Utah St."), ("Utah", "Utah Tech"), ("Utah", "Utah Valley"),
            ("Virginia", "Virginia St."), ("Virginia", "Virginia Tech"),
            ("Virginia", "Virginia-Lynchburg"), ("Virginia", "West Virginia"),
            ("Washington", "Washington Adventist"), ("Washington", "Washington St."),
            ("Westminster (MO)", "Westminster (UT)"), ("A&M-Corpus Christi", "Texas A&M-Corpus Christi Islanders"), ("Charleston Cougars", "Col. of Charleston"), ("Southern Indiana Screaming Eagles", "Southern Ind."),
            ("American", "North American"), ("California", "California Golden Bears"),
        ]
    }

    # Compare every team to every other team
    for t1, t2 in combinations(team_names, 2):
        if frozenset([t1, t2]) in TEAM_WHITELIST:
            continue
        similarity = difflib.SequenceMatcher(None, t1, t2).ratio()
        
        # Check if one name is entirely inside the other (e.g., "LSU" inside "LSU Tigers")
        subset_match = (t1 in t2) or (t2 in t1)
        
        # Flag if they are highly similar OR if it's a mascot mismatch
        if similarity > 0.85 or (subset_match and similarity > 0.50):
            print(f"⚠️ POTENTIAL DUPLICATE TEAMS:")
            print(f"   - {t1}")
            print(f"   - {t2}")
            print(f"   (Similarity Score: {similarity:.2f})\n")
            found_team_issues = True

    if not found_team_issues:
        print("✅ Team names look completely clean!\n")


    # ==========================================
    # PHASE 2: PLAYER NAME AUDIT
    # ==========================================
    print("🔍 Scanning database for potential duplicate PLAYERS...\n")
    
    # Get all unique players grouped by team
    cursor.execute("SELECT DISTINCT team_name, player_name FROM player_logs ORDER BY team_name, player_name")
    rosters = cursor.fetchall()
    conn.close()

    teams_dict = {}
    for team, player in rosters:
        if not player: continue
        if team not in teams_dict:
            teams_dict[team] = []
        teams_dict[team].append(player)

    found_player_issues = False

    # Pairs confirmed as genuinely different players — suppress false positives
    PLAYER_WHITELIST = {
        frozenset(p) for p in [
            ("Kaia Goode",          "Klarissa Goode"),
            ("Ania Martinez",       "Mia Martinez"),
            ("Andranique Stewart",  "Andrian Stewart"),
            ("Alexis Cox",          "Alivia Cox"),
            ("Tatiana Matthews",    "Taye Matthews"),
            ("Neleigh Gessert",     "Norah Gessert"),
            ("Ndate Ndiaye",        "Ndeye Astou Ndiaye"),
            ("Makayla Johnson",     "Maliyah Johnson"),
            ("Kallie Peppler",      "Kamy Peppler"),
            ("Elauni Bennett",      "Emani Bennett"),
            ("Aaliyah Hayes",       "Alexis Hayes"),
            ("Kambry Edwards",      "Karsyn Edwards"),
            ("Taylor Smith",        "Tiana Smith"),
            ("Amy Terrian",         "Anna Terrian"),
            ("Kamalani Anitielu",   "Kapiolani Anitielu"),
            ("Katelyn Simpson",     "Kelis Simpson"),
            ("Channah Gannon",      "Chloe Gannon"),
            ("Madison Keil",        "Meghan Keil"),
            ("Jamia Brown",         "Janitra Brown"),
            ("H MILLER",            "M MILLER"),
            ("Haley Hernandez",     "Hunter Hernandez"),
            ("Monica Williams",     "Mya Williams"),
        ]
    }

    for team, players in teams_dict.items():
        # Compare every player to every other player on the same team
        for p1, p2 in combinations(players, 2):
            
            similarity = difflib.SequenceMatcher(None, p1, p2).ratio()
            
            p1_parts = p1.split()
            p2_parts = p2.split()
            
            abbrev_match = False
            if len(p1_parts) >= 2 and len(p2_parts) >= 2:
                # If last names match and first initials match
                if p1_parts[-1] == p2_parts[-1] and p1_parts[0][0] == p2_parts[0][0]: 
                    abbrev_match = True

            if frozenset([p1, p2]) in PLAYER_WHITELIST:
                continue

            if similarity > 0.85 or abbrev_match:
                print(f"⚠️ POTENTIAL DUPLICATE ON {team}:")
                print(f"   - {p1}")
                print(f"   - {p2}")
                print(f"   (Similarity Score: {similarity:.2f})\n")
                found_player_issues = True

    if not found_player_issues:
        print("✅ Player names look completely clean!")

if __name__ == "__main__":
    find_duplicates()