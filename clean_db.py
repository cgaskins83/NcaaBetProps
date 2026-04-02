import sqlite3
import os

def clean_historical_data():
    print("🧹 Firing up the FMR PLYR Data Janitor...")
    
    # Ensures it always finds the database in the root folder
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    DB_NAME = os.path.join(CURRENT_DIR, "ncaa_wbk_props.db")

    # ==========================================
    # 1. THE TEAM MAPPING DICTIONARY
    # ==========================================
    team_cleaner = {
        "Alabama Crimson Tide": "Alabama",
        "Charlotte 49ers": "Charlotte",
        "Cincinnati Bearcats": "Cincinnati",
        "Clemson Tigers": "Clemson",
        "Coastal Carolina Chanticleers": "Coastal Carolina",
        "Colorado Buffaloes": "Colorado",
        "Columbia Lions": "Columbia",
        "Cornell Big Red": "Cornell",
        "Creighton Bluejays": "Creighton",
        "Drexel Dragons": "Drexel",
        "Duke Blue Devils": "Duke",
        "Florida Gators": "Florida",
        "Georgia Bulldogs": "Georgia",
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
        "LSU Tigers": "LSU",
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
        "Notre Dame Fighting Irish": "Notre Dame",
        "Oklahoma Sooners": "Oklahoma",
        "Oklahoma State Cowgirls": "Oklahoma St.",
        "Ole Miss Rebels": "Ole Miss",
        "Oregon Ducks": "Oregon",
        "Penn State Nittany Lions": "Penn State",
        "Pittsburgh Panthers": "Pittsburgh",
        "Princeton Tigers": "Princeton",
        "Providence Friars": "Providence",
        "South Carolina Gamecocks": "South Carolina",
        "Stanford Cardinal": "Stanford",
        "Stony Brook Seawolves": "Stony Brook",
        "Syracuse Orange": "Syracuse",
        "Tennessee Lady Volunteers": "Tennessee",
        "Texas A&M Aggies": "Texas A&M",
        "Texas Longhorns": "Texas",
        "Texas Tech Lady Raiders": "Texas Tech",
        "Towson Tigers": "Towson",
        "Tulane Green Wave": "Tulane",
        "UCLA Bruins": "UCLA",
        "UConn Huskies": "UConn",
        "USC Trojans": "USC",
        "UT Martin Skyhawks": "UT Martin",
        "Utah Utes": "Utah",
        "Vanderbilt Commodores": "Vanderbilt",
        "Villanova Wildcats": "Villanova",
        "Virginia Cavaliers": "Virginia",
        "Virginia Tech Hokies": "Virginia Tech",
        "Wake Forest Demon Deacons": "Wake Forest",
        "Washington Adventist Shock": "Washington Adventist",
        "Washington Huskies": "Washington",
        "West Virginia Mountaineers": "West Virginia",
        "William & Mary Tribe": "William & Mary",
        "William Peace Pacers": "William Peace",
        "Wisconsin Badgers": "Wisconsin",
        "Xavier Musketeers": "Xavier",
        "Coppin State Eagles": "Coppin State",
        "coppin state": "Coppin State",
        "Baylor Bears": "Baylor",
        "UTSA Roadrunner": "UTSA",
        "TCU Horned Frogs": "TCU", 
        "Mississippi State Bulldogs": "Mississippi St",
        "SMU Mustangs": "SMU",
        # ESPN full-name variants — same team, different display strings
        "Abilene Christian Wildcats": "Abilene Christian",
        "Arizona Wildcats":            "Arizona",
        "Arkansas Razorbacks":         "Arkansas",
        "Auburn Tigers":               "Auburn",
        "Belmont Bruins":              "Belmont",
        "Bradley Braves":              "Bradley",
        "Butler Bulldogs":             "Butler",
        "California Golden Bears":     "California",
        "Dartmouth Big Green":         "Dartmouth",
        "Detroit Mercy Titans":        "Detroit Mercy",
        "Eastern Washington Eagles":   "Eastern Washington",
        "Georgetown Hoyas":            "Georgetown",
        "Georgia Tech Yellow Jackets": "Georgia Tech",
        "Harvard Crimson":             "Harvard",
        "Houston Christian Huskies":   "Houston Christian",
        "Idaho Vandals":               "Idaho",
        "McNeese Cowgirls":            "McNeese",
        "Michigan State":              "Michigan St.",
        "Milwaukee Panthers":          "Milwaukee",
        "Mississippi St.":             "Mississippi St",
        "Montana Lady Griz":           "Montana",
        "North Carolina A&T Aggies":   "North Carolina A&T",
        "North Carolina Central Eagles": "North Carolina Central",
        "Northern Kentucky Norse":     "Northern Kentucky",
        "Portland State Vikings":      "Portland St.",
        "SE Louisiana Lady Lions":     "SE Louisiana",
        # ESPN school name inconsistencies — same school, two display strings
        "Charleston Cougars":                "Col. of Charleston",
        "Southern Indiana Screaming Eagles": "Southern Ind.",
    }

    # ==========================================
    # 2. THE PLAYER MAPPING DICTIONARY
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
        "P. Bueckers": "Paige Bueckers",
        'Julia Garcia Roig': 'Júlia Garcia Roig',
        'Maria Sanchez Pitarch': 'María Sánchez Pitarch',
        'Yirsy Queliz': 'Yirsy Quéliz',
        'Marta Suarez': 'Marta Suárez',
        'Gemma Nunez': 'Gemma Nuñez',
        'Julie Nekolna': 'Julie Nekolná',
        'Tilda Sjokvist': 'Tilda Sjökvist',
        'Aurora Sorbye': 'Aurora Sørbye',
        'Vivien Nejasmic': 'Vivien Nejašmić',
        'Vivien Nejašmic': 'Vivien Nejašmić',
        'Brooke Q. Daniels': 'Brooke Quarles Daniels',
        'Crystal Fuqu Wang': 'Crystal Wang',
        'Sam Crispe': 'Samantha Crispe',
        'GiGi Gamble': 'Gigi Gamble',
        "Nal'La Bennett": "Nal'la Bennett",
        'Sandra Frau Garcia': 'Sandra Frau-Garcia',
        'Isabela Lu.-Gonzales': 'Isabela Lujan-Gonzales',
        'Deryanis Colon Velez': 'Deryanis Velez',
        'Dorja Iva Zaja': 'Dorja Zaja',
        'Carmen Taylor': 'Charmen Taylor',
        "Ja'Navia Gage": 'Janavia Gage',
        'Theresa Hagans Jr.': 'Theresa Hagans',
        'Eibhlin Leeson': 'Evie Leeson',
        'Cristina Sanchez Cerqueira': 'Cristina Sánchez Cerqueira',
        'Ines Sotelo': 'Inés Sotelo',
        'Vivien Nejasmic': 'Vivien Nejašmić',
        'Vivien Nejašmic': 'Vivien Nejašmić',
        'Maria Sánchez Pitarch': 'María Sánchez Pitarch',
        'Debora dos Santos': 'Debora Reis Dos Santos',
        'Chet Nweke': 'Chetanna Nweke',
        'Xing Stewart-Greer': 'Zing Stewart-Greer',
        'Jasmine Gipson': 'Jazzy Gipson',
        'Mia Pauldo': 'Mya Pauldo',
        'Taryn Barbot': 'Taylor Barbot',
    }

    try:
        with sqlite3.connect(DB_NAME) as conn:
            cursor = conn.cursor()
            
            print("🧼 Scrubbing dirty data from the database...")
            
            # 1. Scrub Teams & Opponents
            for dirty_name, clean_name in team_cleaner.items():
                cursor.execute("UPDATE player_logs SET team_name = ? WHERE team_name = ?", (clean_name, dirty_name))
                cursor.execute("UPDATE player_logs SET opponent = ? WHERE opponent = ?", (clean_name, dirty_name))
            
            # 2. Scrub Players
            for dirty_name, clean_name in player_cleaner.items():
                cursor.execute("UPDATE player_logs SET player_name = ? WHERE player_name = ?", (clean_name, dirty_name))

            # 3. Trim trailing spaces just in case
            cursor.execute("UPDATE player_logs SET player_name = TRIM(player_name)")
            
            conn.commit()
            print("✅ Database is officially pristine.")

    except Exception as e:
        print(f"❌ Database error: {e}")

if __name__ == "__main__":
    clean_historical_data()