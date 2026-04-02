import requests
import json

game_id = "401808779"
url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/womens-college-basketball/summary?event={game_id}"

print(f"📡 Requesting Game {game_id}...")
r = requests.get(url)
data = r.json()

print(f"Top-level keys: {list(data.keys())}")

if 'boxscore' not in data:
    print("❌ ERROR: ESPN completely removed the 'boxscore' key!")
else:
    print(f"✅ 'boxscore' found. Keys inside: {list(data['boxscore'].keys())}")
    
    if 'players' not in data['boxscore']:
        print("❌ ERROR: ESPN removed the 'players' key from 'boxscore'!")
    else:
        players = data['boxscore']['players']
        if not players:
            print("❌ ERROR: 'players' list is empty. (Ghost Game)")
        else:
            print("✅ 'players' data found. Digging into structure...")
            try:
                team_data = players[0]
                stats_group = team_data.get('statistics', [{}])[0]
                labels = stats_group.get('labels', [])
                first_athlete = stats_group.get('athletes', [{}])[0]
                
                print(f"\n👉 LABELS IN API: {labels}")
                print("\n--- FIRST PLAYER RAW DATA ---")
                print(json.dumps(first_athlete, indent=2))
            except Exception as e:
                print(f"❌ ERROR parsing player structure: {e}")
                print(json.dumps(players[0], indent=2)[:500])