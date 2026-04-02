import requests
import json

# The exact game your script tried to read
game_id = "401808779"
url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/womens-college-basketball/summary?event={game_id}"

print(f"📡 Requesting Game {game_id}...")
r = requests.get(url)
data = r.json()

try:
    # Dig straight down to the labels
    labels = data['boxscore']['players'][0]['statistics'][0]['labels']
    print(f"\n🎯 FOUND LABELS: {labels}")
    
    # Let's also peek at the first player's raw stats to see how they map to the labels
    first_player_name = data['boxscore']['players'][0]['statistics'][0]['athletes'][0]['athlete']['displayName']
    first_player_stats = data['boxscore']['players'][0]['statistics'][0]['athletes'][0]['stats']
    
    print(f"🏀 {first_player_name}'s RAW STATS: {first_player_stats}")

except KeyError:
    print("\n❌ No labels found. ESPN marked this game 'Final' but never uploaded the box score data (A 'Ghost Game').")
except Exception as e:
    print(f"\n❌ Error: {e}")