import requests
import json

# This is the specific game ID from your earlier logs
url = "https://ncaa-api.henrygd.me/game/6517218/boxscore" 

print("Fetching data...")
response = requests.get(url)
data = response.json()

# We only want to look at the 'teams' section where the school names supposedly live
teams_data = data.get('teams', [])

# Print it out nicely formatted so we can read the matrix
print("\n--- RAW TEAM DATA ---")
print(json.dumps(teams_data, indent=2))