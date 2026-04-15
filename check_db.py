import sqlite3
import pandas as pd
from config import DB_NAME

def inspect_database():
    print("🔍 Inspecting the FMR PLYR Database...")
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    # 1. Check if the column even exists in the table schema
    cursor.execute("PRAGMA table_info(player_logs)")
    columns = [info[1] for info in cursor.fetchall()]
    
    if 'position' not in columns:
        print("\n❌ VERDICT: The 'position' column does NOT exist in your database.")
        print("Action Needed: We need to update your scraper.py to grab it.")
        conn.close()
        return

    print("✅ The 'position' column exists in the schema! Checking for actual data...\n")
    
    # 2. Check how many rows actually have a position listed
    cursor.execute("SELECT COUNT(position) FROM player_logs WHERE position IS NOT NULL AND position != ''")
    populated_count = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM player_logs")
    total_count = cursor.fetchone()[0]
    
    # 3. Grab a quick 5-player sample to see what the data looks like
    df_sample = pd.read_sql_query("SELECT player_name, team_name, position FROM player_logs WHERE position IS NOT NULL LIMIT 5", conn)
    conn.close()
    
    print(f"📊 DATA HEALTH: {populated_count} out of {total_count} rows have a position listed.")
    print("\nHere is a quick sample of the data:")
    print(df_sample.to_string(index=False))
    
    if populated_count == 0:
        print("\n⚠️ VERDICT: The column exists, but it is COMPLETELY EMPTY.")
        print("Action Needed: We need to update scraper.py to scrape the position text from ESPN.")
    else:
        print("\n🔥 VERDICT: Your position data is live and populated. The AI is ready to hunt!")

if __name__ == "__main__":
    inspect_database()