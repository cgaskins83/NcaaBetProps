import sqlite3
from config import DB_NAME

def upgrade_database():
    print("🛠️ Initiating FMR PLYR Schema Migration...")
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    try:
        # The SQL command to safely add a new column to an existing table
        cursor.execute("ALTER TABLE player_logs ADD COLUMN position TEXT;")
        conn.commit()
        print("✅ SUCCESS: The 'position' column has been permanently added to your database!")
    except sqlite3.OperationalError as e:
        # If you run this twice by accident, it won't crash
        print(f"⚠️ Notice: {e}")
        
    conn.close()

if __name__ == "__main__":
    upgrade_database()