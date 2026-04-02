import sqlite3
import sys

DB = sys.argv[1] if len(sys.argv) > 1 else "ncaa_wbk_props.db"
conn = sqlite3.connect(DB)

print("=== DIAGNOSIS: is_home backfill failure ===\n")

# How many rows need is_home?
total_null = conn.execute("SELECT COUNT(*) FROM player_logs WHERE is_home IS NULL").fetchone()[0]
total      = conn.execute("SELECT COUNT(*) FROM player_logs").fetchone()[0]
print(f"Rows needing is_home: {total_null:,} / {total:,}\n")

# Sample team_names from player_logs that have no is_home
print("=== Sample team_name values in player_logs (no is_home) ===")
rows = conn.execute("""
    SELECT DISTINCT pl.team_name
    FROM player_logs pl
    WHERE pl.is_home IS NULL
    ORDER BY pl.team_name
    LIMIT 30
""").fetchall()
for r in rows:
    print(f"  player_logs: '{r[0]}'")

print()

# Sample home_team/away_team values in games table
print("=== Sample home_team/away_team values in games table ===")
rows2 = conn.execute("""
    SELECT DISTINCT home_team FROM games
    ORDER BY home_team LIMIT 30
""").fetchall()
for r in rows2:
    print(f"  games:       '{r[0]}'")

print()

# Find exact mismatches — team appears in player_logs but NOT in games
print("=== Teams in player_logs with no match in games ===")
mismatches = conn.execute("""
    SELECT DISTINCT pl.team_name, COUNT(*) as rows
    FROM player_logs pl
    WHERE pl.is_home IS NULL
      AND pl.team_name NOT IN (SELECT home_team FROM games)
      AND pl.team_name NOT IN (SELECT away_team FROM games)
    GROUP BY pl.team_name
    ORDER BY rows DESC
    LIMIT 40
""").fetchall()
for name, cnt in mismatches:
    print(f"  '{name}'  ({cnt:,} rows)")

print()

# Find games that DO match — what format are those team names?
print("=== Sample teams that DO match (is_home already set) ===")
matched = conn.execute("""
    SELECT DISTINCT pl.team_name, g.home_team
    FROM player_logs pl
    JOIN games g ON pl.game_id = g.game_id
    WHERE pl.team_name = g.home_team
    LIMIT 10
""").fetchall()
for pl, g in matched:
    print(f"  player_logs='{pl}'  games='{g}'")

conn.close()
