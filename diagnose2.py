import sqlite3, sys

DB = sys.argv[1] if len(sys.argv) > 1 else "ncaa_wbk_props.db"
conn = sqlite3.connect(DB)

print("=== GAME_ID FORMAT COMPARISON ===\n")

print("Sample game_ids from player_logs (is_home NULL):")
rows = conn.execute("""
    SELECT DISTINCT game_id FROM player_logs 
    WHERE is_home IS NULL LIMIT 10
""").fetchall()
for r in rows: print(f"  player_logs: '{r[0]}'")

print()
print("Sample game_ids from games table:")
rows2 = conn.execute("SELECT DISTINCT game_id FROM games LIMIT 10").fetchall()
for r in rows2: print(f"  games:       '{r[0]}'")

print()
print("=== DO ANY game_ids overlap? ===")
overlap = conn.execute("""
    SELECT COUNT(*) FROM player_logs pl
    WHERE pl.game_id IN (SELECT game_id FROM games)
    AND pl.is_home IS NULL
""").fetchone()[0]
print(f"  player_logs rows (is_home NULL) with matching game_id in games: {overlap:,}")

total_overlap = conn.execute("""
    SELECT COUNT(*) FROM player_logs pl
    WHERE pl.game_id IN (SELECT game_id FROM games)
""").fetchone()[0]
print(f"  ALL player_logs rows with matching game_id in games: {total_overlap:,}")

print()
print("=== games table stats ===")
cnt = conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
print(f"  Total games rows: {cnt:,}")
genders = conn.execute("""
    SELECT DISTINCT substr(game_id,1,3), COUNT(*) 
    FROM games GROUP BY substr(game_id,1,3) LIMIT 5
""").fetchall()
print(f"  game_id prefixes: {genders}")

print()
print("=== player_logs gender breakdown ===")
for row in conn.execute("""
    SELECT gender, COUNT(*), 
           COUNT(CASE WHEN is_home IS NULL THEN 1 END) as null_home
    FROM player_logs GROUP BY gender
""").fetchall():
    print(f"  gender={row[0]}: {row[1]:,} rows, {row[2]:,} is_home null")

conn.close()
