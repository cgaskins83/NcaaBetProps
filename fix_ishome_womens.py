"""
fix_ishome_womens.py
--------------------
Fixes is_home for womens rows whose game_ids don't exist in the games table.

Root cause: womens data was seeded from ncaa-api.henrygd.me which uses short
7-digit game IDs (e.g. 6517050). The games table was populated from ESPN's
scoreboard API which uses 9-digit IDs (e.g. 401804834). They never match.

Solution: For each game_id in player_logs, we already have every player from
both teams. We know team_name and opponent for every row. Within a single game,
if team A lists team B as their opponent, then A and B played each other.
We can determine home/away by checking the ESPN boxscore API — but we already
have this: the scraper stamps is_home from ESPN's homeAway field at scrape time.

So the real question is: why are 96k womens rows NULL?
Answer: these rows were inserted BEFORE the is_home column was added to the schema
(it was added via migration, defaulting to NULL for all pre-existing rows).

Fix: use the rows that DO have is_home set as a lookup table.
For each game_id + team_name combination, if ANY row has is_home set,
use that value for ALL rows with the same game_id + team_name.
"""

import sqlite3
import sys

DB = sys.argv[1] if len(sys.argv) > 1 else "ncaa_wbk_props.db"
conn = sqlite3.connect(DB)
cursor = conn.cursor()

print("=== Fixing is_home for womens rows via within-game propagation ===\n")

# Check how many rows already have is_home set (our source of truth)
has_value = conn.execute(
    "SELECT COUNT(*) FROM player_logs WHERE is_home IS NOT NULL"
).fetchone()[0]
needs_fix = conn.execute(
    "SELECT COUNT(*) FROM player_logs WHERE is_home IS NULL"
).fetchone()[0]
print(f"Rows with is_home set:  {has_value:,}")
print(f"Rows needing is_home:   {needs_fix:,}")

# Step 1: propagate is_home within the same game_id + team_name
# If any row for a team in a game has is_home set, all rows for that team
# in that game get the same value.
print("\n📡 Step 1: propagating is_home within game_id + team_name...")
cursor.execute("""
    UPDATE player_logs AS target
    SET is_home = (
        SELECT source.is_home
        FROM player_logs source
        WHERE source.game_id   = target.game_id
          AND source.team_name = target.team_name
          AND source.is_home IS NOT NULL
        LIMIT 1
    )
    WHERE target.is_home IS NULL
      AND EXISTS (
        SELECT 1 FROM player_logs source
        WHERE source.game_id   = target.game_id
          AND source.team_name = target.team_name
          AND source.is_home IS NOT NULL
      )
""")
step1 = cursor.rowcount
conn.commit()
print(f"   ✅ Propagated: {step1:,} rows")

# Step 2: for any remaining NULLs, infer from opponent's is_home
# If team B is listed as home (is_home=1) in game G, then team A (away) = 0
print("\n📡 Step 2: inferring from opponent is_home...")
cursor.execute("""
    UPDATE player_logs AS target
    SET is_home = CASE
        WHEN (
            SELECT source.is_home FROM player_logs source
            WHERE source.game_id   = target.game_id
              AND source.team_name = target.opponent
              AND source.is_home IS NOT NULL
            LIMIT 1
        ) = 1 THEN 0
        WHEN (
            SELECT source.is_home FROM player_logs source
            WHERE source.game_id   = target.game_id
              AND source.team_name = target.opponent
              AND source.is_home IS NOT NULL
            LIMIT 1
        ) = 0 THEN 1
        ELSE NULL
    END
    WHERE target.is_home IS NULL
      AND EXISTS (
        SELECT 1 FROM player_logs source
        WHERE source.game_id   = target.game_id
          AND source.team_name = target.opponent
          AND source.is_home IS NOT NULL
      )
""")
step2 = cursor.rowcount
conn.commit()
print(f"   ✅ Inferred from opponent: {step2:,} rows")

# Step 3: for any still-null rows, check if this game_id exists in games table
# with the ESPN long ID format (covers any mens rows that slipped through)
print("\n📡 Step 3: games table JOIN for remaining NULLs...")
cursor.execute("""
    UPDATE player_logs
    SET is_home = (
        SELECT CASE WHEN player_logs.team_name = g.home_team THEN 1 ELSE 0 END
        FROM games g WHERE g.game_id = player_logs.game_id LIMIT 1
    )
    WHERE is_home IS NULL
      AND EXISTS (SELECT 1 FROM games g WHERE g.game_id = player_logs.game_id)
""")
step3 = cursor.rowcount
conn.commit()
print(f"   ✅ Matched from games table: {step3:,} rows")

# Final report
still_null = conn.execute(
    "SELECT COUNT(*) FROM player_logs WHERE is_home IS NULL"
).fetchone()[0]
total = conn.execute("SELECT COUNT(*) FROM player_logs").fetchone()[0]

print(f"\n{'='*50}")
print(f"Total fixed:  {step1 + step2 + step3:,} rows")
print(f"Still null:   {still_null:,} / {total:,}")

if still_null > 0:
    # Show what's left — these are likely games where NO player had is_home set
    sample = conn.execute("""
        SELECT game_id, team_name, COUNT(*) as cnt
        FROM player_logs WHERE is_home IS NULL
        GROUP BY game_id, team_name
        ORDER BY cnt DESC LIMIT 10
    """).fetchall()
    print("\nRemaining null samples (game_id, team, count):")
    for gid, team, cnt in sample:
        print(f"  game={gid}  team='{team}'  rows={cnt}")
    print("\nThese are likely early-season games scraped before is_home")
    print("was added to the schema. Run backfill_db.py to re-scrape them.")

conn.close()
print("\n✅ Done.")
