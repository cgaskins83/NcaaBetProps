"""
healthcheck.py — Run this every morning before trusting any app output.

Usage:
    python3 healthcheck.py

Prints a pass/fail checklist and exits 0 if all critical checks pass,
1 if any critical check fails (so you can hook it into a cron alert).
"""

import sqlite3
import os
import sys
import json
import joblib
import requests
import pandas as pd
from datetime import datetime, timedelta, date

# ── Config ────────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DB_NAME

ROOT = os.path.dirname(os.path.abspath(__file__))

PASS  = "  ✅ PASS"
FAIL  = "  ❌ FAIL"
WARN  = "  ⚠️  WARN"
INFO  = "  ℹ️  INFO"

results = []   # (label, status, detail)
critical_failures = 0

def record(label, status, detail="", critical=True):
    global critical_failures
    results.append((label, status, detail))
    if status == FAIL and critical:
        critical_failures += 1

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATABASE REACHABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n── 1. DATABASE ──────────────────────────────────────────────────────────")
try:
    conn = sqlite3.connect(DB_NAME)
    conn.execute("SELECT 1")
    tables = pd.read_sql_query(
        "SELECT name FROM sqlite_master WHERE type='table'", conn
    )['name'].tolist()
    record("DB reachable", PASS, DB_NAME)

    required_tables = ['player_logs', 'model_predictions']
    for t in required_tables:
        if t in tables:
            record(f"Table '{t}' exists", PASS)
        else:
            record(f"Table '{t}' exists", FAIL, "Run database.py to create it")
except Exception as e:
    record("DB reachable", FAIL, str(e))
    conn = None

# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA FRESHNESS
# ─────────────────────────────────────────────────────────────────────────────
print("\n── 2. DATA FRESHNESS ────────────────────────────────────────────────────")
if conn:
    today_et = datetime.utcnow() - timedelta(hours=4)
    sports = {
        'N': ('NBA',  1),   # (label, max stale days before warning)
        'B': ('WNBA', 180), # WNBA off-season OK
        'W': ('NCAAW', 10),
        'M': ('NCAAM', 10),
    }
    freshness = pd.read_sql_query(
        "SELECT gender, MAX(game_date) as latest FROM player_logs GROUP BY gender", conn
    )
    freshness_map = dict(zip(freshness['gender'], freshness['latest']))

    for gcode, (gname, warn_days) in sports.items():
        latest_str = freshness_map.get(gcode)
        if not latest_str:
            record(f"{gname} data exists", WARN, "No rows found", critical=False)
            continue
        try:
            latest = datetime.strptime(latest_str.replace('/', '-')[:10], '%Y-%m-%d')
            stale_days = (today_et - latest).days
            if stale_days <= warn_days:
                record(f"{gname} freshness", PASS, f"Last game: {latest_str} ({stale_days}d ago)")
            else:
                sev = FAIL if stale_days > warn_days * 2 else WARN
                record(f"{gname} freshness", sev,
                       f"Last game: {latest_str} ({stale_days}d ago) — run update_today.py",
                       critical=(sev == FAIL))
        except Exception as e:
            record(f"{gname} freshness", WARN, f"Could not parse date: {latest_str} — {e}", critical=False)

# ─────────────────────────────────────────────────────────────────────────────
# 3. TEAM NAME INTEGRITY
# ─────────────────────────────────────────────────────────────────────────────
print("\n── 3. TEAM NAME INTEGRITY ───────────────────────────────────────────────")
if conn:
    teams = set(pd.read_sql_query(
        "SELECT DISTINCT team_name FROM player_logs", conn
    )['team_name'].str.strip())
    opps  = set(pd.read_sql_query(
        "SELECT DISTINCT opponent FROM player_logs", conn
    )['opponent'].str.strip())

    orphan_opps = opps - teams
    if not orphan_opps:
        record("Opponent↔team_name consistency", PASS, "All opponent names match a team_name")
    else:
        record("Opponent↔team_name consistency", WARN,
               f"{len(orphan_opps)} opponent(s) with no matching team_name (affects defense ratings): "
               + ", ".join(sorted(orphan_opps)[:5]),
               critical=False)

    # Check for duplicate player-game rows (PK integrity)
    dupes = pd.read_sql_query("""
        SELECT COUNT(*) as cnt FROM (
            SELECT game_id, player_name, COUNT(*) as n
            FROM player_logs GROUP BY game_id, player_name HAVING n > 1
        )
    """, conn).iloc[0]['cnt']
    if dupes == 0:
        record("No duplicate player-game rows", PASS)
    else:
        record("No duplicate player-game rows", FAIL,
               f"{int(dupes)} duplicate rows — run clean_db.py")

# ─────────────────────────────────────────────────────────────────────────────
# 4. MODEL FILES PRESENT & LOADABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n── 4. MODEL FILES ───────────────────────────────────────────────────────")
model_specs = {
    'NBA':  [('fmr_plyr_n', 'PTS'), ('fmr_plyr_n_reb', 'REB'), ('fmr_plyr_n_ast', 'AST'),
             ('fmr_plyr_n_stl', 'STL'), ('fmr_plyr_n_blk', 'BLK'), ('fmr_plyr_n_3pm', '3PM')],
    'WNBA': [('fmr_plyr_b', 'PTS'), ('fmr_plyr_b_reb', 'REB'), ('fmr_plyr_b_ast', 'AST')],
    'NCAAW':[('fmr_plyr_w', 'PTS'), ('fmr_plyr_w_reb', 'REB'), ('fmr_plyr_w_ast', 'AST')],
    'NCAAM':[('fmr_plyr_m', 'PTS'), ('fmr_plyr_m_reb', 'REB'), ('fmr_plyr_m_ast', 'AST')],
}
for sport, specs in model_specs.items():
    for prefix, label in specs:
        missing = []
        bad     = []
        for suffix in ['floor', 'median', 'ceiling']:
            fpath = os.path.join(ROOT, f'{prefix}_{suffix}_model.joblib')
            if not os.path.exists(fpath):
                missing.append(suffix)
                continue
            try:
                b = joblib.load(fpath)
                if not isinstance(b, dict) or 'model' not in b or 'features' not in b:
                    bad.append(suffix)
            except Exception:
                bad.append(suffix)
        if missing:
            record(f"{sport} {label} models", WARN,
                   f"Missing: {missing} — run predict_team.py --gender {'N' if sport=='NBA' else 'B' if sport=='WNBA' else 'W' if sport=='NCAAW' else 'M'}",
                   critical=False)
        elif bad:
            record(f"{sport} {label} models", FAIL, f"Corrupt files: {bad}")
        else:
            record(f"{sport} {label} models", PASS)

# ─────────────────────────────────────────────────────────────────────────────
# 5. TRAINING / INFERENCE FEATURE ALIGNMENT
# ─────────────────────────────────────────────────────────────────────────────
print("\n── 5. FEATURE ALIGNMENT ─────────────────────────────────────────────────")
# The model bundle stores the exact feature list it was trained on.
# get_live_features() must supply all of them. We check the intersection.
KNOWN_LIVE_FEATURES = {
    # Keys returned by get_live_features() in 3_NBA.py
    'N': {'ewma_pts','ewma_mins','ewma_fga','ewma_reb','ewma_ast','ewma_stl','ewma_blk','ewma_3pm',
          'is_home','is_b2b','pts_std_last_5','reb_std_last_5','ast_std_last_5',
          'stl_std_last_5','blk_std_last_5','threepm_std_last_5',
          'days_rest','opp_def_vs_position','opp_adj_def_rtg','opp_pace',
          'fta_last_3','tov_last_3','volume_proxy','form_trend',
          'season_avg_pts','season_avg_reb','season_avg_ast',
          'season_avg_stl','season_avg_blk','season_avg_3pm',
          'player_home_avg_pts','player_away_avg_pts','home_away_split'},
}
for gcode, live_feats in KNOWN_LIVE_FEATURES.items():
    sport = {'N':'NBA','B':'WNBA','W':'NCAAW','M':'NCAAM'}[gcode]
    prefix_map = {'N':'fmr_plyr_n','B':'fmr_plyr_b','W':'fmr_plyr_w','M':'fmr_plyr_m'}
    prefix = prefix_map[gcode]
    mpath = os.path.join(ROOT, f'{prefix}_median_model.joblib')
    if not os.path.exists(mpath):
        continue
    bundle = joblib.load(mpath)
    trained = set(bundle['features'])
    missing_from_live = trained - live_feats
    if not missing_from_live:
        record(f"{sport} PTS model feature alignment", PASS,
               f"{len(trained)} features all supplied at inference")
    else:
        record(f"{sport} PTS model feature alignment", FAIL,
               f"Model expects features not returned by get_live_features(): {missing_from_live}")

# ─────────────────────────────────────────────────────────────────────────────
# 6. ESPN API REACHABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n── 6. ESPN API ──────────────────────────────────────────────────────────")
today_str = date.today().strftime("%Y%m%d")
try:
    r = requests.get(
        f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={today_str}",
        timeout=8
    )
    if r.status_code == 200 and 'events' in r.json():
        events = r.json()['events']
        record("ESPN NBA API", PASS, f"{len(events)} games on today's slate")
    elif r.status_code == 429:
        record("ESPN NBA API", WARN, "Rate-limited (429) — wait a few minutes", critical=False)
    else:
        record("ESPN NBA API", WARN, f"HTTP {r.status_code}", critical=False)
except Exception as e:
    record("ESPN NBA API", WARN, f"Could not reach API: {e}", critical=False)

# ─────────────────────────────────────────────────────────────────────────────
# 7. GRADING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
print("\n── 7. GRADING PIPELINE ──────────────────────────────────────────────────")
if conn:
    preds = pd.read_sql_query(
        "SELECT result, stat, pred_median, actual_val FROM model_predictions", conn
    )
    total    = len(preds)
    pending  = (preds['result'] == 'Pending').sum()
    graded   = total - pending

    record("Prediction table readable", PASS, f"{total} total | {graded} graded | {pending} pending")

    if graded >= 10:
        graded_df = preds[~preds['result'].isin(['Pending','Graded'])].copy()
        graded_df['error'] = graded_df['pred_median'] - graded_df['actual_val']
        hit_rate = graded_df['result'].isin(['Over Hit','Under Hit']).mean() * 100
        bias     = graded_df['error'].mean()
        record("Hit rate (need 10+ samples)", PASS if hit_rate >= 52 else WARN,
               f"{hit_rate:.1f}% (52%+ = edge, 55%+ = strong edge at -110)",
               critical=False)
        record("Model bias check", PASS if abs(bias) < 1.5 else WARN,
               f"Mean error: {bias:+.2f} pts ({'over-projects' if bias>0 else 'under-projects'})",
               critical=False)
    else:
        record("Hit rate", INFO,
               f"Only {graded} graded — need 10+ to measure. Save predictions before games.",
               critical=False)

    # Stale pending predictions (game was >2 days ago but still Pending — grading is broken)
    if pending > 0:
        try:
            stale_pending = pd.read_sql_query("""
                SELECT COUNT(*) as cnt FROM model_predictions
                WHERE result = 'Pending'
                  AND replace(game_date, '/', '-') < date('now', '-2 days')
            """, conn).iloc[0]['cnt']
            if stale_pending > 0:
                record("Stale pending predictions", FAIL,
                       f"{int(stale_pending)} predictions are >2 days old but still Pending — "
                       "grading query is failing (check team/player name match, date format)")
            else:
                record("Stale pending predictions", PASS, "All pending predictions are recent")
        except Exception as e:
            record("Stale pending check", WARN, str(e), critical=False)

# ─────────────────────────────────────────────────────────────────────────────
# 8. KEY COLUMN NULL RATES
# ─────────────────────────────────────────────────────────────────────────────
print("\n── 8. DATA QUALITY ──────────────────────────────────────────────────────")
if conn:
    q = pd.read_sql_query("""
        SELECT
            COUNT(*) as total,
            ROUND(100.0 * SUM(CASE WHEN is_home  IS NULL THEN 1 ELSE 0 END) / COUNT(*), 1) as pct_null_ishome,
            ROUND(100.0 * SUM(CASE WHEN position IS NULL THEN 1 ELSE 0 END) / COUNT(*), 1) as pct_null_pos,
            ROUND(100.0 * SUM(CASE WHEN gender   IS NULL THEN 1 ELSE 0 END) / COUNT(*), 1) as pct_null_gender,
            ROUND(100.0 * SUM(CASE WHEN minutes  = 0 THEN 1 ELSE 0 END)     / COUNT(*), 1) as pct_zero_mins
        FROM player_logs
    """, conn).iloc[0]

    for col, pct, thresh in [
        ('is_home',  q['pct_null_ishome'], 5.0),
        ('position', q['pct_null_pos'],    20.0),
        ('gender',   q['pct_null_gender'], 1.0),
    ]:
        status = PASS if pct <= thresh else WARN
        record(f"NULL rate: {col}", status, f"{pct}% null (threshold {thresh}%)", critical=False)

    zero_mins = q['pct_zero_mins']
    record("Zero-minute rows", PASS if zero_mins < 15 else WARN,
           f"{zero_mins}% of rows have 0 minutes (DNP rows — expected <15%)", critical=False)

# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
if conn:
    conn.close()

print("\n" + "═" * 68)
print("  DAILY HEALTH CHECK RESULTS")
print("═" * 68)
for label, status, detail in results:
    print(f"{status}  {label}")
    if detail:
        print(f"         {detail}")

print()
if critical_failures == 0:
    print("  ✅ ALL CRITICAL CHECKS PASSED — safe to use today's outputs.")
else:
    print(f"  ❌ {critical_failures} CRITICAL FAILURE(S) — DO NOT BET until fixed.")

print("═" * 68 + "\n")
sys.exit(0 if critical_failures == 0 else 1)
