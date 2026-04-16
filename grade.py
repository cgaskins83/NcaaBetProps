"""
grade.py — Model prediction tracking and auto-grading.

Flow:
  1. User clicks "Track Prediction" on any player card → save_prediction()
  2. update_today.py calls grade_pending_predictions() after each sport update
  3. pages/4_Accuracy.py reads model_predictions for calibration dashboard
"""

import sqlite3
import uuid
import os
from datetime import datetime, date

from config import DB_NAME as DB_PATH

# NBA playoff window — April 19 through June 30 (inclusive) each year.
# Predictions saved on any date in this range are flagged is_playoff=1.
_PLAYOFF_START = (4, 19)   # (month, day)
_PLAYOFF_END   = (6, 30)


def is_playoff_game(game_date: str | None = None) -> int:
    """
    Returns 1 if game_date falls within the NBA playoff window, 0 otherwise.
    Accepts 'YYYY/MM/DD', 'YYYY-MM-DD', or None (uses today).
    """
    if game_date:
        normalized = game_date.replace("/", "-")
        try:
            d = datetime.strptime(normalized[:10], "%Y-%m-%d").date()
        except ValueError:
            d = date.today()
    else:
        d = date.today()

    md = (d.month, d.day)
    return 1 if _PLAYOFF_START <= md <= _PLAYOFF_END else 0

# Stat column name in player_logs for each tracked stat
STAT_COL_MAP = {
    "points":   "points",
    "rebounds": "rebounds",
    "assists":  "assists",
    "steals":   "steals",
    "blocks":   "blocks",
    "threepm":  "threepm",
}

# Module-level sentinel — table is created once per Python process, not on every call
_table_ready = False


def get_db_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_table():
    global _table_ready
    if _table_ready:
        return
    with get_db_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS model_predictions (
                pred_id      TEXT PRIMARY KEY,
                saved_at     TEXT NOT NULL,
                sport        TEXT NOT NULL,
                player       TEXT NOT NULL,
                team         TEXT,
                opponent     TEXT,
                game_date    TEXT,
                stat         TEXT NOT NULL,
                line         REAL,
                pred_floor   REAL,
                pred_median  REAL,
                pred_ceiling REAL,
                edge         REAL,
                signal       TEXT,
                actual_val   REAL,
                result       TEXT DEFAULT 'Pending',
                graded_at    TEXT,
                is_playoff   INTEGER DEFAULT 0
            )
        """)
        # Non-breaking migration for existing DBs that already have the table
        # but were created before is_playoff was added.
        existing = {row[1] for row in conn.execute("PRAGMA table_info(model_predictions)")}
        if 'is_playoff' not in existing:
            conn.execute("ALTER TABLE model_predictions ADD COLUMN is_playoff INTEGER DEFAULT 0")
    _table_ready = True


# Run once at import time — no repeated DB pings on function calls
ensure_table()


def save_prediction(sport: str, player: str, team: str, opponent: str,
                    stat: str, line: float,
                    pred_floor: float, pred_median: float, pred_ceiling: float,
                    game_date: str = None):
    """
    Log a model prediction. Call when user clicks "Track Prediction".
    Returns the pred_id so UI can confirm the save.

    is_playoff is set automatically based on game_date (or today when absent).
    April 19 – June 30 → is_playoff=1.
    """
    if pred_median is None:
        return None

    edge       = round(pred_median - line, 2)
    signal     = "OVER" if edge > 0 else ("UNDER" if edge < 0 else "PASS")
    gdate      = game_date or date.today().strftime('%Y/%m/%d')
    playoff_fl = is_playoff_game(gdate)

    pred_id = str(uuid.uuid4())
    with get_db_conn() as conn:
        conn.execute("""
            INSERT INTO model_predictions
                (pred_id, saved_at, sport, player, team, opponent,
                 game_date, stat, line, pred_floor, pred_median, pred_ceiling,
                 edge, signal, result, is_playoff)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,'Pending',?)
        """, (
            pred_id,
            datetime.now().strftime('%Y-%m-%d %H:%M'),
            sport, player, team, opponent,
            gdate,
            stat, line, pred_floor, pred_median, pred_ceiling,
            edge, signal,
            playoff_fl,
        ))
    return pred_id


def grade_pending_predictions():
    """
    Called by update_today.py after each data fetch.
    Looks up actual stat values from player_logs and grades Pending predictions.
    Returns count of newly graded predictions.
    """
    graded = 0

    with get_db_conn() as conn:
        pending = conn.execute(
            "SELECT * FROM model_predictions WHERE result = 'Pending'"
        ).fetchall()

        for pred in pending:
            stat_col = STAT_COL_MAP.get(pred['stat'])
            if not stat_col:
                continue

            # Normalize both sides to ISO before comparing — DB stores slashes, predictions
            # may store either format. replace('/','-') is safe on both.
            row = conn.execute(f"""
                SELECT {stat_col} as actual_val
                FROM player_logs
                WHERE player_name = ?
                  AND opponent     = ?
                  AND replace(game_date, '/', '-') >= replace(?, '/', '-')
                ORDER BY game_date ASC
                LIMIT 1
            """, (pred['player'], pred['opponent'], pred['game_date'])).fetchone()

            if row is None:
                continue

            actual = row['actual_val']
            if actual is None:
                continue

            line = pred['line']
            if line is None:
                result = 'Graded'
            elif actual > line:
                result = 'Over Hit'  if pred['signal'] == 'OVER'  else 'Over Miss'
            elif actual < line:
                result = 'Under Hit' if pred['signal'] == 'UNDER' else 'Under Miss'
            else:
                result = 'Push'

            conn.execute("""
                UPDATE model_predictions
                SET actual_val=?, result=?, graded_at=?
                WHERE pred_id=?
            """, (float(actual), result, datetime.now().strftime('%Y-%m-%d %H:%M'), pred['pred_id']))
            graded += 1

    return graded


def get_calibration_bias(stat: str, sport: str = 'NBA') -> float:
    """
    Returns mean(pred_median - actual) from graded predictions for this stat+sport.
    Positive = model over-projects, negative = under-projects.
    Returns 0.0 if fewer than 10 graded samples exist (not enough signal).

    Only uses rows that share the same is_playoff value as today's date so
    regular-season calibration is never diluted by playoff variance (or vice versa).
    """
    import pandas as pd
    current_playoff = is_playoff_game()
    try:
        with get_db_conn() as conn:
            df = pd.read_sql_query("""
                SELECT pred_median, actual_val
                FROM model_predictions
                WHERE sport = ? AND stat = ?
                  AND is_playoff = ?
                  AND result NOT IN ('Pending', 'Graded')
                  AND actual_val IS NOT NULL AND pred_median IS NOT NULL
            """, conn, params=(sport, stat, current_playoff))
        if len(df) < 10:
            return 0.0
        return round(float((df['pred_median'] - df['actual_val']).mean()), 3)
    except Exception:
        return 0.0


def load_predictions():
    """Return all predictions as a DataFrame. Cached at the call site with st.cache_data."""
    import pandas as pd
    with get_db_conn() as conn:
        return pd.read_sql_query(
            "SELECT * FROM model_predictions ORDER BY saved_at DESC", conn
        )
