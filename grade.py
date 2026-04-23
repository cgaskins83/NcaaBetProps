"""
grade.py — Model prediction tracking and auto-grading.

Flow:
  1. User clicks "Track Prediction" on any player card → save_prediction()
  2. update_today.py calls grade_pending_predictions() after each sport update
  3. pages/4_Accuracy.py reads model_predictions for calibration dashboard
"""

import sqlite3
import unicodedata
import uuid
import os
from datetime import datetime, date

from config import DB_NAME as DB_PATH


# Team abbreviation → full name for all four leagues.
# Used to normalize opponent names saved from PrizePicks (abbrevs)
# so they match player_logs entries (full names from ESPN scraper).
_TEAM_ABBREV: dict[str, str] = {
    # NBA
    "ATL": "Atlanta Hawks",       "BOS": "Boston Celtics",
    "BKN": "Brooklyn Nets",       "CHA": "Charlotte Hornets",
    "CHI": "Chicago Bulls",       "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks",    "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons",     "GSW": "Golden State Warriors",
    "HOU": "Houston Rockets",     "IND": "Indiana Pacers",
    "LAC": "LA Clippers",         "LAL": "Los Angeles Lakers",
    "MEM": "Memphis Grizzlies",   "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks",     "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans","NYK": "New York Knicks",
    "OKC": "Oklahoma City Thunder","ORL": "Orlando Magic",
    "PHI": "Philadelphia 76ers",  "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers","SAC": "Sacramento Kings",
    "SAS": "San Antonio Spurs",   "TOR": "Toronto Raptors",
    "UTA": "Utah Jazz",           "WAS": "Washington Wizards",
    # WNBA
    "ATL": "Atlanta Dream",       "CHI": "Chicago Sky",
    "CON": "Connecticut Sun",     "DAL": "Dallas Wings",
    "IND": "Indiana Fever",       "LAS": "Las Vegas Aces",
    "LAX": "Los Angeles Sparks",  "MIN": "Minnesota Lynx",
    "NYL": "New York Liberty",    "PHO": "Phoenix Mercury",
    "SEA": "Seattle Storm",       "WAS": "Washington Mystics",
}


def _expand_opponent(opp: str) -> list[str]:
    """
    Return candidate opponent strings to try in the DB query.
    Handles:
      - PrizePicks abbreviations like "ATL" → "Atlanta Hawks"
      - "vs ATL" / "@ ATL" prefixes
      - Already-full names passed through unchanged
    Always returns the original string as a fallback.
    """
    if not opp:
        return []
    clean = opp.strip().lstrip("@").lstrip("vs ").strip()
    candidates = [opp]  # always try the raw value first
    if clean != opp:
        candidates.append(clean)
    expanded = _TEAM_ABBREV.get(clean.upper())
    if expanded and expanded not in candidates:
        candidates.append(expanded)
    # Also try the upper-cased abbreviation directly
    if clean.upper() in _TEAM_ABBREV and clean.upper() not in candidates:
        candidates.append(clean.upper())
    return candidates


def _normalize_name(name: str) -> str:
    """
    Canonical form for fuzzy player-name matching.
    Strips accents (Jokić→Jokic), lowercases, removes Jr./II/III suffixes.
    Kept in sync with the identical function in fetch_prizepicks_lines.py.
    """
    name = "".join(
        c for c in unicodedata.normalize("NFD", name)
        if unicodedata.category(c) != "Mn"
    )
    for suffix in (" jr.", " jr", " ii", " iii", " iv"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    return name.strip().lower()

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
        if 'p_hit' not in existing:
            conn.execute("ALTER TABLE model_predictions ADD COLUMN p_hit REAL")
        if 'odds_type' not in existing:
            conn.execute("ALTER TABLE model_predictions ADD COLUMN odds_type TEXT DEFAULT 'standard'")
    _table_ready = True


# Run once at import time — no repeated DB pings on function calls
ensure_table()


def save_prediction(sport: str, player: str, team: str, opponent: str,
                    stat: str, line: float,
                    pred_floor: float, pred_median: float, pred_ceiling: float,
                    game_date: str = None, p_hit: float = None,
                    odds_type: str = "standard"):
    """
    Log a model prediction. Call when user clicks "Track Prediction".
    Returns the pred_id so UI can confirm the save.

    is_playoff is set automatically based on game_date (or today when absent).
    April 19 – June 30 → is_playoff=1.

    p_hit: Poisson/Tweedie P(hit) for the predicted direction — used for
    probability calibration analysis in pages/4_Accuracy.py.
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
                 edge, signal, result, is_playoff, p_hit, odds_type)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,'Pending',?,?,?)
        """, (
            pred_id,
            datetime.now().strftime('%Y-%m-%d %H:%M'),
            sport, player, team, opponent,
            gdate,
            stat, line, pred_floor, pred_median, pred_ceiling,
            edge, signal,
            playoff_fl,
            round(p_hit, 4) if p_hit is not None else None,
            odds_type,
        ))
    return pred_id


def grade_pending_predictions():
    """
    Called by update_today.py after each data fetch.
    Looks up actual stat values from player_logs and grades Pending predictions.
    Returns count of newly graded predictions.

    Name matching: normalizes both sides (strips accents, suffixes) so
    "Nikola Jokić" (PrizePicks) matches "Nikola Jokic" (DB).

    Date matching: tries exact game_date first, then expands to a ±2 day
    window to cover late scraping and timezone edge cases.
    """
    graded = 0

    with get_db_conn() as conn:
        pending = conn.execute(
            "SELECT * FROM model_predictions WHERE result = 'Pending'"
        ).fetchall()

        # Build a normalized-name → actual DB name index once for the whole batch
        db_names = conn.execute(
            "SELECT DISTINCT player_name FROM player_logs"
        ).fetchall()
        name_index: dict[str, str] = {
            _normalize_name(r["player_name"]): r["player_name"]
            for r in db_names
        }

        for pred in pending:
            stat_col = STAT_COL_MAP.get(pred['stat'])
            if not stat_col:
                continue

            # Resolve prediction player name → DB player name via normalization
            db_name = name_index.get(_normalize_name(pred['player']), pred['player'])

            # Normalize game_date to ISO format
            game_date_iso = pred['game_date'].replace('/', '-') if pred['game_date'] else None
            if not game_date_iso:
                continue

            # Build expanded opponent candidates (handles "ATL" → "Atlanta Hawks" etc.)
            opp_candidates = _expand_opponent(pred['opponent'] or '')

            # Helper: try a query with each opponent candidate, return first hit
            def _try_query(date_clause: str, date_params: list):
                if opp_candidates:
                    ph = ",".join("?" * len(opp_candidates))
                    return conn.execute(f"""
                        SELECT {stat_col} as actual_val
                        FROM player_logs
                        WHERE player_name = ?
                          AND opponent IN ({ph})
                          AND {date_clause}
                        ORDER BY game_date ASC LIMIT 1
                    """, [db_name] + opp_candidates + date_params).fetchone()
                # No opponent info — match on player + date only
                return conn.execute(f"""
                    SELECT {stat_col} as actual_val
                    FROM player_logs
                    WHERE player_name = ?
                      AND {date_clause}
                    ORDER BY game_date ASC LIMIT 1
                """, [db_name] + date_params).fetchone()

            # Try exact date first, then ±2 day window
            date_exact  = "replace(game_date, '/', '-') = ?"
            date_window = "replace(game_date, '/', '-') BETWEEN ? AND date(?, '+2 days')"

            row = _try_query(date_exact, [game_date_iso])
            if row is None:
                row = _try_query(date_window, [game_date_iso, game_date_iso])

            # Last resort: player + date only (no opponent filter)
            if row is None:
                row = conn.execute(f"""
                    SELECT {stat_col} as actual_val FROM player_logs
                    WHERE player_name = ?
                      AND replace(game_date, '/', '-') = ?
                    ORDER BY game_date ASC LIMIT 1
                """, (db_name, game_date_iso)).fetchone()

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


def get_coverage_stats(days: int = 7) -> dict:
    """
    Returns prediction coverage for a rolling window.

    Coverage = % of saved predictions that successfully graded.
    Low coverage (< 80%) signals a systematic name-matching or date-matching failure.

    Returns dict with keys: total, graded, pending, coverage_pct, window_days
    """
    import pandas as pd
    try:
        with get_db_conn() as conn:
            df = pd.read_sql_query(f"""
                SELECT result, saved_at FROM model_predictions
                WHERE saved_at >= date('now', '-{days} days')
            """, conn)
        if df.empty:
            return {"total": 0, "graded": 0, "pending": 0, "coverage_pct": None, "window_days": days}
        total   = len(df)
        graded  = df["result"].isin(["Over Hit", "Under Hit", "Over Miss", "Under Miss", "Push"]).sum()
        pending = (df["result"] == "Pending").sum()
        coverage_pct = round(graded / total * 100, 1) if total > 0 else None
        return {
            "total": int(total), "graded": int(graded),
            "pending": int(pending), "coverage_pct": coverage_pct,
            "window_days": days,
        }
    except Exception:
        return {"total": 0, "graded": 0, "pending": 0, "coverage_pct": None, "window_days": days}


def get_hit_rate_by_edge(stat: str, sport: str, edge_magnitude: float,
                         min_samples: int = 20,
                         shrinkage_weight: int = 30) -> tuple[float | None, int]:
    """
    Returns (shrunk_hit_rate, sample_count) for the edge bucket containing edge_magnitude.

    Used by the Kelly Criterion to replace the ad-hoc p_win formula with
    the model's actual observed win rate at this edge level.

    Applies Bayesian shrinkage toward 0.5 (the fair-coin prior):
        p_shrunk = (n * hit_rate + shrinkage_weight * 0.5) / (n + shrinkage_weight)

    With shrinkage_weight=30, an observed 60% hit rate from 30 samples shrinks to 55%.
    This prevents Kelly from dramatically oversizing on small observed samples.
    At n=300+ samples the shrinkage effect is <1% — effectively zero.

    Returns (None, 0) if fewer than min_samples exist in the bucket.
    Only uses the matching is_playoff context (regular season vs playoffs).
    """
    import pandas as pd

    def _bucket(e: float) -> tuple[float, float]:
        """Return (low, high) bounds of the edge bucket."""
        ae = abs(e)
        if ae < 1.0:  return (0.0, 1.0)
        if ae < 2.0:  return (1.0, 2.0)
        if ae < 3.5:  return (2.0, 3.5)
        if ae < 6.0:  return (3.5, 6.0)
        return (6.0, 999.0)

    low, high = _bucket(edge_magnitude)
    current_playoff = is_playoff_game()

    try:
        with get_db_conn() as conn:
            df = pd.read_sql_query("""
                SELECT result, edge FROM model_predictions
                WHERE sport = ? AND stat = ?
                  AND is_playoff = ?
                  AND result IN ('Over Hit','Under Hit','Over Miss','Under Miss')
                  AND ABS(edge) >= ? AND ABS(edge) < ?
            """, conn, params=(sport, stat, current_playoff, low, high))

        n = len(df)
        if n < min_samples:
            return None, n

        raw_rate = df["result"].isin(["Over Hit", "Under Hit"]).mean()
        # Shrink toward 0.5 — prevents Kelly oversizing on small samples
        shrunk = (n * raw_rate + shrinkage_weight * 0.5) / (n + shrinkage_weight)
        return round(float(shrunk), 4), n
    except Exception:
        return None, 0


def load_predictions():
    """Return all predictions as a DataFrame. Cached at the call site with st.cache_data."""
    import pandas as pd
    with get_db_conn() as conn:
        return pd.read_sql_query(
            "SELECT * FROM model_predictions ORDER BY saved_at DESC", conn
        )


def get_probability_calibration(sport: str = None, n_buckets: int = 10) -> "pd.DataFrame":
    """
    Returns a calibration DataFrame grouping graded predictions by P(hit) bucket.

    Each row:
      bucket_label   — e.g. "50–55%"
      bucket_mid     — midpoint of the bucket (for plotting)
      predicted_prob — mean P(hit) within the bucket
      actual_rate    — empirical hit rate within the bucket
      n              — sample count

    Only includes graded rows with a non-null p_hit.
    When sport is provided, filters to that sport.
    Respects is_playoff context (today's date determines which window to use).
    Returns empty DataFrame when fewer than 5 total graded rows have p_hit.
    """
    import pandas as pd
    import numpy as np

    current_playoff = is_playoff_game()
    try:
        with get_db_conn() as conn:
            query = """
                SELECT p_hit, result FROM model_predictions
                WHERE result IN ('Over Hit','Under Hit','Over Miss','Under Miss')
                  AND p_hit IS NOT NULL
                  AND is_playoff = ?
            """
            params = [current_playoff]
            if sport:
                query += " AND sport = ?"
                params.append(sport)
            df = pd.read_sql_query(query, conn, params=params)
    except Exception:
        return pd.DataFrame()

    if len(df) < 5:
        return pd.DataFrame()

    df["hit"] = df["result"].isin(["Over Hit", "Under Hit"]).astype(int)

    # Bin into equal-width buckets from 0.5 to 1.0 (meaningful P(hit) range)
    bins = np.linspace(0.50, 1.00, n_buckets + 1)
    df["bucket"] = pd.cut(df["p_hit"], bins=bins, include_lowest=True)

    cal = (
        df.groupby("bucket", observed=True)
        .agg(
            predicted_prob=("p_hit", "mean"),
            actual_rate=("hit", "mean"),
            n=("hit", "count"),
        )
        .reset_index()
    )
    cal = cal[cal["n"] > 0].copy()
    cal["bucket_mid"] = cal["bucket"].apply(lambda b: (b.left + b.right) / 2)
    cal["bucket_label"] = cal["bucket"].apply(
        lambda b: f"{b.left*100:.0f}–{b.right*100:.0f}%"
    )
    return cal[["bucket_label", "bucket_mid", "predicted_prob", "actual_rate", "n"]]
