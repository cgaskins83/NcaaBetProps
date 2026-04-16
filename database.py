# database.py
import sqlite3
import pandas as pd
from config import DB_NAME, logging


def setup_database():
    """Initializes the relational database schema."""
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()

        # ------------------------------------------------------------------ #
        # Player Game Logs                                                     #
        # Added vs original: player_id, position, is_home, fgm, ftm          #
        # ------------------------------------------------------------------ #
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS player_logs (
                log_id      TEXT PRIMARY KEY,
                game_id     TEXT,
                game_date   DATE,
                player_id   TEXT,
                player_name TEXT,
                team_name   TEXT,
                opponent    TEXT,
                position    TEXT,
                is_home     INTEGER,
                gender      TEXT,
                minutes     INTEGER,
                points      INTEGER,
                rebounds    INTEGER,
                assists     INTEGER,
                steals      INTEGER,
                blocks      INTEGER,
                threepm     INTEGER,
                threepa     INTEGER,
                fga         INTEGER,
                fgm         INTEGER,
                fta         INTEGER,
                ftm         INTEGER,
                orb         INTEGER,
                tov         INTEGER
            )
        ''')

        # Games table (original schema preserved exactly)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS games (
                game_id     TEXT PRIMARY KEY,
                game_date   DATE,
                home_team   TEXT,
                away_team   TEXT,
                home_score  INTEGER,
                away_score  INTEGER
            )
        ''')

        # Model prediction tracking — saved before game, graded after
        cursor.execute('''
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
        ''')

        # Persistent bet tracking — pred_id links to model_predictions when bet
        # originates from a tracked prediction
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS bet_log (
                bet_id       TEXT PRIMARY KEY,
                logged_at    TEXT,
                sport        TEXT DEFAULT 'NBA',
                player       TEXT,
                stat         TEXT,
                line         REAL,
                side         TEXT,
                odds         INTEGER,
                stake        REAL,
                result       TEXT DEFAULT 'Pending',
                pnl          REAL DEFAULT 0.0,
                closing_line REAL,
                clv          REAL,
                pred_id      TEXT REFERENCES model_predictions(pred_id)
            )
        ''')

        conn.commit()

    logging.info("Database schemas verified.")

    # Run migration so existing DBs gain the new columns without data loss
    _migrate_player_logs(DB_NAME)


def _migrate_player_logs(db_name: str):
    """
    Safely adds new columns to existing tables if they don't already exist.
    SQLite doesn't support ADD COLUMN IF NOT EXISTS so we check manually.
    All existing data and original columns are completely untouched.
    """
    migrations = {
        'player_logs': {
            'player_id': 'TEXT',
            'position':  'TEXT',
            'is_home':   'INTEGER',
            'gender':    'TEXT',
            'fgm':       'INTEGER',
            'ftm':       'INTEGER',
            'steals':    'INTEGER',
            'blocks':    'INTEGER',
            'threepm':   'INTEGER',
            'threepa':   'INTEGER',
        },
        'bet_log': {
            'pred_id': 'TEXT',
        },
        'model_predictions': {
            'is_playoff': 'INTEGER DEFAULT 0',
        },
    }

    with sqlite3.connect(db_name) as conn:
        cursor = conn.cursor()
        for table, new_columns in migrations.items():
            cursor.execute(f"PRAGMA table_info({table})")
            existing = {row[1] for row in cursor.fetchall()}

            added = []
            for col, col_type in new_columns.items():
                if col not in existing:
                    cursor.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}")
                    added.append(col)

            if added:
                conn.commit()
                logging.info(f"🔧 Migration: added columns to {table}: {added}")
            else:
                logging.info(f"✅ {table} schema is up to date — no migration needed")


def save_dataframe_to_db(df: pd.DataFrame, table_name: str):
    """Utility function to append a pandas DataFrame directly into SQLite."""
    with sqlite3.connect(DB_NAME) as conn:
        df.to_sql(table_name, conn, if_exists='append', index=False)
        logging.info(f"Saved {len(df)} rows to {table_name}.")


def get_schema_report() -> dict:
    """
    Returns a dict describing current column coverage in player_logs.
    Useful for debugging which features will be available to the model.
    Run python database.py to see a live report.
    """
    try:
        with sqlite3.connect(DB_NAME) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(player_logs)")
            cols = [row[1] for row in cursor.fetchall()]

            cursor.execute("SELECT COUNT(*) FROM player_logs")
            row_count = cursor.fetchone()[0]

            key_cols = ['player_id', 'position', 'is_home', 'fgm', 'ftm']
            null_report = {}
            for col in key_cols:
                if col in cols:
                    cursor.execute(
                        f"SELECT ROUND(100.0 * SUM(CASE WHEN {col} IS NULL THEN 1 ELSE 0 END) "
                        f"/ COUNT(*), 1) FROM player_logs"
                    )
                    null_pct = cursor.fetchone()[0]
                    null_report[col] = (null_pct, f"{null_pct}% null")
                else:
                    null_report[col] = (None, "COLUMN MISSING")

            return {
                'total_rows': row_count,
                'columns':    cols,
                'null_rates': null_report,
            }
    except Exception as e:
        logging.error(f"Schema report failed: {e}")
        return {}


if __name__ == "__main__":
    setup_database()

    report = get_schema_report()
    print(f"\n📊 Database Report")
    print(f"   Total rows : {report.get('total_rows', 'N/A'):,}")
    print(f"   Columns    : {report.get('columns', [])}")
    print(f"\n   Key column null rates:")
    for col, (pct, label) in report.get('null_rates', {}).items():
        if pct is None:
            flag = "❌"
        elif pct == 0.0:
            flag = "✅"
        elif pct < 20.0:
            flag = "⚠️ "
        else:
            flag = "❌"
        print(f"   {flag}  {col:<15} {label}")
