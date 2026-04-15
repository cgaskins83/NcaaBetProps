import streamlit as st
import pandas as pd
import sqlite3
import joblib
from datetime import datetime, date, timezone, timedelta
import numpy as np
import os
import uuid
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grade import save_prediction, get_calibration_bias

st.set_page_config(page_title="FMR PLYR | NBA Edge Engine", page_icon="🏀", layout="wide")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)

# ==========================================
# 0. PERSISTENT BET LOG (SQLite)
# ==========================================
def _db_conn():
    """Return a connection to the shared DB and ensure bet_log table exists."""
    from config import DB_NAME as db_path
    conn = sqlite3.connect(db_path)
    conn.execute("""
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
            clv          REAL
        )
    """)
    conn.commit()
    return conn

@st.cache_data(ttl=1800)
def fetch_nba_injuries() -> dict:
    """
    Returns a dict of {player_name: status} for all NBA players with injury reports.
    Status values: 'Out', 'Doubtful', 'Questionable', 'Day-To-Day', 'Probable'
    """
    import requests
    try:
        data = requests.get(
            'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries',
            timeout=10
        ).json()
        injured = {}
        for team_data in data.get('injuries', []):
            for p in team_data.get('injuries', []):
                name   = p.get('athlete', {}).get('displayName', '')
                status = p.get('status', 'Unknown')
                if name:
                    injured[name] = status
        return injured
    except Exception:
        return {}

def load_bet_log() -> pd.DataFrame:
    """Load all NBA bets from the persistent database."""
    with _db_conn() as conn:
        try:
            return pd.read_sql_query(
                "SELECT * FROM bet_log WHERE sport='NBA' ORDER BY logged_at DESC", conn
            )
        except Exception:
            return pd.DataFrame()

def save_bet(bet: dict):
    """Insert or replace a bet row."""
    with _db_conn() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO bet_log
            (bet_id, logged_at, sport, player, stat, line, side, odds, stake, result, pnl, closing_line, clv)
            VALUES (:bet_id, :logged_at, :sport, :player, :stat, :line, :side, :odds, :stake,
                    :result, :pnl, :closing_line, :clv)
        """, bet)

def update_bet_result(bet_id: str, result: str, pnl: float, closing_line, clv):
    """Update result/pnl/closing_line/clv for an existing bet."""
    with _db_conn() as conn:
        conn.execute("""
            UPDATE bet_log SET result=?, pnl=?, closing_line=?, clv=? WHERE bet_id=?
        """, (result, pnl, closing_line, clv, bet_id))

# ==========================================
# 1. PIPELINE: DATA INGESTION & WASHING
# ==========================================
@st.cache_data(ttl=3600)
def load_db_data():
    """Load NBA player logs (gender='N')."""
    from config import DB_NAME as db_path
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM player_logs WHERE gender = 'N'", conn)
    conn.close()

    if df.empty:
        return df

    df['player_name'] = df['player_name'].str.strip()
    df['team_name']   = df['team_name'].str.strip()
    df['opponent']    = df['opponent'].str.strip()

    # Filter out non-NBA teams (China games, All-Star game, etc.)
    NBA_TEAMS = {
        "Atlanta Hawks", "Boston Celtics", "Brooklyn Nets", "Charlotte Hornets",
        "Chicago Bulls", "Cleveland Cavaliers", "Dallas Mavericks", "Denver Nuggets",
        "Detroit Pistons", "Golden State Warriors", "Houston Rockets", "Indiana Pacers",
        "LA Clippers", "LA Lakers", "Los Angeles Clippers", "Los Angeles Lakers",
        "Memphis Grizzlies", "Miami Heat", "Milwaukee Bucks", "Minnesota Timberwolves",
        "New Orleans Pelicans", "New York Knicks", "Oklahoma City Thunder", "Orlando Magic",
        "Philadelphia 76ers", "Phoenix Suns", "Portland Trail Blazers", "Sacramento Kings",
        "San Antonio Spurs", "Toronto Raptors", "Utah Jazz", "Washington Wizards",
    }
    df = df[df['team_name'].isin(NBA_TEAMS)].copy()

    # ESPN returns full NBA team names — map to short names for display
    team_cleaner = {
        "Atlanta Hawks":           "Atlanta Hawks",
        "Boston Celtics":          "Boston Celtics",
        "Brooklyn Nets":           "Brooklyn Nets",
        "Charlotte Hornets":       "Charlotte Hornets",
        "Chicago Bulls":           "Chicago Bulls",
        "Cleveland Cavaliers":     "Cleveland Cavaliers",
        "Dallas Mavericks":        "Dallas Mavericks",
        "Denver Nuggets":          "Denver Nuggets",
        "Detroit Pistons":         "Detroit Pistons",
        "Golden State Warriors":   "Golden State Warriors",
        "Houston Rockets":         "Houston Rockets",
        "Indiana Pacers":          "Indiana Pacers",
        "Los Angeles Clippers":    "LA Clippers",
        "Los Angeles Lakers":      "LA Lakers",
        "Memphis Grizzlies":       "Memphis Grizzlies",
        "Miami Heat":              "Miami Heat",
        "Milwaukee Bucks":         "Milwaukee Bucks",
        "Minnesota Timberwolves":  "Minnesota Timberwolves",
        "New Orleans Pelicans":    "New Orleans Pelicans",
        "New York Knicks":         "New York Knicks",
        "Oklahoma City Thunder":   "Oklahoma City Thunder",
        "Orlando Magic":           "Orlando Magic",
        "Philadelphia 76ers":      "Philadelphia 76ers",
        "Phoenix Suns":            "Phoenix Suns",
        "Portland Trail Blazers":  "Portland Trail Blazers",
        "Sacramento Kings":        "Sacramento Kings",
        "San Antonio Spurs":       "San Antonio Spurs",
        "Toronto Raptors":         "Toronto Raptors",
        "Utah Jazz":               "Utah Jazz",
        "Washington Wizards":      "Washington Wizards",
        # Short-name variants ESPN sometimes uses
        "Hawks":       "Atlanta Hawks",
        "Celtics":     "Boston Celtics",
        "Nets":        "Brooklyn Nets",
        "Hornets":     "Charlotte Hornets",
        "Bulls":       "Chicago Bulls",
        "Cavaliers":   "Cleveland Cavaliers",
        "Mavericks":   "Dallas Mavericks",
        "Nuggets":     "Denver Nuggets",
        "Pistons":     "Detroit Pistons",
        "Warriors":    "Golden State Warriors",
        "Rockets":     "Houston Rockets",
        "Pacers":      "Indiana Pacers",
        "Clippers":    "LA Clippers",
        "Lakers":      "LA Lakers",
        "Grizzlies":   "Memphis Grizzlies",
        "Heat":        "Miami Heat",
        "Bucks":       "Milwaukee Bucks",
        "Timberwolves":"Minnesota Timberwolves",
        "Pelicans":    "New Orleans Pelicans",
        "Knicks":      "New York Knicks",
        "Thunder":     "Oklahoma City Thunder",
        "Magic":       "Orlando Magic",
        "76ers":       "Philadelphia 76ers",
        "Suns":        "Phoenix Suns",
        "Trail Blazers":"Portland Trail Blazers",
        "Kings":       "Sacramento Kings",
        "Spurs":       "San Antonio Spurs",
        "Raptors":     "Toronto Raptors",
        "Jazz":        "Utah Jazz",
        "Wizards":     "Washington Wizards",
    }

    df['team_name'] = df['team_name'].replace(team_cleaner)
    df['opponent']  = df['opponent'].replace(team_cleaner)

    df['game_date'] = pd.to_datetime(df['game_date'])
    df = df.sort_values(by=['player_name', 'game_date']).reset_index(drop=True)

    # Tag each row with the player's CURRENT team (most recent game team)
    # This prevents traded players from appearing under their old team in dropdowns
    current_team = (
        df.sort_values('game_date')
          .groupby('player_name')['team_name']
          .last()
          .rename('current_team')
    )
    df = df.merge(current_team, on='player_name', how='left')

    return df


@st.cache_data(ttl=3600)
def build_team_database(df):
    """Calculates current Adjusted EWMA Ratings and Days Rest for all NBA teams."""
    if df.empty:
        return {}

    df['clean_opponent'] = df['opponent'].str.strip()

    team_games = df.groupby(['game_id', 'game_date', 'team_name', 'clean_opponent']).agg(
        team_pts=('points', 'sum'),
        team_fga=('fga',    'sum'),
        team_fta=('fta',    'sum'),
        team_tov=('tov',    'sum')
    ).reset_index()

    team_games['possessions'] = (
        team_games['team_fga'] + (0.44 * team_games['team_fta']) + team_games['team_tov']
    )
    team_games['raw_off_rtg'] = (team_games['team_pts'] / team_games['possessions']) * 100

    opp_stats = team_games[['game_id', 'team_name', 'team_pts', 'raw_off_rtg']].rename(
        columns={'team_name': 'clean_opponent', 'team_pts': 'opp_pts', 'raw_off_rtg': 'raw_def_rtg'}
    )
    team_games = pd.merge(team_games, opp_stats, on=['game_id', 'clean_opponent'], how='inner')
    team_games = team_games.sort_values(by=['team_name', 'game_date']).reset_index(drop=True)

    league_avg_rtg = team_games['raw_off_rtg'].mean()

    team_games['opp_rolling_off'] = team_games.groupby('clean_opponent')['raw_off_rtg'].transform(
        lambda x: x.ewm(span=5, adjust=False).mean().shift(1)
    ).fillna(league_avg_rtg)
    team_games['opp_rolling_def'] = team_games.groupby('clean_opponent')['raw_def_rtg'].transform(
        lambda x: x.ewm(span=5, adjust=False).mean().shift(1)
    ).fillna(league_avg_rtg)

    team_games['adj_off_rtg'] = team_games['raw_off_rtg'] + (league_avg_rtg - team_games['opp_rolling_def'])
    team_games['adj_def_rtg'] = team_games['raw_def_rtg'] + (league_avg_rtg - team_games['opp_rolling_off'])

    current_stats = {}
    for team, t_data in team_games.groupby('team_name'):
        ewma_adj_off = t_data['adj_off_rtg'].ewm(span=5, adjust=False).mean().iloc[-1]
        ewma_adj_def = t_data['adj_def_rtg'].ewm(span=5, adjust=False).mean().iloc[-1]
        ewma_pace    = t_data['possessions'].ewm(span=5, adjust=False).mean().iloc[-1]
        last_game_date = t_data['game_date'].iloc[-1]
        days_rest = min((datetime.now() - last_game_date).days, 7)
        current_stats[team] = {
            'adj_off_rtg': ewma_adj_off,
            'adj_def_rtg': ewma_adj_def,
            'ewma_pace':   ewma_pace,
            'days_rest':   days_rest
        }
    return current_stats


# ==========================================
# 2. PIPELINE: THE AI MODELS
# ==========================================
def _unpack(bundle):
    if isinstance(bundle, dict):
        return bundle['model'], bundle['features']
    return bundle, None

def _try_load(path):
    try:
        return _unpack(joblib.load(path))
    except FileNotFoundError:
        return None, None

@st.cache_resource
def load_models():
    R = ROOT_DIR
    def _trio(prefix):
        fl, fl_f = _try_load(os.path.join(R, f'{prefix}_floor_model.joblib'))
        md, md_f = _try_load(os.path.join(R, f'{prefix}_median_model.joblib'))
        ce, ce_f = _try_load(os.path.join(R, f'{prefix}_ceiling_model.joblib'))
        return fl, md, ce, fl_f
    pts    = _trio('fmr_plyr_n')
    reb    = _trio('fmr_plyr_n_reb')
    ast    = _trio('fmr_plyr_n_ast')
    stl    = _trio('fmr_plyr_n_stl')
    blk    = _trio('fmr_plyr_n_blk')
    threepm = _trio('fmr_plyr_n_3pm')
    team_model, team_features = _try_load(os.path.join(R, 'fmr_plyr_n_team_model.joblib'))
    return pts, reb, ast, stl, blk, threepm, team_model, team_features


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================
def calc_implied_prob(odds: int) -> float:
    if odds == 0: return 0.0
    if odds < 0:  return (abs(odds) / (abs(odds) + 100)) * 100
    return (100 / (odds + 100)) * 100

def get_opponent_defense(opponent_name, df):
    games = df[df['opponent'] == opponent_name]
    if games.empty:
        return 115.0   # NBA team average pts per game fallback
    return float(games.groupby('game_id')['points'].sum().tail(5).mean())

def get_opponent_defense_vs_position(opponent_name, position, df):
    if 'position' not in df.columns or pd.isna(position) or not position:
        return get_opponent_defense(opponent_name, df)
    games = df[(df['opponent'] == opponent_name) & (df['position'] == position)]
    if games.empty:
        return get_opponent_defense(opponent_name, df)
    return float(games.groupby('game_id')['points'].sum().tail(5).mean())

def get_live_features(p_data, opponent_name, df_full, manual_mins=None):
    p_data = p_data.sort_values('game_date').copy()
    p_data['game_date'] = pd.to_datetime(p_data['game_date'])
    p_data['ewma_pts']  = p_data['points'].ewm(span=5, adjust=False).mean()
    p_data['ewma_mins'] = p_data['minutes'].ewm(span=5, adjust=False).mean()
    p_data['ewma_fga']  = p_data['fga'].ewm(span=5, adjust=False).mean()

    last_game = p_data.iloc[-1]
    last_5    = p_data.tail(5)
    last_3    = p_data.tail(3)

    pts_std = last_5['points'].std()
    if pd.isna(pts_std): pts_std = 0.0

    if len(p_data) >= 2:
        days_rest = min(int((p_data.iloc[-1]['game_date'] - p_data.iloc[-2]['game_date']).days), 10)
    else:
        days_rest = 2  # NBA plays on back-to-backs — tighter default
    is_b2b = 1 if days_rest <= 1 else 0

    opp_games = df_full[
        (df_full['player_name'] == p_data.iloc[0]['player_name']) &
        (df_full['opponent']    == opponent_name)
    ]
    if not opp_games.empty and 'is_home' in opp_games.columns:
        is_home = int(opp_games.sort_values('game_date').iloc[-1]['is_home'])
    else:
        is_home = 1

    player_position = p_data.iloc[0]['position'] if 'position' in p_data.columns else None
    opp_def_rating  = get_opponent_defense_vs_position(opponent_name, player_position, df_full)

    pts_last_3  = float(last_3['points'].mean())
    mins_last_3 = max(float(last_3['minutes'].mean()), 1.0)
    pts_last_5  = float(last_5['points'].mean())
    mins_last_5 = max(float(last_5['minutes'].mean()), 1.0)
    fta_last_3  = float(last_3['fta'].mean()) if 'fta' in last_3.columns else 0.0
    tov_last_3  = float(last_3['tov'].mean()) if 'tov' in last_3.columns else 0.0
    fga_last_3  = float(last_3['fga'].mean()) if 'fga' in last_3.columns else 0.0
    usg_proxy    = (fga_last_3 + 0.44 * fta_last_3 + tov_last_3) / (mins_last_3 + 1.0)
    volume_proxy = usg_proxy * mins_last_3
    form_trend   = (pts_last_3 / mins_last_3) - (pts_last_5 / mins_last_5)
    season_avg_pts = float(p_data['points'].mean())

    has_reb = 'rebounds' in p_data.columns
    has_ast = 'assists'  in p_data.columns
    has_stl = 'steals'   in p_data.columns
    has_blk = 'blocks'   in p_data.columns
    has_3pm = 'threepm'  in p_data.columns
    ewma_reb       = float(p_data['rebounds'].ewm(span=5, adjust=False).mean().iloc[-1]) if has_reb else 0.0
    ewma_ast       = float(p_data['assists'].ewm(span=5, adjust=False).mean().iloc[-1])  if has_ast else 0.0
    ewma_stl       = float(p_data['steals'].ewm(span=5, adjust=False).mean().iloc[-1])   if has_stl else 0.0
    ewma_blk       = float(p_data['blocks'].ewm(span=5, adjust=False).mean().iloc[-1])   if has_blk else 0.0
    ewma_3pm       = float(p_data['threepm'].ewm(span=5, adjust=False).mean().iloc[-1])  if has_3pm else 0.0
    reb_std_last_5 = float(last_5['rebounds'].std()) if has_reb else 0.0
    ast_std_last_5 = float(last_5['assists'].std())  if has_ast else 0.0
    stl_std_last_5 = float(last_5['steals'].std())   if has_stl else 0.0
    blk_std_last_5 = float(last_5['blocks'].std())   if has_blk else 0.0
    threepm_std_last_5 = float(last_5['threepm'].std()) if has_3pm else 0.0
    if np.isnan(reb_std_last_5): reb_std_last_5 = 0.0
    if np.isnan(ast_std_last_5): ast_std_last_5 = 0.0
    if np.isnan(stl_std_last_5): stl_std_last_5 = 0.0
    if np.isnan(blk_std_last_5): blk_std_last_5 = 0.0
    if np.isnan(threepm_std_last_5): threepm_std_last_5 = 0.0
    season_avg_reb = float(p_data['rebounds'].mean()) if has_reb else 0.0
    season_avg_ast = float(p_data['assists'].mean())  if has_ast else 0.0
    season_avg_stl = float(p_data['steals'].mean())   if has_stl else 0.0
    season_avg_blk = float(p_data['blocks'].mean())   if has_blk else 0.0
    season_avg_3pm = float(p_data['threepm'].mean())  if has_3pm else 0.0

    ewma_mins = manual_mins if manual_mins is not None else float(last_game['ewma_mins'])

    # Opponent pace + pace-adjusted defensive efficiency (last 5 games)
    opp_games_all = df_full[df_full['team_name'] == opponent_name].copy() if opponent_name else pd.DataFrame()
    if not opp_games_all.empty:
        opp_team_games = opp_games_all.groupby('game_id').agg(
            fga=('fga', 'sum'), fta=('fta', 'sum'), tov=('tov', 'sum'), pts=('points', 'sum')
        ).sort_index().tail(5)
        opp_pace = float((opp_team_games['fga'] + 0.44 * opp_team_games['fta'] + opp_team_games['tov']).mean())
        # Pts allowed BY opponent = pts scored against opponent = look at games where opp was the opponent
        opp_as_def = df_full[df_full['opponent'] == opponent_name].groupby('game_id').agg(
            pts_scored=('points', 'sum'), fga=('fga', 'sum'), fta=('fta', 'sum'), tov=('tov', 'sum')
        ).tail(5)
        if not opp_as_def.empty:
            possessions = (opp_as_def['fga'] + 0.44 * opp_as_def['fta'] + opp_as_def['tov']).clip(lower=1)
            opp_adj_def_rtg = float((opp_as_def['pts_scored'] / possessions * 100).mean())
        else:
            opp_adj_def_rtg = 110.0
    else:
        opp_pace        = 100.0
        opp_adj_def_rtg = 110.0

    # Player-specific home/away splits
    home_games = p_data[p_data['is_home'] == 1] if 'is_home' in p_data.columns else pd.DataFrame()
    away_games = p_data[p_data['is_home'] == 0] if 'is_home' in p_data.columns else pd.DataFrame()
    season_pts = float(p_data['points'].mean())
    player_home_avg_pts = float(home_games['points'].mean()) if len(home_games) >= 3 else season_pts
    player_away_avg_pts = float(away_games['points'].mean()) if len(away_games) >= 3 else season_pts
    home_away_split     = player_home_avg_pts - player_away_avg_pts

    return {
        'ewma_pts':            float(last_game['ewma_pts']),
        'ewma_mins':           ewma_mins,
        'ewma_fga':            float(last_game['ewma_fga']),
        'ewma_reb':            ewma_reb,
        'ewma_ast':            ewma_ast,
        'ewma_stl':            ewma_stl,
        'ewma_blk':            ewma_blk,
        'ewma_3pm':            ewma_3pm,
        'is_home':             is_home,
        'is_b2b':              is_b2b,
        'pts_std_last_5':      pts_std,
        'reb_std_last_5':      reb_std_last_5,
        'ast_std_last_5':      ast_std_last_5,
        'stl_std_last_5':      stl_std_last_5,
        'blk_std_last_5':      blk_std_last_5,
        'threepm_std_last_5':  threepm_std_last_5,
        'days_rest':           days_rest,
        'opp_def_vs_position': opp_def_rating,
        'opp_adj_def_rtg':     opp_adj_def_rtg,
        'opp_pace':            opp_pace,
        'player_home_avg_pts': player_home_avg_pts,
        'player_away_avg_pts': player_away_avg_pts,
        'home_away_split':     home_away_split,
        'fta_last_3':          fta_last_3,
        'tov_last_3':          tov_last_3,
        'volume_proxy':        volume_proxy,
        'form_trend':          form_trend,
        'season_avg_pts':      season_avg_pts,
        'season_avg_reb':      season_avg_reb,
        'season_avg_ast':      season_avg_ast,
        'season_avg_stl':      season_avg_stl,
        'season_avg_blk':      season_avg_blk,
        'season_avg_3pm':      season_avg_3pm,
    }


# ==========================================
# 4. FRONT-END UI
# ==========================================
st.title("🏀 FMR PLYR: NBA Edge Engine")
st.markdown("Quantile Boosting & Net Rating Architecture — NBA Player Props & Game Spreads.")

_pts_models, _reb_models, _ast_models, _stl_models, _blk_models, _3pm_models, model_team, team_features = load_models()
model_low,     model_mid,     model_high,     player_features = _pts_models
model_reb_low, model_reb_mid, model_reb_high, reb_features    = _reb_models
model_ast_low, model_ast_mid, model_ast_high, ast_features    = _ast_models
model_stl_low, model_stl_mid, model_stl_high, stl_features    = _stl_models
model_blk_low, model_blk_mid, model_blk_high, blk_features    = _blk_models
model_3pm_low, model_3pm_mid, model_3pm_high, threepm_features = _3pm_models

df = load_db_data()

# ── Data freshness banner ─────────────────────────────────────────────────────
if not df.empty:
    last_date  = df['game_date'].max()
    today_et   = datetime.now(timezone.utc) - timedelta(hours=4)  # UTC→ET (EDT)
    days_stale = (today_et.date() - last_date.date()).days
    if days_stale == 0:
        st.success(f"Data current — last game: **{last_date.strftime('%b %d, %Y')}** (today)")
    elif days_stale == 1:
        st.warning(f"Data is 1 day old — last game: **{last_date.strftime('%b %d, %Y')}**. Run `python update_today.py` to refresh.")
    else:
        st.error(f"Data is **{days_stale} days stale** — last game: **{last_date.strftime('%b %d, %Y')}**. Run `python update_today.py` before betting.")

if df.empty:
    st.warning(
        "**No NBA data found.** Seed historical data first:\n\n"
        "```bash\npython seed_nba.py --days 180\n"
        "python3 predict_team.py --gender N\n"
        "python3 predict_matchup.py --gender N\n```"
    )
    st.stop()

current_team_stats = build_team_database(df)

master_tab1, master_tab2, master_tab3, master_tab4, master_tab5 = st.tabs([
    "🏀 Player Prop Sniper", "🏟️ Game Spread Predictor", "🎯 PrizePicks Slip",
    "📊 Bet Tracker", "📋 Tonight's Slate"
])

def _predict(model, features_obj, feat_list):
    if model is None:
        return None
    cols = feat_list if feat_list else list(features_obj.keys())
    row  = [features_obj.get(f, 0.0) for f in cols]
    return model.predict(pd.DataFrame([row], columns=cols))[0]

# ─────────────────────────────────────────────────────────────
# TAB 1: PLAYER PROPS
# ─────────────────────────────────────────────────────────────
with master_tab1:
    st.sidebar.header("NBA Player Target")
    # Use current_team so traded players appear under their current team only
    all_teams = sorted(df['current_team'].dropna().unique())
    selected_team   = st.sidebar.selectbox("Select Team",     all_teams, key="n_team")
    team_players    = sorted(df[df['current_team'] == selected_team]['player_name'].unique())
    selected_player = st.sidebar.selectbox("Select Player", ["Full Team"] + team_players, key="n_player")
    all_opponents   = sorted(df['opponent'].unique())
    selected_opp    = st.sidebar.selectbox("Select Opponent", all_opponents, key="n_opp")

    if model_low is None:
        st.info("Train NBA models: `python3 predict_team.py --gender N`")
    elif selected_player == "Full Team":
        st.markdown(f"### 🏀 {selected_team} — Roster Projections")
        rows = []
        for player in team_players:
            p_data = df[df['player_name'] == player]
            if len(p_data) < 5: continue
            try:
                feats = get_live_features(p_data, selected_opp, df)
                row   = {"Player": player, "Proj. Mins": round(feats['ewma_mins'], 1)}
                if model_low:
                    row["🧊 Pts Floor"]  = round(_predict(model_low,     feats, player_features), 1)
                    row["🎯 Pts Median"] = round(_predict(model_mid,     feats, player_features), 1)
                    row["🔥 Pts Ceil"]   = round(_predict(model_high,    feats, player_features), 1)
                if model_reb_mid:
                    row["🎯 Reb"]        = round(_predict(model_reb_mid, feats, reb_features),    1)
                if model_ast_mid:
                    row["🎯 Ast"]        = round(_predict(model_ast_mid, feats, ast_features),    1)
                if model_low and model_reb_mid and model_ast_mid:
                    row["🎯 PRA"] = round(
                        row.get("🎯 Pts Median", 0) + row.get("🎯 Reb", 0) + row.get("🎯 Ast", 0), 1)
                if 'steals'  in p_data.columns: row["STL (L5)"] = round(float(p_data.tail(5)['steals'].mean()),  1)
                if 'blocks'  in p_data.columns: row["BLK (L5)"] = round(float(p_data.tail(5)['blocks'].mean()),  1)
                if 'threepm' in p_data.columns: row["3PM (L5)"] = round(float(p_data.tail(5)['threepm'].mean()), 1)
                if feats.get('is_b2b'): row["B2B"] = "⚠️"
                rows.append(row)
            except Exception:
                continue
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        elif not any(len(df[df['player_name'] == p]) >= 5 for p in team_players):
            st.warning(f"Not enough historical data for {selected_team} — players need 5+ games. Check the Setup Log on the Home page.")
        else:
            st.warning("Models not yet trained. Run: `python3 predict_team.py --gender N`")
    else:
        # Injury check
        _inj = fetch_nba_injuries().get(selected_player, "")
        if _inj.lower() in ('out', 'doubtful'):
            st.error(f"🏥 **{selected_player} is {_inj}** — do not bet this player tonight.")
        elif _inj:
            st.warning(f"⚠️ **{selected_player} is {_inj}** — check latest news before betting.")

        p_data = df[df['player_name'] == selected_player]
        if len(p_data) < 5:
            st.error(f"Not enough data for {selected_player} (need 5+ games).")
        else:
            base_features = get_live_features(p_data, selected_opp, df)
            col_ov1, col_ov2, col_ov3 = st.columns(3)
            with col_ov1:
                new_mins = st.slider("Projected Mins", 0.0, 48.0, float(base_features['ewma_mins']), 0.1)
            with col_ov2:
                is_starter = st.checkbox("Confirmed Starter?", value=True)
            with col_ov3:
                key_teammate_out = st.checkbox("Key Teammate Out? (Usage Bump)")

            ff = get_live_features(p_data, selected_opp, df, manual_mins=new_mins)
            if key_teammate_out: ff['ewma_fga']  *= 1.15
            if not is_starter:   ff['ewma_mins'] *= 0.60

            pred_floor   = _predict(model_low,     ff, player_features)
            pred_median  = _predict(model_mid,     ff, player_features)
            pred_ceiling = _predict(model_high,    ff, player_features)
            reb_floor    = _predict(model_reb_low, ff, reb_features)
            reb_median   = _predict(model_reb_mid, ff, reb_features)
            reb_ceiling  = _predict(model_reb_high,ff, reb_features)
            ast_floor    = _predict(model_ast_low, ff, ast_features)
            ast_median   = _predict(model_ast_mid, ff, ast_features)
            ast_ceiling  = _predict(model_ast_high,ff, ast_features)

            # Calibration correction — subtract historical over/under-projection bias
            _bias_pts = get_calibration_bias('points',   'NBA')
            _bias_reb = get_calibration_bias('rebounds', 'NBA')
            _bias_ast = get_calibration_bias('assists',  'NBA')
            if pred_median  is not None and _bias_pts != 0.0: pred_median  = pred_median  - _bias_pts
            if reb_median   is not None and _bias_reb != 0.0: reb_median   = reb_median   - _bias_reb
            if ast_median   is not None and _bias_ast != 0.0: ast_median   = ast_median   - _bias_ast
            _calibration_active = any(b != 0.0 for b in [_bias_pts, _bias_reb, _bias_ast])

            # Calibration badge
            if _calibration_active:
                st.caption(
                    f"Calibration active — pts bias: {_bias_pts:+.2f} | "
                    f"reb bias: {_bias_reb:+.2f} | ast bias: {_bias_ast:+.2f} "
                    f"(from graded predictions)"
                )

            # Context alerts (B2B, opponent pace)
            if base_features.get('is_b2b'):
                st.warning(f"⚠️ **BACK-TO-BACK** — {selected_player} played yesterday. Mins and output typically dip 8-12% on B2Bs.")
            opp_pace_val = base_features.get('opp_pace', 100.0)
            if opp_pace_val > 105:
                st.info(f"🏃 **Fast-pace opponent** ({opp_pace_val:.0f} poss/g) — high possessions game; counting stats boosted.")
            elif opp_pace_val < 92:
                st.info(f"🐢 **Slow-pace opponent** ({opp_pace_val:.0f} poss/g) — low possessions game; counting stats suppressed.")

            if pred_median is not None and pred_median >= 40.0:
                st.success(f"🚨 {selected_player} is projected for a massive night.")

            st.markdown("#### 🏀 Points")
            m1, m2, m3 = st.columns(3)
            if pred_floor   is not None: m1.metric("🧊 Floor",   f"{pred_floor:.1f}")
            if pred_median  is not None: m2.metric("🎯 Median",  f"{pred_median:.1f}")
            if pred_ceiling is not None: m3.metric("🔥 Ceiling", f"{pred_ceiling:.1f}")

            if reb_median is not None:
                st.markdown("#### 🏀 Rebounds")
                r1, r2, r3 = st.columns(3)
                r1.metric("🧊 Floor",   f"{reb_floor:.1f}"   if reb_floor   is not None else "—")
                r2.metric("🎯 Median",  f"{reb_median:.1f}")
                r3.metric("🔥 Ceiling", f"{reb_ceiling:.1f}" if reb_ceiling is not None else "—")

            if ast_median is not None:
                st.markdown("#### 🏀 Assists")
                a1, a2, a3 = st.columns(3)
                a1.metric("🧊 Floor",   f"{ast_floor:.1f}"   if ast_floor   is not None else "—")
                a2.metric("🎯 Median",  f"{ast_median:.1f}")
                a3.metric("🔥 Ceiling", f"{ast_ceiling:.1f}" if ast_ceiling is not None else "—")

            stl_floor   = _predict(model_stl_low,  ff, stl_features)
            stl_median  = _predict(model_stl_mid,  ff, stl_features)
            stl_ceiling = _predict(model_stl_high, ff, stl_features)
            blk_floor   = _predict(model_blk_low,  ff, blk_features)
            blk_median  = _predict(model_blk_mid,  ff, blk_features)
            blk_ceiling = _predict(model_blk_high, ff, blk_features)
            pm3_floor   = _predict(model_3pm_low,  ff, threepm_features)
            pm3_median  = _predict(model_3pm_mid,  ff, threepm_features)
            pm3_ceiling = _predict(model_3pm_high, ff, threepm_features)

            # GBR quantile models clip sparse stats (STL/BLK/3PM) to 0 at low quantiles.
            # Apply a minutes-weighted season-average floor so medians are never 0
            # for players with significant minutes. Floor = 40% of season average.
            _proj_mins = ff.get('ewma_mins', 0.0)
            if _proj_mins >= 15:
                _stl_floor_min = ff.get('season_avg_stl', 0.0) * 0.40
                _blk_floor_min = ff.get('season_avg_blk', 0.0) * 0.40
                _3pm_floor_min = ff.get('season_avg_3pm', 0.0) * 0.40
                if stl_median  is not None: stl_median  = max(stl_median,  _stl_floor_min)
                if stl_floor   is not None: stl_floor   = max(stl_floor,   _stl_floor_min * 0.5)
                if blk_median  is not None: blk_median  = max(blk_median,  _blk_floor_min)
                if blk_floor   is not None: blk_floor   = max(blk_floor,   _blk_floor_min * 0.5)
                if pm3_median  is not None: pm3_median  = max(pm3_median,  _3pm_floor_min)
                if pm3_floor   is not None: pm3_floor   = max(pm3_floor,   _3pm_floor_min * 0.5)

            # Apply calibration to STL/BLK/3PM medians as well
            _bias_stl = get_calibration_bias('steals',  'NBA')
            _bias_blk = get_calibration_bias('blocks',  'NBA')
            _bias_3pm = get_calibration_bias('threepm', 'NBA')
            if stl_median is not None and _bias_stl != 0.0: stl_median = max(0.0, stl_median - _bias_stl)
            if blk_median is not None and _bias_blk != 0.0: blk_median = max(0.0, blk_median - _bias_blk)
            if pm3_median is not None and _bias_3pm != 0.0: pm3_median = max(0.0, pm3_median - _bias_3pm)

            if model_stl_mid is not None:
                st.markdown("#### Steals")
                s1, s2, s3 = st.columns(3)
                s1.metric("Floor",   f"{stl_floor:.1f}"   if stl_floor   is not None else "—")
                s2.metric("Median",  f"{stl_median:.1f}")
                s3.metric("Ceiling", f"{stl_ceiling:.1f}" if stl_ceiling is not None else "—")

            if model_blk_mid is not None:
                st.markdown("#### Blocks")
                b1, b2, b3 = st.columns(3)
                b1.metric("Floor",   f"{blk_floor:.1f}"   if blk_floor   is not None else "—")
                b2.metric("Median",  f"{blk_median:.1f}")
                b3.metric("Ceiling", f"{blk_ceiling:.1f}" if blk_ceiling is not None else "—")

            if model_3pm_mid is not None:
                st.markdown("#### 3-Pointers Made")
                t1, t2, t3 = st.columns(3)
                t1.metric("Floor",   f"{pm3_floor:.1f}"   if pm3_floor   is not None else "—")
                t2.metric("Median",  f"{pm3_median:.1f}")
                t3.metric("Ceiling", f"{pm3_ceiling:.1f}" if pm3_ceiling is not None else "—")

            # ── Feature 1: Recent Game Log ──────────────────────────────────
            with st.expander("📅 Last 10 Game Log", expanded=False):
                log_cols = ['game_date', 'opponent', 'points', 'rebounds', 'assists', 'steals', 'blocks', 'threepm', 'minutes']
                avail_log_cols = [c for c in log_cols if c in p_data.columns]
                game_log = p_data.sort_values('game_date').tail(10)[avail_log_cols].copy()
                game_log['game_date'] = game_log['game_date'].dt.strftime('%Y-%m-%d')
                game_log = game_log.rename(columns={
                    'game_date': 'Date', 'opponent': 'Opponent',
                    'points': 'PTS', 'rebounds': 'REB', 'assists': 'AST',
                    'steals': 'STL', 'blocks': 'BLK', 'threepm': '3PM', 'minutes': 'MIN'
                })
                # Color rows: green = PTS beat pred_median, red = missed
                def _style_game_log(row):
                    pts_val = row.get('PTS', None)
                    if pts_val is None or pred_median is None:
                        return [''] * len(row)
                    color = 'background-color: #1a4a1a; color: #7fff7f' if pts_val >= pred_median \
                            else 'background-color: #4a1a1a; color: #ff7f7f'
                    return [color] * len(row)
                st.dataframe(
                    game_log.style.apply(_style_game_log, axis=1),
                    use_container_width=True,
                    hide_index=True
                )
                if pred_median is not None:
                    st.caption(f"Row color vs projected median of {pred_median:.1f} pts — "
                               "green = beat it, red = missed.")

            # ── Track Prediction ───────────────────────────────────────────
            st.markdown("---")
            with st.expander("📌 Track This Prediction (auto-grades after game)", expanded=False):
                tr1, tr2 = st.columns(2)
                track_stat = tr1.selectbox("Stat to track", ["points","rebounds","assists","steals","blocks","threepm"], key="trk_stat_n")
                track_line = tr2.number_input("Prop line", value=20.5, step=0.5, key="trk_line_n")
                stat_pred_map = {
                    "points": (pred_median, pred_floor, pred_ceiling),
                    "rebounds": (reb_median, reb_floor, reb_ceiling),
                    "assists": (ast_median, ast_floor, ast_ceiling),
                    "steals": (stl_median, stl_floor, stl_ceiling),
                    "blocks": (blk_median, blk_floor, blk_ceiling),
                    "threepm": (pm3_median, pm3_floor, pm3_ceiling),
                }
                t_med, t_fl, t_ce = stat_pred_map.get(track_stat, (None, None, None))
                if t_med is not None:
                    st.caption(f"Model median: **{t_med:.1f}** | Edge vs line: **{t_med - track_line:+.1f}**")
                if st.button("Save Prediction", key="trk_save_n"):
                    if t_med is None:
                        st.warning("No model prediction available for that stat.")
                    else:
                        pid = save_prediction(
                            sport="NBA", player=selected_player,
                            team=selected_team, opponent=selected_opp,
                            stat=track_stat, line=track_line,
                            pred_floor=t_fl, pred_median=t_med, pred_ceiling=t_ce,
                        )
                        st.success(f"Tracked — will auto-grade after tonight's game. (ID: {pid[:8]})")

            st.subheader("⚖️ The Edge Calculator")

            def _edge_ui(med, fl, ce, default_line, key):
                t_books, t_dfs = st.tabs(["Traditional Sportsbooks (+EV)", "DFS / Pick'em Apps"])
                with t_books:
                    ev1, ev2, ev3 = st.columns(3)
                    with ev1: sb_line = st.number_input("Sportsbook Line", value=default_line, step=0.5, key=f"sb_line_{key}")
                    with ev2: sb_odds = st.number_input("American Odds",   value=-110,         step=5,   key=f"sb_odds_{key}")
                    implied = calc_implied_prob(sb_odds)
                    edge_sb = med - sb_line
                    with ev3: st.metric("Implied Probability", f"{implied:.1f}%")
                    if edge_sb > 1.5:    st.success(f"🔥 +EV OVER: AI projects {edge_sb:+.1f} ABOVE line.")
                    elif edge_sb < -1.5: st.success(f"🧊 +EV UNDER: AI projects {abs(edge_sb):.1f} BELOW line.")
                    else:                st.warning("⚠️ NO EDGE: Projection is too close to the line.")

                    # ── Feature 2: Kelly Fraction / Bet Sizing ──────────────────
                    st.markdown("##### 💰 Bet Sizing — Kelly Criterion")
                    kc1, kc2 = st.columns(2)
                    with kc1:
                        bankroll = st.number_input(
                            "Bankroll ($)", min_value=0.0, value=1000.0, step=50.0,
                            key=f"bankroll_{key}"
                        )
                    # Convert American odds to decimal, compute Kelly
                    if sb_odds < 0:
                        decimal_odds = 1 + (100 / abs(sb_odds))
                    else:
                        decimal_odds = 1 + (sb_odds / 100)
                    b = decimal_odds - 1  # net profit per $1 staked
                    spread_val = max(ce - fl, 0.1) if (ce is not None and fl is not None) else 5.0
                    raw_p = edge_sb / (spread_val * 1.5)
                    p_win = max(0.45, min(0.85, 0.5 + raw_p))
                    kelly_full = (p_win * (b + 1) - 1) / b if b > 0 else 0.0
                    kelly_full = max(0.0, kelly_full)
                    kelly_half = kelly_full / 2
                    full_dollar  = bankroll * kelly_full
                    half_dollar  = bankroll * kelly_half
                    with kc2:
                        st.metric("Full Kelly %", f"{kelly_full * 100:.1f}%")
                    kd1, kd2 = st.columns(2)
                    kd1.metric("Half Kelly % (Recommended)", f"{kelly_half * 100:.1f}%")
                    kd2.metric("Half Kelly $ Bet", f"${half_dollar:.2f}")
                    if kelly_half > 0:
                        st.info(
                            f"Bet **${half_dollar:.2f}** (half Kelly) of your ${bankroll:,.0f} bankroll. "
                            f"Full Kelly would be ${full_dollar:.2f} — half is standard to reduce variance."
                        )
                    else:
                        st.warning("Kelly says: no edge large enough to justify a bet at this line/odds.")

                with t_dfs:
                    d1, d2 = st.columns(2)
                    with d1: dfs_line = st.number_input("Pick'em App Line", value=default_line, step=0.5, key=f"dfs_line_{key}")
                    edge_dfs = med - dfs_line
                    with d2:
                        if edge_dfs > 1.5:    st.success(f"📈 PLAY MORE: +{edge_dfs:.1f} pts. (Ceil: {ce:.1f})")
                        elif edge_dfs < -1.5: st.success(f"📉 PLAY LESS: -{abs(edge_dfs):.1f} pts. (Floor: {fl:.1f})")
                        else:                 st.warning("⚠️ STAY AWAY: Line is perfectly set.")

                # ── Alt Line Scanner ──────────────────────────────────────────────
                with st.expander("🔍 Alt Line Scanner — find your break-even line"):
                    scan_min = st.number_input("Scan from", value=max(0.5, default_line - 8.0), step=0.5, key=f"scan_min_{key}")
                    scan_max = st.number_input("Scan to",   value=default_line + 8.0,            step=0.5, key=f"scan_max_{key}")
                    lines_to_scan = np.arange(scan_min, scan_max + 0.5, 0.5)
                    scan_rows = []
                    for alt_line in lines_to_scan:
                        alt_edge = med - alt_line
                        alt_spread = max(ce - fl, 0.1) if (ce is not None and fl is not None) else 5.0
                        if alt_edge > 0:
                            denom = max((ce - alt_line) if ce is not None else alt_spread, 0.1)
                            alt_conf = int(min(95, max(5, 50 + 45 * alt_edge / denom)))
                            alt_signal = "OVER" if alt_edge > 1.5 else "LEAN OVER"
                        elif alt_edge < 0:
                            denom = max((alt_line - fl) if fl is not None else alt_spread, 0.1)
                            alt_conf = int(min(95, max(5, 50 + 45 * abs(alt_edge) / denom)))
                            alt_signal = "UNDER" if alt_edge < -1.5 else "LEAN UNDER"
                        else:
                            alt_conf, alt_signal = 50, "PASS"
                        scan_rows.append({'Line': alt_line, 'Edge': f"{alt_edge:+.1f}", 'Signal': alt_signal, 'Conf %': alt_conf})
                    st.dataframe(pd.DataFrame(scan_rows), use_container_width=True, hide_index=True)

            prop_tab_pts, prop_tab_reb, prop_tab_ast, prop_tab_stl, prop_tab_blk, prop_tab_3pm = st.tabs(
                ["Points", "Rebounds", "Assists", "Steals", "Blocks", "3PM"]
            )
            with prop_tab_pts:
                if pred_median is not None: _edge_ui(pred_median, pred_floor, pred_ceiling, 20.5, "n_pts")
                else: st.info("Train points model: `python3 predict_team.py --gender N`")
            with prop_tab_reb:
                if reb_median is not None: _edge_ui(reb_median, reb_floor, reb_ceiling, 5.5, "n_reb")
                else: st.info("Train rebounds model: `python3 predict_team.py --stat rebounds --gender N`")
            with prop_tab_ast:
                if ast_median is not None: _edge_ui(ast_median, ast_floor, ast_ceiling, 4.5, "n_ast")
                else: st.info("Train assists model: `python3 predict_team.py --stat assists --gender N`")
            with prop_tab_stl:
                if stl_median is not None: _edge_ui(stl_median, stl_floor, stl_ceiling, 1.5, "n_stl")
                else: st.info("Train steals model: `python3 predict_team.py --stat steals --gender N`")
            with prop_tab_blk:
                if blk_median is not None: _edge_ui(blk_median, blk_floor, blk_ceiling, 0.5, "n_blk")
                else: st.info("Train blocks model: `python3 predict_team.py --stat blocks --gender N`")
            with prop_tab_3pm:
                if pm3_median is not None: _edge_ui(pm3_median, pm3_floor, pm3_ceiling, 2.5, "n_3pm")
                else: st.info("Train 3PM model: `python3 predict_team.py --stat threepm --gender N`")

# ─────────────────────────────────────────────────────────────
# TAB 2: GAME SPREAD PREDICTOR
# ─────────────────────────────────────────────────────────────
with master_tab2:
    st.markdown("### 🏟️ Machine Learning Spread Predictor")
    st.write("Using True Net Rating and Pace to simulate tonight's NBA point differential.")

    if model_team is None:
        st.info("Train the NBA team model: `python3 predict_matchup.py --gender N`")
    elif not current_team_stats:
        st.warning("Not enough team data to build ratings yet.")
    else:
        all_teams_spread = sorted(current_team_stats.keys())
        col_g1, col_g2 = st.columns(2)
        with col_g1: away_team = st.selectbox("Away Team", all_teams_spread, key="g_away_n")
        with col_g2: home_team = st.selectbox("Home Team", all_teams_spread, index=min(1, len(all_teams_spread) - 1), key="g_home_n")

        if st.button("Simulate Matchup", key="sim_n"):
            if away_team not in current_team_stats or home_team not in current_team_stats:
                st.error("Missing Net Rating data for one of these teams.")
            elif away_team == home_team:
                st.warning("Please select two different teams.")
            else:
                home_s = current_team_stats[home_team]
                away_s = current_team_stats[away_team]
                off_diff = home_s['adj_off_rtg'] - away_s['adj_off_rtg']
                def_diff = away_s['adj_def_rtg'] - home_s['adj_def_rtg']
                raw_feat = {
                    'net_rtg_diff':      off_diff + def_diff,
                    'off_rtg_diff':      off_diff,
                    'def_rtg_diff':      def_diff,
                    'pace_diff':         home_s['ewma_pace']  - away_s['ewma_pace'],
                    'rest_diff':         home_s['days_rest']  - away_s['days_rest'],
                    'ewma_adj_off':      home_s['adj_off_rtg'],
                    'ewma_adj_def':      home_s['adj_def_rtg'],
                    'away_ewma_adj_off': away_s['adj_off_rtg'],
                    'away_ewma_adj_def': away_s['adj_def_rtg'],
                }
                feat_order = team_features or [
                    'net_rtg_diff','off_rtg_diff','def_rtg_diff','pace_diff','rest_diff',
                    'ewma_adj_off','ewma_adj_def','away_ewma_adj_off','away_ewma_adj_def',
                ]
                avail = [f for f in feat_order if f in raw_feat]
                margin = model_team.predict(pd.DataFrame([[raw_feat[f] for f in avail]], columns=avail))[0]

                st.markdown("---")
                if margin > 0:
                    st.success(f"🔥 **AI PROJECTION: {home_team} wins by {margin:.1f} points.**")
                else:
                    st.info(f"🧊 **AI PROJECTION: {away_team} wins by {abs(margin):.1f} points.**")

                st.markdown("#### 📊 Under the Hood (Adjusted EWMA Ratings)")
                t1, t2, t3 = st.columns(3)
                t1.metric(f"{home_team} Adj Offense", f"{home_s['adj_off_rtg']:.1f}",
                          delta=f"{home_s['adj_off_rtg'] - away_s['adj_def_rtg']:.1f} Edge")
                t2.metric(f"{away_team} Adj Offense", f"{away_s['adj_off_rtg']:.1f}",
                          delta=f"{away_s['adj_off_rtg'] - home_s['adj_def_rtg']:.1f} Edge")
                t3.metric("Projected Pace", f"{(home_s['ewma_pace'] + away_s['ewma_pace']) / 2:.1f}")

                # ── Feature 3: Totals (O/U) Predictor ───────────────────────
                st.markdown("---")
                st.markdown("#### 🔢 Game Total Predictor (Over / Under)")
                proj_pace = (home_s['ewma_pace'] + away_s['ewma_pace']) / 2
                projected_total = (
                    (home_s['adj_off_rtg'] + away_s['adj_off_rtg']) / 2
                    * (proj_pace / 100)
                    * 2
                )
                ou1, ou2 = st.columns(2)
                ou1.metric("AI Projected Total", f"{projected_total:.1f} pts")
                with ou2:
                    ou_line = st.number_input(
                        "Current O/U Line", min_value=150.0, max_value=280.0,
                        value=225.0, step=0.5, key="ou_line_n"
                    )
                ou_edge = projected_total - ou_line
                if ou_edge > 3.0:
                    st.success(f"🔥 OVER SIGNAL: AI projects {projected_total:.1f} — **{ou_edge:+.1f} above the line.**")
                elif ou_edge < -3.0:
                    st.success(f"🧊 UNDER SIGNAL: AI projects {projected_total:.1f} — **{abs(ou_edge):.1f} below the line.**")
                else:
                    st.warning(f"⚠️ PASS: Projected total ({projected_total:.1f}) too close to line ({ou_line}) — no clear edge.")

# ─────────────────────────────────────────────────────────────
# TAB 3: PRIZEPICKS SLIP BUILDER
# ─────────────────────────────────────────────────────────────
with master_tab3:
    st.markdown("### 🎯 PrizePicks Slip Builder")
    st.caption("Add up to 6 picks. Enter the PrizePicks line — the AI tells you OVER, UNDER, or STAY AWAY.")

    if 'nba_pp_picks' not in st.session_state:
        st.session_state.nba_pp_picks = [{}]

    b1, b2, _ = st.columns([1, 1, 5])
    with b1:
        if st.button("➕ Add Pick", key="nba_add", disabled=len(st.session_state.nba_pp_picks) >= 6):
            st.session_state.nba_pp_picks.append({})
            st.rerun()
    with b2:
        if st.button("🗑️ Clear Slip", key="nba_clear"):
            st.session_state.nba_pp_picks = [{}]
            st.rerun()

    all_players_pp   = [""] + sorted(df['player_name'].unique())
    all_opponents_pp = ["(Any / Unknown)"] + sorted(df['opponent'].unique())
    _STAT_MODELS = {
        'PTS': (model_low,     model_mid,     model_high,     player_features),
        'REB': (model_reb_low, model_reb_mid, model_reb_high, reb_features),
        'AST': (model_ast_low, model_ast_mid, model_ast_high, ast_features),
        'STL': (model_stl_low, model_stl_mid, model_stl_high, stl_features),
        'BLK': (model_blk_low, model_blk_mid, model_blk_high, blk_features),
        '3PM': (model_3pm_low, model_3pm_mid, model_3pm_high, threepm_features),
    }
    _DEFAULTS = {
        'PTS': 20.5, 'REB': 5.5, 'AST': 4.5,
        'STL': 1.5,  'BLK': 0.5, '3PM': 2.5,
        'PRA': 35.5, 'PR': 26.5, 'PA': 24.5, 'RA': 9.5,
    }

    slip_results = []
    to_delete    = None

    for idx in range(len(st.session_state.nba_pp_picks)):
        st.markdown("---")
        hdr_col, del_col = st.columns([11, 1])
        with hdr_col: st.markdown(f"**Pick {idx + 1}**")
        with del_col:
            if st.button("✕", key=f"nba_del_{idx}"):
                to_delete = idx

        c1, c2, c3, c4 = st.columns([3, 1, 1, 2])
        with c1: player  = st.selectbox("Player", all_players_pp, key=f"nba_p_{idx}")
        with c2: stat    = st.selectbox("Stat", ["PTS", "REB", "AST", "STL", "BLK", "3PM", "PRA", "PR", "PA", "RA"], key=f"nba_s_{idx}")
        with c3: line    = st.number_input("PP Line", value=_DEFAULTS[stat], step=0.5, key=f"nba_l_{idx}")
        with c4:
            opp_sel  = st.selectbox("Opponent (opt)", all_opponents_pp, key=f"nba_o_{idx}")
            opponent = "" if opp_sel == "(Any / Unknown)" else opp_sel

        if not player:
            st.caption("← Select a player to see the edge.")
            continue

        p_data = df[df['player_name'] == player]
        if len(p_data) < 5:
            st.warning(f"⚠️ {player}: fewer than 5 games in database.")
            continue

        # Combo stat: sum individual model projections
        _COMBO_MAP = {
            'PRA': ['PTS', 'REB', 'AST'],
            'PR':  ['PTS', 'REB'],
            'PA':  ['PTS', 'AST'],
            'RA':  ['REB', 'AST'],
        }
        is_combo = stat in _COMBO_MAP

        if is_combo:
            combo_parts = _COMBO_MAP[stat]
            missing_models = [s for s in combo_parts if _STAT_MODELS.get(s, (None,))[1] is None]
            if missing_models:
                st.info(f"Combo {stat} requires models for: {', '.join(missing_models)}. Run `predict_team.py --gender N`")
                continue
        else:
            if stat not in _STAT_MODELS:
                st.warning(f"Unknown stat: {stat}")
                continue
            m_low, m_mid, m_high, feat_list = _STAT_MODELS[stat]
            if m_mid is None:
                st.info(f"No {stat} model. Run: `python3 predict_team.py --stat {stat.lower()} --gender N`")
                continue

        try:
            feats = get_live_features(p_data, opponent, df)

            if is_combo:
                proj_floor  = sum(_predict(_STAT_MODELS[s][0], feats, _STAT_MODELS[s][3]) or 0 for s in _COMBO_MAP[stat])
                proj_median = sum(_predict(_STAT_MODELS[s][1], feats, _STAT_MODELS[s][3]) or 0 for s in _COMBO_MAP[stat])
                proj_ceil   = sum(_predict(_STAT_MODELS[s][2], feats, _STAT_MODELS[s][3]) or 0 for s in _COMBO_MAP[stat])
            else:
                proj_floor  = _predict(m_low,  feats, feat_list)
                proj_median = _predict(m_mid,  feats, feat_list)
                proj_ceil   = _predict(m_high, feats, feat_list)

            edge        = proj_median - line
            spread      = max(proj_ceil - proj_floor, 0.1)

            if proj_floor > line:              signal, color = "🔥 STRONG OVER",  "success"
            elif edge > 1.5:                   signal, color = "📈 OVER",          "success"
            elif proj_ceil < line:             signal, color = "🧊 STRONG UNDER",  "success"
            elif edge < -1.5:                  signal, color = "📉 UNDER",         "success"
            elif edge > 0:                     signal, color = "⚠️ LEAN OVER",     "warning"
            elif edge < 0:                     signal, color = "⚠️ LEAN UNDER",    "warning"
            else:                              signal, color = "🚫 STAY AWAY",     "warning"

            # Calibrated confidence: fraction of the floor-ceiling range cleared by the edge.
            # A projection exactly at the floor/ceiling boundary = ~85/15 split → high conf.
            # A projection at the median = 50% by construction. Clamp to [5, 95].
            if edge > 0:
                # Over bet: how far above line relative to ceiling-line range
                conf_pct = int(min(95, max(5, 50 + 45 * edge / max(proj_ceil - line, 0.1))))
            else:
                # Under bet: how far below line relative to line-floor range
                conf_pct = int(min(95, max(5, 50 + 45 * abs(edge) / max(line - proj_floor, 0.1))))
            conf_bar = "█" * (conf_pct // 10) + "░" * (10 - conf_pct // 10)

            r1, r2, r3, r4 = st.columns(4)
            r1.metric(f"🎯 {stat} Proj", f"{proj_median:.1f}")
            r2.metric("🧊 Floor",        f"{proj_floor:.1f}")
            r3.metric("🔥 Ceiling",      f"{proj_ceil:.1f}")
            r4.metric("Edge vs Line",    f"{edge:+.1f}")

            msg = f"{signal} &nbsp;·&nbsp; **{player}** {stat} {line} &nbsp;|&nbsp; Proj **{proj_median:.1f}** ({edge:+.1f}) &nbsp;|&nbsp; `{conf_bar}` {conf_pct}%"
            if color == "success": st.success(msg)
            else:                  st.warning(msg)

            slip_results.append({
                'Player':     player, 'Stat': stat, 'PP Line': line,
                'Projection': round(proj_median, 1), 'Floor': round(proj_floor, 1),
                'Ceiling':    round(proj_ceil, 1),   'Edge': f"{edge:+.1f}",
                'Signal':     signal,                'Confidence': f"{conf_bar} {conf_pct}%",
            })
        except Exception as e:
            st.error(f"Error projecting {player}: {e}")

    if to_delete is not None:
        st.session_state.nba_pp_picks.pop(to_delete)
        st.rerun()

    if len(slip_results) >= 2:
        st.markdown("---")
        st.markdown("### 📋 Full Slip Summary")
        st.dataframe(pd.DataFrame(slip_results), use_container_width=True, hide_index=True)
        strong  = [r for r in slip_results if "STRONG" in r['Signal']]
        avoid   = [r for r in slip_results if "STAY AWAY" in r['Signal'] or "LEAN" in r['Signal']]
        if strong:
            st.success("🔒 **Lock picks:** " + " · ".join(
                f"{r['Player']} {r['Stat']} {'OVER' if '+' in r['Edge'] else 'UNDER'} {r['PP Line']}"
                for r in strong))
        if avoid:
            st.warning("⚠️ **Consider removing:** " + " · ".join(
                f"{r['Player']} {r['Stat']}" for r in avoid))

        # ── Feature 4: Correlation Warning ──────────────────────────────
        st.markdown("---")
        st.markdown("#### 🔗 Correlation Risk Analysis")
        # Map each picked player to their team
        player_teams: dict[str, str] = {}
        for r in slip_results:
            plyr = r['Player']
            team_rows = df[df['player_name'] == plyr]['team_name']
            if not team_rows.empty:
                player_teams[plyr] = team_rows.iloc[-1]

        from collections import defaultdict
        team_to_players: dict[str, list[str]] = defaultdict(list)
        for plyr, team in player_teams.items():
            team_to_players[team].append(plyr)

        correlation_found = False
        for team, players_on_team in team_to_players.items():
            if len(players_on_team) >= 2:
                correlation_found = True
                names_str = " and ".join(players_on_team)
                st.warning(
                    f"⚠️ CORRELATION RISK: {names_str} are teammates ({team}) — "
                    "single-game variance amplifies your exposure. A bad shooting night or blowout "
                    "affects all correlated picks simultaneously."
                )
        if not correlation_found:
            st.success("✅ No teammate correlation detected — picks are from different teams.")

# ─────────────────────────────────────────────────────────────
# TAB 4: BET TRACKER (persistent via SQLite)
# ─────────────────────────────────────────────────────────────
with master_tab4:
    st.markdown("### Bet Tracker — Persistent Bankroll Management")
    st.caption(
        "Log every bet. P&L, ROI, CLV, and units are calculated automatically. "
        "Data persists across sessions in the database."
    )

    # ── Log a new bet ────────────────────────────────────────────────────
    with st.expander("Log New Bet", expanded=True):
        bc1, bc2, bc3 = st.columns(3)
        with bc1:
            bt_player = st.text_input("Player / Game", placeholder="e.g. LeBron James", key="bt_player")
            bt_stat   = st.selectbox("Stat / Market", ["PTS", "REB", "AST", "STL", "BLK", "3PM", "Spread", "Total", "Other"], key="bt_stat")
        with bc2:
            bt_line  = st.number_input("Line",  value=20.5, step=0.5, key="bt_line")
            bt_side  = st.radio("Side", ["OVER", "UNDER"], horizontal=True, key="bt_side")
        with bc3:
            bt_odds  = st.number_input("American Odds", value=-110, step=5, key="bt_odds")
            bt_stake = st.number_input("Stake ($)", min_value=0.01, value=10.0, step=1.0, key="bt_stake")

        bt_result = st.radio(
            "Result", ["Pending", "Win", "Loss", "Push"],
            horizontal=True, key="bt_result"
        )

        # Closing line — shown for all bets; CLV is only meaningful when result is known
        bt_closing = st.number_input(
            "Closing Line (optional — for CLV tracking)", value=bt_line, step=0.5, key="bt_closing"
        )

        if st.button("Log Bet", key="bt_log"):
            if not bt_player.strip():
                st.error("Enter a player or game name before logging.")
            else:
                if bt_result == "Win":
                    pnl = bt_stake * (100 / abs(bt_odds)) if bt_odds < 0 else bt_stake * (bt_odds / 100)
                elif bt_result == "Loss":
                    pnl = -bt_stake
                else:
                    pnl = 0.0

                # CLV: positive = you got a better number than the closing line (good process)
                if bt_closing != bt_line:
                    clv = (bt_closing - bt_line) if bt_side == "OVER" else (bt_line - bt_closing)
                else:
                    clv = None

                save_bet({
                    'bet_id':       str(uuid.uuid4()),
                    'logged_at':    datetime.now().strftime('%Y-%m-%d %H:%M'),
                    'sport':        'NBA',
                    'player':       bt_player.strip(),
                    'stat':         bt_stat,
                    'line':         bt_line,
                    'side':         bt_side,
                    'odds':         bt_odds,
                    'stake':        bt_stake,
                    'result':       bt_result,
                    'pnl':          round(pnl, 2),
                    'closing_line': bt_closing if bt_closing != bt_line else None,
                    'clv':          clv,
                })
                st.success(f"Bet logged: {bt_player.strip()} {bt_stat} {bt_side} {bt_line} — Result: {bt_result}")
                st.rerun()

    # ── Update existing bet ───────────────────────────────────────────────
    log_df = load_bet_log()
    pending_df = log_df[log_df['result'] == 'Pending'] if not log_df.empty else pd.DataFrame()
    if not pending_df.empty:
        with st.expander("Update Pending Bet Result", expanded=False):
            pending_ids = pending_df['bet_id'].tolist()
            pending_labels = [
                f"{r['player']} {r['stat']} {r['side']} {r['line']} ({r['logged_at']})"
                for _, r in pending_df.iterrows()
            ]
            sel_label = st.selectbox("Select pending bet", pending_labels, key="upd_sel")
            sel_idx   = pending_labels.index(sel_label)
            sel_id    = pending_ids[sel_idx]
            sel_row   = pending_df.iloc[sel_idx]

            upd_result  = st.radio("New Result", ["Win", "Loss", "Push"], horizontal=True, key="upd_result")
            upd_closing = st.number_input("Closing Line", value=float(sel_row['line']), step=0.5, key="upd_closing")

            if st.button("Update Bet", key="upd_submit"):
                stake = float(sel_row['stake'])
                odds  = int(sel_row['odds'])
                if upd_result == "Win":
                    upd_pnl = stake * (100 / abs(odds)) if odds < 0 else stake * (odds / 100)
                elif upd_result == "Loss":
                    upd_pnl = -stake
                else:
                    upd_pnl = 0.0
                side = sel_row['side']
                orig_line = float(sel_row['line'])
                upd_clv = (upd_closing - orig_line) if side == "OVER" else (orig_line - upd_closing)
                update_bet_result(sel_id, upd_result, round(upd_pnl, 2), upd_closing, round(upd_clv, 2))
                st.success(f"Bet updated: {upd_result}, P&L ${upd_pnl:+.2f}, CLV {upd_clv:+.2f}")
                st.rerun()

    # ── Running log table ────────────────────────────────────────────────
    log_df = load_bet_log()
    if log_df.empty:
        st.info("No bets logged yet. Use the form above to start tracking.")
    else:
        display_cols = ['logged_at', 'player', 'stat', 'line', 'side', 'odds', 'stake', 'result', 'pnl', 'closing_line', 'clv']
        avail_cols = [c for c in display_cols if c in log_df.columns]
        display_df = log_df[avail_cols].rename(columns={
            'logged_at': 'Date', 'player': 'Player', 'stat': 'Stat',
            'line': 'Line', 'side': 'Side', 'odds': 'Odds', 'stake': 'Stake',
            'result': 'Result', 'pnl': 'P&L', 'closing_line': 'Closing Line', 'clv': 'CLV',
        })

        def _pnl_color(val):
            if pd.isna(val): return 'color: #aaaaaa'
            if val > 0:  return 'color: #7fff7f'
            if val < 0:  return 'color: #ff7f7f'
            return 'color: #aaaaaa'

        styled = display_df.style
        if 'P&L' in display_df.columns:
            styled = styled.map(_pnl_color, subset=['P&L'])
        if 'CLV' in display_df.columns:
            styled = styled.map(_pnl_color, subset=['CLV'])

        st.dataframe(styled, use_container_width=True, hide_index=True)

        # ── Summary statistics ────────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### Performance Summary")

        settled = log_df[log_df['result'].isin(['Win', 'Loss'])]
        total_bets   = len(log_df)
        settled_bets = len(settled)
        wins         = int((settled['result'] == 'Win').sum())
        losses       = int((settled['result'] == 'Loss').sum())
        win_rate     = (wins / settled_bets * 100) if settled_bets > 0 else 0.0
        total_staked = float(log_df['stake'].sum())
        total_pnl    = float(log_df['pnl'].sum())
        roi          = (total_pnl / total_staked * 100) if total_staked > 0 else 0.0
        unit_size    = float(log_df['stake'].mean()) if total_bets > 0 else 1.0
        units_net    = total_pnl / unit_size if unit_size > 0 else 0.0

        clv_series = log_df['clv'].dropna() if 'clv' in log_df.columns else pd.Series([], dtype=float)
        avg_clv    = float(clv_series.mean()) if len(clv_series) > 0 else None
        clv_wr     = float((clv_series > 0).mean() * 100) if len(clv_series) > 0 else None

        sm1, sm2, sm3, sm4 = st.columns(4)
        sm1.metric("Total Bets",     f"{total_bets}  ({settled_bets} settled)")
        sm2.metric("Win Rate",       f"{win_rate:.1f}%",   delta=f"{wins}W – {losses}L")
        sm3.metric("Net P&L",        f"${total_pnl:+.2f}", delta=f"ROI {roi:+.1f}%")
        sm4.metric("Units Won/Lost", f"{units_net:+.2f}u", delta=f"Avg unit ${unit_size:.2f}")

        if avg_clv is not None:
            clv1, clv2 = st.columns(2)
            clv1.metric("Avg CLV", f"{avg_clv:+.2f}",
                        help="Positive = you consistently beat the closing line (good process)")
            clv2.metric("CLV Win Rate", f"{clv_wr:.1f}%",
                        help="% of bets where you got a better number than the closing line")

        if total_pnl > 0:
            st.success(f"You're up ${total_pnl:.2f} ({roi:+.1f}% ROI).")
        elif total_pnl < 0:
            st.warning(f"You're down ${abs(total_pnl):.2f} ({roi:.1f}% ROI).")
        else:
            st.info("Breakeven.")

        # ── Export + Clear ───────────────────────────────────────────────
        exp_col, clr_col = st.columns([2, 1])
        with exp_col:
            csv_bytes = display_df.to_csv(index=False).encode()
            st.download_button(
                "Export Bets to CSV", data=csv_bytes,
                file_name=f"nba_bets_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv", key="bt_export"
            )
        with clr_col:
            if st.button("Clear All NBA Bets", key="bt_clear"):
                with _db_conn() as conn:
                    conn.execute("DELETE FROM bet_log WHERE sport='NBA'")
                st.rerun()

# ─────────────────────────────────────────────────────────────
# TAB 5: TONIGHT'S SLATE
# ─────────────────────────────────────────────────────────────
_NBA_TEAM_CLEANER = {
    "Los Angeles Lakers":   "LA Lakers",
    "Los Angeles Clippers": "LA Clippers",
    # All others match DB names directly
}

def _clean_nba_team(name: str) -> str:
    return _NBA_TEAM_CLEANER.get(name, name)

@st.cache_data(ttl=1800)
def fetch_tonights_slate():
    """Fetch tonight's NBA games from the ESPN scoreboard API."""
    import requests
    today = datetime.now().strftime("%Y%m%d")
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={today}"
    try:
        data = requests.get(url, timeout=10).json()
        events = data.get('events', [])
        games = []
        for ev in events:
            comps = ev.get('competitions', [{}])[0]
            teams = comps.get('competitors', [])
            if len(teams) == 2:
                home = _clean_nba_team(next(
                    (t['team']['displayName'] for t in teams if t.get('homeAway') == 'home'), ''
                ))
                away = _clean_nba_team(next(
                    (t['team']['displayName'] for t in teams if t.get('homeAway') == 'away'), ''
                ))
                status = ev.get('status', {}).get('type', {}).get('name', '')
                games.append({
                    'home': home, 'away': away,
                    'status': status, 'event_id': ev.get('id')
                })
        return games
    except Exception:
        return []


with master_tab5:
    st.markdown("### Tonight's NBA Slate")
    st.caption(
        "Showing players from tonight's NBA slate. "
        "B2B flag and pace alerts are auto-detected."
    )

    slate        = fetch_tonights_slate()
    nba_injuries = fetch_nba_injuries()

    if not slate:
        st.info("No NBA games scheduled today or slate not yet posted.")
    else:
        # Build set of all teams playing tonight
        tonight_teams = set()
        game_opponents: dict[str, str] = {}   # team -> opponent
        game_is_home:   dict[str, int] = {}   # team -> 1 if home, 0 if away
        for g in slate:
            home_clean = g['home']
            away_clean = g['away']
            tonight_teams.add(home_clean)
            tonight_teams.add(away_clean)
            game_opponents[home_clean] = away_clean
            game_opponents[away_clean] = home_clean
            game_is_home[home_clean]   = 1
            game_is_home[away_clean]   = 0

        game_summaries = ", ".join(g['away'] + " @ " + g['home'] for g in slate)
        st.markdown(f"**{len(slate)} game(s) tonight** — {game_summaries}")

        # Optional team filter
        filter_teams = st.multiselect("Filter by team", sorted(tonight_teams), key="slate_team_filter")
        sort_by = st.selectbox("Sort by", ["Proj Pts", "Proj Reb", "Proj Ast", "Proj PRA"], key="slate_sort")

        active_teams = filter_teams if filter_teams else sorted(tonight_teams)

        slate_rows = []
        for team in active_teams:
            # Use current_team so traded players appear under correct team
            team_rows = df[df['current_team'] == team]
            if team_rows.empty:
                continue
            players_on_team = team_rows['player_name'].unique()
            opponent = game_opponents.get(team, "")
            is_home_tonight = game_is_home.get(team, 1)
            for player in players_on_team:
                inj_status = nba_injuries.get(player, "")
                # Skip players who are definitively out
                if inj_status.lower() in ('out', 'doubtful'):
                    continue
                p_data = df[df['player_name'] == player]
                if len(p_data) < 5:
                    continue
                try:
                    feats = get_live_features(p_data, opponent, df)
                    feats['is_home'] = is_home_tonight  # override with actual tonight's home/away
                    proj_pts = _predict(model_mid,     feats, player_features)
                    proj_reb = _predict(model_reb_mid, feats, reb_features)
                    proj_ast = _predict(model_ast_mid, feats, ast_features)
                    proj_pra = None
                    if proj_pts is not None and proj_reb is not None and proj_ast is not None:
                        proj_pra = proj_pts + proj_reb + proj_ast

                    is_b2b = feats.get('is_b2b', 0)
                    opp_pace_val = feats.get('opp_pace', 100.0)
                    pace_alert = ""
                    if opp_pace_val > 105:
                        pace_alert = "Fast"
                    elif opp_pace_val < 92:
                        pace_alert = "Slow"

                    slate_rows.append({
                        'Player':    player,
                        'Team':      team,
                        'Opponent':  opponent,
                        'Status':    inj_status if inj_status else "Active",
                        'Proj Pts':  round(proj_pts, 1) if proj_pts is not None else None,
                        'Proj Reb':  round(proj_reb, 1) if proj_reb is not None else None,
                        'Proj Ast':  round(proj_ast, 1) if proj_ast is not None else None,
                        'Proj PRA':  round(proj_pra, 1) if proj_pra is not None else None,
                        'B2B':       "Yes" if is_b2b else "",
                        'Pace Alert': pace_alert,
                    })
                except Exception:
                    continue

        if not slate_rows:
            st.warning("No projectable players found for tonight's slate. Ensure NBA data is seeded.")
        else:
            slate_df = pd.DataFrame(slate_rows)
            sort_col_map = {
                "Proj Pts":  "Proj Pts",
                "Proj Reb":  "Proj Reb",
                "Proj Ast":  "Proj Ast",
                "Proj PRA":  "Proj PRA",
            }
            sort_col = sort_col_map.get(sort_by, "Proj Pts")
            if sort_col in slate_df.columns:
                slate_df = slate_df.sort_values(sort_col, ascending=False, na_position='last')

            st.dataframe(slate_df, use_container_width=True, hide_index=True)
            st.caption(f"{len(slate_df)} players projected across {len(active_teams)} teams.")
