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
from grade import save_prediction, get_calibration_bias, get_hit_rate_by_edge
from features_core import get_live_features, get_opponent_defense_vs_position
from poisson_utils import load_poisson_bundle as _load_poisson_bundle, predict_mu_sigma, pick_ev
from injury_feed import get_injury_status, RISKY_STATUSES

st.set_page_config(page_title="FMR PLYR | WNBA Edge Engine", page_icon="🏀", layout="wide")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR    = os.path.dirname(CURRENT_DIR)

WNBA_TEAMS = {
    "Atlanta Dream", "Chicago Sky", "Connecticut Sun", "Dallas Wings",
    "Golden State Valkyries", "Indiana Fever", "Las Vegas Aces",
    "Los Angeles Sparks", "Minnesota Lynx", "New York Liberty",
    "Phoenix Mercury", "Portland Fire", "Seattle Storm",
    "Toronto Tempo", "Washington Mystics",
}

TEAM_CLEANER = {
    "Atlanta Dream":          "Atlanta Dream",
    "Chicago Sky":            "Chicago Sky",
    "Connecticut Sun":        "Connecticut Sun",
    "Dallas Wings":           "Dallas Wings",
    "Golden State Valkyries": "Golden State Valkyries",
    "Indiana Fever":          "Indiana Fever",
    "Las Vegas Aces":         "Las Vegas Aces",
    "Los Angeles Sparks":     "Los Angeles Sparks",
    "Minnesota Lynx":         "Minnesota Lynx",
    "New York Liberty":       "New York Liberty",
    "Phoenix Mercury":        "Phoenix Mercury",
    "Portland Fire":          "Portland Fire",
    "Seattle Storm":          "Seattle Storm",
    "Toronto Tempo":          "Toronto Tempo",
    "Washington Mystics":     "Washington Mystics",
    # ESPN short names
    "Dream":      "Atlanta Dream",
    "Sky":        "Chicago Sky",
    "Sun":        "Connecticut Sun",
    "Wings":      "Dallas Wings",
    "Valkyries":  "Golden State Valkyries",
    "Fever":      "Indiana Fever",
    "Aces":       "Las Vegas Aces",
    "Sparks":     "Los Angeles Sparks",
    "Lynx":       "Minnesota Lynx",
    "Liberty":    "New York Liberty",
    "Mercury":    "Phoenix Mercury",
    "Fire":       "Portland Fire",
    "Storm":      "Seattle Storm",
    "Tempo":      "Toronto Tempo",
    "Mystics":    "Washington Mystics",
}

# ── Persistent bet log ────────────────────────────────────────────────────────
def _db_conn():
    from config import DB_NAME as db_path
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS bet_log (
            bet_id       TEXT PRIMARY KEY,
            logged_at    TEXT,
            sport        TEXT DEFAULT 'WNBA',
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

def load_bet_log():
    with _db_conn() as conn:
        try:
            return pd.read_sql_query(
                "SELECT * FROM bet_log WHERE sport='WNBA' ORDER BY logged_at DESC", conn)
        except Exception:
            return pd.DataFrame()

def save_bet(bet: dict):
    with _db_conn() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO bet_log
            (bet_id,logged_at,sport,player,stat,line,side,odds,stake,result,pnl,closing_line,clv)
            VALUES (:bet_id,:logged_at,:sport,:player,:stat,:line,:side,:odds,:stake,
                    :result,:pnl,:closing_line,:clv)
        """, bet)

def update_bet_result(bet_id, result, pnl, closing_line, clv):
    with _db_conn() as conn:
        conn.execute(
            "UPDATE bet_log SET result=?,pnl=?,closing_line=?,clv=? WHERE bet_id=?",
            (result, pnl, closing_line, clv, bet_id))

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_db_data():
    from config import DB_NAME as db_path
    conn = sqlite3.connect(db_path)
    df   = pd.read_sql_query("SELECT * FROM player_logs WHERE gender = 'B'", conn)
    conn.close()
    if df.empty:
        return df
    df['player_name'] = df['player_name'].str.strip()
    df['team_name']   = df['team_name'].str.strip()
    df['opponent']    = df['opponent'].str.strip()
    df['team_name']   = df['team_name'].replace(TEAM_CLEANER)
    df['opponent']    = df['opponent'].replace(TEAM_CLEANER)
    df['game_date']   = pd.to_datetime(df['game_date'])
    df = df.sort_values(['player_name','game_date']).reset_index(drop=True)
    current_team = (df.sort_values('game_date')
                      .groupby('player_name')['team_name'].last()
                      .rename('current_team'))
    df = df.merge(current_team, on='player_name', how='left')
    return df

@st.cache_data(ttl=3600)
def build_team_database(df):
    if df.empty:
        return {}
    df = df.copy()
    df['clean_opponent'] = df['opponent'].str.strip()
    team_games = df.groupby(['game_id','game_date','team_name','clean_opponent']).agg(
        team_pts=('points','sum'), team_fga=('fga','sum'),
        team_fta=('fta','sum'),   team_tov=('tov','sum')
    ).reset_index()
    team_games['possessions'] = team_games['team_fga'] + (0.44*team_games['team_fta']) + team_games['team_tov']
    team_games['raw_off_rtg'] = (team_games['team_pts'] / team_games['possessions']) * 100
    opp = team_games[['game_id','team_name','team_pts','raw_off_rtg']].rename(
        columns={'team_name':'clean_opponent','team_pts':'opp_pts','raw_off_rtg':'raw_def_rtg'})
    team_games = pd.merge(team_games, opp, on=['game_id','clean_opponent'], how='inner')
    team_games = team_games.sort_values(['team_name','game_date']).reset_index(drop=True)
    lag = team_games['raw_off_rtg'].mean()
    team_games['opp_rolling_off'] = team_games.groupby('clean_opponent')['raw_off_rtg'].transform(
        lambda x: x.ewm(span=5,adjust=False).mean().shift(1)).fillna(lag)
    team_games['opp_rolling_def'] = team_games.groupby('clean_opponent')['raw_def_rtg'].transform(
        lambda x: x.ewm(span=5,adjust=False).mean().shift(1)).fillna(lag)
    team_games['adj_off_rtg'] = team_games['raw_off_rtg'] + (lag - team_games['opp_rolling_def'])
    team_games['adj_def_rtg'] = team_games['raw_def_rtg'] + (lag - team_games['opp_rolling_off'])
    stats = {}
    for team, t in team_games.groupby('team_name'):
        stats[team] = {
            'adj_off_rtg': t['adj_off_rtg'].ewm(span=5,adjust=False).mean().iloc[-1],
            'adj_def_rtg': t['adj_def_rtg'].ewm(span=5,adjust=False).mean().iloc[-1],
            'ewma_pace':   t['possessions'].ewm(span=5,adjust=False).mean().iloc[-1],
            'days_rest':   min((datetime.now()-t['game_date'].iloc[-1]).days, 7),
        }
    return stats

# ── Models ────────────────────────────────────────────────────────────────────
def _unpack(bundle):
    if isinstance(bundle, dict): return bundle['model'], bundle['features']
    return bundle, None

def _try_load(path):
    try:    return _unpack(joblib.load(path))
    except: return None, None

@st.cache_resource
def load_models():
    R = ROOT_DIR
    def _trio(prefix):
        fl, fl_f = _try_load(os.path.join(R, f'{prefix}_floor_model.joblib'))
        md, md_f = _try_load(os.path.join(R, f'{prefix}_median_model.joblib'))
        ce, ce_f = _try_load(os.path.join(R, f'{prefix}_ceiling_model.joblib'))
        return fl, md, ce, fl_f
    pts    = _trio('fmr_plyr_b')
    reb    = _trio('fmr_plyr_b_reb')
    ast    = _trio('fmr_plyr_b_ast')
    stl    = _trio('fmr_plyr_b_stl')
    blk    = _trio('fmr_plyr_b_blk')
    threepm = _trio('fmr_plyr_b_3pm')
    team_model, team_features = _try_load(os.path.join(R, 'fmr_plyr_b_team_model.joblib'))
    return pts, reb, ast, stl, blk, threepm, team_model, team_features

@st.cache_resource
def load_poisson_models():
    return {
        'points':   _load_poisson_bundle('b','points'),
        'rebounds': _load_poisson_bundle('b','rebounds'),
        'assists':  _load_poisson_bundle('b','assists'),
        'steals':   _load_poisson_bundle('b','steals'),
        'blocks':   _load_poisson_bundle('b','blocks'),
        'threepm':  _load_poisson_bundle('b','threepm'),
    }

@st.cache_data(ttl=1800)
def fetch_wnba_injuries() -> dict:
    import requests
    try:
        data = requests.get(
            'https://site.api.espn.com/apis/site/v2/sports/basketball/wnba/injuries',
            timeout=10).json()
        injured = {}
        for team_data in data.get('injuries', []):
            for p in team_data.get('injuries', []):
                name   = p.get('athlete', {}).get('displayName', '')
                status = p.get('status', 'Unknown')
                if name: injured[name] = status
        return injured
    except Exception:
        return {}

@st.cache_data(ttl=1800)
def fetch_tonights_slate():
    import requests
    today = datetime.now().strftime("%Y%m%d")
    url   = f"https://site.api.espn.com/apis/site/v2/sports/basketball/wnba/scoreboard?dates={today}"
    try:
        data   = requests.get(url, timeout=10).json()
        events = data.get('events', [])
        games  = []
        for ev in events:
            comps = ev.get('competitions', [{}])[0]
            teams = comps.get('competitors', [])
            if len(teams) == 2:
                home = TEAM_CLEANER.get(next(
                    (t['team']['displayName'] for t in teams if t.get('homeAway')=='home'), ''), '')
                away = TEAM_CLEANER.get(next(
                    (t['team']['displayName'] for t in teams if t.get('homeAway')=='away'), ''), '')
                games.append({'home': home, 'away': away,
                              'status': ev.get('status',{}).get('type',{}).get('name',''),
                              'event_id': ev.get('id')})
        return games
    except Exception:
        return []

# ── Elite scorer threshold ────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def _get_elite_pts_threshold(df: pd.DataFrame) -> float:
    """
    80th-percentile of per-player season-average points among WNBA players
    with ≥10 games in the most recent calendar year.
    WNBA uses calendar year seasons, so max year = current season.
    """
    if df.empty:
        return 17.0
    max_year = df['game_date'].dt.year.max()
    season_df = df[df['game_date'].dt.year == max_year]
    if season_df.empty:
        season_df = df
    player_avgs = (
        season_df.groupby('player_name')
        .agg(avg_pts=('points', 'mean'), n=('points', 'count'))
        .query('n >= 10')['avg_pts']
    )
    if player_avgs.empty:
        return 17.0
    return float(np.percentile(player_avgs, 80))


def _is_elite_scorer(player: str, p_data: pd.DataFrame, threshold: float) -> bool:
    """True if player's season average points >= elite threshold."""
    if p_data.empty:
        return False
    max_year = p_data['game_date'].dt.year.max()
    season_rows = p_data[p_data['game_date'].dt.year == max_year]
    if len(season_rows) < 5:
        season_rows = p_data
    return float(season_rows['points'].mean()) >= threshold


# ── Helpers ───────────────────────────────────────────────────────────────────
def calc_implied_prob(odds: int) -> float:
    if odds == 0: return 0.0
    if odds < 0:  return abs(odds)/(abs(odds)+100)*100
    return 100/(odds+100)*100

def _predict(model, features_obj, feat_list):
    if model is None: return None
    cols = feat_list if feat_list else list(features_obj.keys())
    row  = [features_obj.get(f, 0.0) for f in cols]
    return model.predict(pd.DataFrame([row], columns=cols))[0]

# ── Boot ──────────────────────────────────────────────────────────────────────
st.title("🏀 FMR PLYR: WNBA Edge Engine")
st.markdown("Quantile Boosting & Net Rating Architecture — WNBA Player Props & Game Spreads.")

(_pts_models, _reb_models, _ast_models, _stl_models,
 _blk_models, _3pm_models, model_team, team_features) = load_models()
poisson_models = load_poisson_models()

model_low,     model_mid,     model_high,     player_features  = _pts_models
model_reb_low, model_reb_mid, model_reb_high, reb_features     = _reb_models
model_ast_low, model_ast_mid, model_ast_high, ast_features     = _ast_models
model_stl_low, model_stl_mid, model_stl_high, stl_features     = _stl_models
model_blk_low, model_blk_mid, model_blk_high, blk_features     = _blk_models
model_3pm_low, model_3pm_mid, model_3pm_high, threepm_features = _3pm_models

df = load_db_data()

if not df.empty:
    last_date  = df['game_date'].max()
    today_et   = datetime.now(timezone.utc) - timedelta(hours=4)
    days_stale = (today_et.date() - last_date.date()).days
    if days_stale == 0:
        st.success(f"Data current — last game: **{last_date.strftime('%b %d, %Y')}** (today)")
    elif days_stale == 1:
        st.warning(f"Data is 1 day old — last game: **{last_date.strftime('%b %d, %Y')}**. Run `python update_today.py` to refresh.")
    else:
        st.error(f"Data is **{days_stale} days stale** — last game: **{last_date.strftime('%b %d, %Y')}**.")

if df.empty:
    st.warning("**No WNBA data found.** Seed historical data first:\n\n"
               "```bash\npython seed_wnba.py\npython3 predict_team.py --gender B\n```")
    st.stop()

current_team_stats = build_team_database(df)
elite_pts_threshold = _get_elite_pts_threshold(df)

(master_tab1, master_tab2, master_tab3,
 master_tab4, master_tab5) = st.tabs([
    "🏀 Player Prop Sniper", "🏟️ Game Spread Predictor",
    "🎯 PrizePicks Slip", "📊 Bet Tracker", "📋 Tonight's Slate"
])

# ─────────────────────────────────────────────────────────────
# TAB 1: PLAYER PROPS
# ─────────────────────────────────────────────────────────────
with master_tab1:
    st.sidebar.header("WNBA Player Target")
    all_teams       = sorted(df['current_team'].dropna().unique())
    selected_team   = st.sidebar.selectbox("Select Team",     all_teams, key="w_team")
    team_players    = sorted(df[df['current_team']==selected_team]['player_name'].unique())
    selected_player = st.sidebar.selectbox("Select Player", ["Full Team"]+team_players, key="w_player")
    all_opponents   = sorted(df['opponent'].unique())
    selected_opp    = st.sidebar.selectbox("Select Opponent", all_opponents, key="w_opp")

    if model_low is None:
        st.info("Train WNBA models: `python3 predict_team.py --gender B`")
    elif selected_player == "Full Team":
        st.markdown(f"### 🏀 {selected_team} — Roster Projections")
        rows = []
        for player in team_players:
            p_data = df[df['player_name']==player]
            if len(p_data) < 5: continue
            try:
                feats = get_live_features(p_data, selected_opp, df, sport='WNBA')
                row   = {"Player": player, "Proj. Mins": round(feats['ewma_mins'],1)}
                if model_low:
                    row["🧊 Pts Floor"]  = round(_predict(model_low,     feats, player_features),1)
                    row["🎯 Pts Median"] = round(_predict(model_mid,     feats, player_features),1)
                    row["🔥 Pts Ceil"]   = round(_predict(model_high,    feats, player_features),1)
                if model_reb_mid:
                    row["🎯 Reb"]        = round(_predict(model_reb_mid, feats, reb_features),1)
                if model_ast_mid:
                    row["🎯 Ast"]        = round(_predict(model_ast_mid, feats, ast_features),1)
                if model_low and model_reb_mid and model_ast_mid:
                    row["🎯 PRA"] = round(
                        row.get("🎯 Pts Median",0)+row.get("🎯 Reb",0)+row.get("🎯 Ast",0),1)
                if feats.get('is_b2b'): row["B2B"] = "⚠️"
                rows.append(row)
            except Exception:
                continue
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.warning("Not enough historical data for this roster.")
    else:
        _inj = fetch_wnba_injuries().get(selected_player, "")
        if _inj.lower() in ('out','doubtful'):
            st.error(f"🏥 **{selected_player} is {_inj}** — do not bet this player tonight.")
        elif _inj:
            st.warning(f"⚠️ **{selected_player} is {_inj}** — check latest news before betting.")

        p_data = df[df['player_name']==selected_player]
        if len(p_data) < 5:
            st.error(f"Not enough data for {selected_player} (need 5+ games).")
        else:
            base_features = get_live_features(p_data, selected_opp, df, sport='WNBA')
            col_ov1, col_ov2, col_ov3 = st.columns(3)
            with col_ov1:
                new_mins = st.slider("Projected Mins", 0.0, 40.0, float(base_features['ewma_mins']), 0.1)
            with col_ov2:
                is_starter = st.checkbox("Confirmed Starter?", value=True)
            with col_ov3:
                key_teammate_out = st.checkbox("Key Teammate Out? (Usage Bump)")

            ff = get_live_features(p_data, selected_opp, df, manual_mins=new_mins, sport='WNBA')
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

            # Calibration
            _bias_pts = get_calibration_bias('points',   'WNBA')
            _bias_reb = get_calibration_bias('rebounds', 'WNBA')
            _bias_ast = get_calibration_bias('assists',  'WNBA')
            if pred_median  is not None and _bias_pts != 0.0: pred_median  -= _bias_pts
            if reb_median   is not None and _bias_reb != 0.0: reb_median   -= _bias_reb
            if ast_median   is not None and _bias_ast != 0.0: ast_median   -= _bias_ast
            if any(b != 0.0 for b in [_bias_pts,_bias_reb,_bias_ast]):
                st.caption(f"Calibration active — pts: {_bias_pts:+.2f} | reb: {_bias_reb:+.2f} | ast: {_bias_ast:+.2f}")

            # Elite scorer detection — top 20% of WNBA scorers this season
            _is_elite = _is_elite_scorer(selected_player, p_data, elite_pts_threshold)
            if _is_elite:
                st.info(
                    f"⭐ **Elite scorer** — {selected_player} is in the top 20% of WNBA scorers "
                    f"(≥ {elite_pts_threshold:.1f} pts/g this season). LightGBM systematically "
                    f"**underestimates top-tier players by ~1–2 pts** (regression-to-mean artifact). "
                    f"Consider adding 1–2 pts to the points projection when building slips."
                )

            if base_features.get('is_b2b'):
                st.warning(f"⚠️ **BACK-TO-BACK** — {selected_player} played yesterday.")
            opp_pace_val = base_features.get('opp_pace', 100.0)
            if opp_pace_val > 100:
                st.info(f"🏃 **Fast-pace opponent** ({opp_pace_val:.0f} poss/g)")
            elif opp_pace_val < 88:
                st.info(f"🐢 **Slow-pace opponent** ({opp_pace_val:.0f} poss/g)")

            st.markdown("#### 🏀 Points")
            m1, m2, m3 = st.columns(3)
            if pred_floor   is not None: m1.metric("🧊 Floor",   f"{pred_floor:.1f}")
            if pred_median  is not None: m2.metric("🎯 Median",  f"{pred_median:.1f}")
            if pred_ceiling is not None: m3.metric("🔥 Ceiling", f"{pred_ceiling:.1f}")

            if reb_median is not None:
                st.markdown("#### 🏀 Rebounds")
                r1,r2,r3 = st.columns(3)
                r1.metric("🧊 Floor",   f"{reb_floor:.1f}"   if reb_floor   is not None else "—")
                r2.metric("🎯 Median",  f"{reb_median:.1f}")
                r3.metric("🔥 Ceiling", f"{reb_ceiling:.1f}" if reb_ceiling is not None else "—")

            if ast_median is not None:
                st.markdown("#### 🏀 Assists")
                a1,a2,a3 = st.columns(3)
                a1.metric("🧊 Floor",   f"{ast_floor:.1f}"   if ast_floor   is not None else "—")
                a2.metric("🎯 Median",  f"{ast_median:.1f}")
                a3.metric("🔥 Ceiling", f"{ast_ceiling:.1f}" if ast_ceiling is not None else "—")

            # STL / BLK / 3PM
            stl_floor   = _predict(model_stl_low,  ff, stl_features)
            stl_median  = _predict(model_stl_mid,  ff, stl_features)
            stl_ceiling = _predict(model_stl_high, ff, stl_features)
            blk_floor   = _predict(model_blk_low,  ff, blk_features)
            blk_median  = _predict(model_blk_mid,  ff, blk_features)
            blk_ceiling = _predict(model_blk_high, ff, blk_features)
            pm3_floor   = _predict(model_3pm_low,  ff, threepm_features)
            pm3_median  = _predict(model_3pm_mid,  ff, threepm_features)
            pm3_ceiling = _predict(model_3pm_high, ff, threepm_features)

            _proj_mins = ff.get('ewma_mins', 0.0)
            if _proj_mins >= 12:
                for attr, med, flr in [
                    ('season_avg_stl', stl_median, stl_floor),
                    ('season_avg_blk', blk_median, blk_floor),
                    ('season_avg_3pm', pm3_median, pm3_floor),
                ]:
                    floor_min = ff.get(attr, 0.0) * 0.40
                    if med  is not None: med  = max(med,  floor_min)
                    if flr  is not None: flr  = max(flr,  floor_min * 0.5)
                stl_median  = max(stl_median,  ff.get('season_avg_stl',0)*0.40) if stl_median  is not None else None
                blk_median  = max(blk_median,  ff.get('season_avg_blk',0)*0.40) if blk_median  is not None else None
                pm3_median  = max(pm3_median,  ff.get('season_avg_3pm',0)*0.40) if pm3_median  is not None else None

            _bias_stl = get_calibration_bias('steals',  'WNBA')
            _bias_blk = get_calibration_bias('blocks',  'WNBA')
            _bias_3pm = get_calibration_bias('threepm', 'WNBA')
            if stl_median is not None and _bias_stl != 0.0: stl_median = max(0.0, stl_median-_bias_stl)
            if blk_median is not None and _bias_blk != 0.0: blk_median = max(0.0, blk_median-_bias_blk)
            if pm3_median is not None and _bias_3pm != 0.0: pm3_median = max(0.0, pm3_median-_bias_3pm)

            if model_stl_mid:
                st.markdown("#### Steals")
                s1,s2,s3 = st.columns(3)
                s1.metric("Floor",   f"{stl_floor:.1f}"   if stl_floor   is not None else "—")
                s2.metric("Median",  f"{stl_median:.1f}"  if stl_median  is not None else "—")
                s3.metric("Ceiling", f"{stl_ceiling:.1f}" if stl_ceiling is not None else "—")

            if model_blk_mid:
                st.markdown("#### Blocks")
                b1,b2,b3 = st.columns(3)
                b1.metric("Floor",   f"{blk_floor:.1f}"   if blk_floor   is not None else "—")
                b2.metric("Median",  f"{blk_median:.1f}"  if blk_median  is not None else "—")
                b3.metric("Ceiling", f"{blk_ceiling:.1f}" if blk_ceiling is not None else "—")

            if model_3pm_mid:
                st.markdown("#### 3-Pointers Made")
                t1,t2,t3 = st.columns(3)
                t1.metric("Floor",   f"{pm3_floor:.1f}"   if pm3_floor   is not None else "—")
                t2.metric("Median",  f"{pm3_median:.1f}"  if pm3_median  is not None else "—")
                t3.metric("Ceiling", f"{pm3_ceiling:.1f}" if pm3_ceiling is not None else "—")

            # Game log
            with st.expander("📅 Last 10 Game Log", expanded=False):
                log_cols  = ['game_date','opponent','points','rebounds','assists','steals','blocks','threepm','minutes']
                avail_log = [c for c in log_cols if c in p_data.columns]
                game_log  = p_data.sort_values('game_date').tail(10)[avail_log].copy()
                game_log['game_date'] = game_log['game_date'].dt.strftime('%Y-%m-%d')
                game_log  = game_log.rename(columns={
                    'game_date':'Date','opponent':'Opponent','points':'PTS','rebounds':'REB',
                    'assists':'AST','steals':'STL','blocks':'BLK','threepm':'3PM','minutes':'MIN'})
                def _style_game_log(row):
                    pts_val = row.get('PTS')
                    if pts_val is None or pred_median is None: return ['']*len(row)
                    color = 'background-color:#1a4a1a;color:#7fff7f' if pts_val >= pred_median \
                            else 'background-color:#4a1a1a;color:#ff7f7f'
                    return [color]*len(row)
                st.dataframe(game_log.style.apply(_style_game_log,axis=1),
                             use_container_width=True, hide_index=True)
                if pred_median is not None:
                    st.caption(f"Row color vs projected median {pred_median:.1f} pts — green=beat it, red=missed.")

            # Track prediction
            st.markdown("---")
            with st.expander("📌 Track This Prediction", expanded=False):
                tr1,tr2 = st.columns(2)
                track_stat = tr1.selectbox("Stat", ["points","rebounds","assists","steals","blocks","threepm"], key="trk_stat_w")
                track_line = tr2.number_input("Prop line", value=12.5, step=0.5, key="trk_line_w")
                stat_pred_map = {
                    "points":   (pred_median,pred_floor,pred_ceiling),
                    "rebounds": (reb_median, reb_floor, reb_ceiling),
                    "assists":  (ast_median, ast_floor, ast_ceiling),
                    "steals":   (stl_median, stl_floor, stl_ceiling),
                    "blocks":   (blk_median, blk_floor, blk_ceiling),
                    "threepm":  (pm3_median, pm3_floor, pm3_ceiling),
                }
                t_med, t_fl, t_ce = stat_pred_map.get(track_stat,(None,None,None))
                if t_med is not None:
                    st.caption(f"Model median: **{t_med:.1f}** | Edge: **{t_med-track_line:+.1f}**")
                if st.button("Save Prediction", key="trk_save_w"):
                    if t_med is None:
                        st.warning("No model prediction for that stat.")
                    else:
                        pid = save_prediction(
                            sport="WNBA", player=selected_player,
                            team=selected_team, opponent=selected_opp,
                            stat=track_stat, line=track_line,
                            pred_floor=t_fl, pred_median=t_med, pred_ceiling=t_ce)
                        st.success(f"Tracked — auto-grades after game. (ID: {pid[:8]})")

            # Edge calculator
            st.subheader("⚖️ The Edge Calculator")

            def _edge_ui(med, fl, ce, default_line, key, poisson_bundle=None, features=None):
                t_books, t_dfs = st.tabs(["Traditional Sportsbooks (+EV)", "DFS / Pick'em Apps"])
                with t_books:
                    ev1,ev2,ev3 = st.columns(3)
                    with ev1: sb_line = st.number_input("Sportsbook Line", value=default_line, step=0.5, key=f"sb_line_{key}")
                    with ev2: sb_odds = st.number_input("American Odds",   value=-110, step=5,   key=f"sb_odds_{key}")
                    implied  = calc_implied_prob(sb_odds)
                    edge_sb  = med - sb_line
                    with ev3: st.metric("Implied Probability", f"{implied:.1f}%")
                    if edge_sb > 1.5:    st.success(f"🔥 +EV OVER: AI projects {edge_sb:+.1f} ABOVE line.")
                    elif edge_sb < -1.5: st.success(f"🧊 +EV UNDER: AI projects {abs(edge_sb):.1f} BELOW line.")
                    else:                st.warning("⚠️ NO EDGE: Projection too close to the line.")

                    st.markdown("##### 💰 Bet Sizing")
                    kc1,kc2 = st.columns(2)
                    with kc1:
                        bankroll = st.number_input("Bankroll ($)", min_value=0.0, value=1000.0, step=50.0, key=f"bankroll_{key}")
                    _stat_from_key  = key.split("_")[-1]
                    _stat_name_map  = {"pts":"points","reb":"rebounds","ast":"assists",
                                       "stl":"steals","blk":"blocks","3pm":"threepm"}
                    _stat_for_kelly = _stat_name_map.get(_stat_from_key, "points")
                    _calibrated_p, _n_samples = get_hit_rate_by_edge(_stat_for_kelly, "WNBA", abs(edge_sb))
                    decimal_odds = 1+(100/abs(sb_odds)) if sb_odds < 0 else 1+(sb_odds/100)
                    b = decimal_odds - 1
                    if _calibrated_p is not None:
                        p_win = _calibrated_p
                        kelly_full = max(0.0, (p_win*(b+1)-1)/b) if b > 0 else 0.0
                        kelly_half = kelly_full/2
                        half_dollar = bankroll*kelly_half
                        with kc2: st.metric("Calibrated Win Prob", f"{p_win*100:.1f}%",
                                            help=f"Based on {_n_samples} graded predictions")
                        kd1,kd2 = st.columns(2)
                        kd1.metric("Half Kelly %", f"{kelly_half*100:.1f}%")
                        kd2.metric("Half Kelly $", f"${half_dollar:.2f}")
                    else:
                        ae = abs(edge_sb)
                        units = 0 if ae < 1.5 else 1 if ae < 3.0 else 2 if ae < 5.0 else 3
                        with kc2: st.metric("Recommended Bet", f"{units} unit{'s' if units!=1 else ''}" if units else "PASS")
                        if units:
                            st.info(f"**Tiered sizing**: {units} unit(s) = ${units*bankroll*0.01:.2f} at 1% per unit.")

                with t_dfs:
                    d1,d2 = st.columns(2)
                    with d1: dfs_line = st.number_input("Pick'em App Line", value=default_line, step=0.5, key=f"dfs_line_{key}")
                    edge_dfs = med - dfs_line
                    with d2:
                        if edge_dfs > 1.5:    st.success(f"📈 PLAY MORE: +{edge_dfs:.1f}. (Ceil: {ce:.1f})")
                        elif edge_dfs < -1.5: st.success(f"📉 PLAY LESS: -{abs(edge_dfs):.1f}. (Floor: {fl:.1f})")
                        else:                 st.warning("⚠️ STAY AWAY: Line is perfectly set.")

                    if poisson_bundle is not None and features is not None:
                        _mu, _sigma = predict_mu_sigma(poisson_bundle, features)
                        if _mu is not None:
                            _po, _pu, _ev = pick_ev(_mu, dfs_line, _sigma)
                            ep1,ep2,ep3 = st.columns(3)
                            ep1.metric("P(Over)",    f"{_po:.1%}")
                            ep2.metric("P(Under)",   f"{_pu:.1%}")
                            ep3.metric("Pick'em EV", f"{_ev:+.1%}")
                            if _ev >= 0.08:
                                st.success(f"🎯 Strong pick'em edge: {_ev:+.1%} — {'OVER' if _po>_pu else 'UNDER'}")
                            elif _ev >= 0.02:
                                st.info(f"Pick'em lean: {_ev:+.1%} — {'OVER' if _po>_pu else 'UNDER'}")
                            elif _ev <= 0:
                                st.warning("No pick'em edge at this line.")

            prop_tabs = st.tabs(["Points","Rebounds","Assists","Steals","Blocks","3PM"])
            with prop_tabs[0]:
                if pred_median is not None: _edge_ui(pred_median,pred_floor,pred_ceiling,14.5,"w_pts",
                    poisson_bundle=poisson_models.get('points'),features=ff)
                else: st.info("Train: `python3 predict_team.py --gender B`")
            with prop_tabs[1]:
                if reb_median is not None: _edge_ui(reb_median,reb_floor,reb_ceiling,5.5,"w_reb",
                    poisson_bundle=poisson_models.get('rebounds'),features=ff)
                else: st.info("Train: `python3 predict_team.py --stat rebounds --gender B`")
            with prop_tabs[2]:
                if ast_median is not None: _edge_ui(ast_median,ast_floor,ast_ceiling,3.5,"w_ast",
                    poisson_bundle=poisson_models.get('assists'),features=ff)
                else: st.info("Train: `python3 predict_team.py --stat assists --gender B`")
            with prop_tabs[3]:
                if stl_median is not None: _edge_ui(stl_median,stl_floor,stl_ceiling,1.5,"w_stl",
                    poisson_bundle=poisson_models.get('steals'),features=ff)
                else: st.info("Train: `python3 predict_team.py --stat steals --gender B`")
            with prop_tabs[4]:
                if blk_median is not None: _edge_ui(blk_median,blk_floor,blk_ceiling,0.5,"w_blk",
                    poisson_bundle=poisson_models.get('blocks'),features=ff)
                else: st.info("Train: `python3 predict_team.py --stat blocks --gender B`")
            with prop_tabs[5]:
                if pm3_median is not None: _edge_ui(pm3_median,pm3_floor,pm3_ceiling,1.5,"w_3pm",
                    poisson_bundle=poisson_models.get('threepm'),features=ff)
                else: st.info("Train: `python3 predict_team.py --stat threepm --gender B`")


# ─────────────────────────────────────────────────────────────
# TAB 2: GAME SPREAD PREDICTOR
# ─────────────────────────────────────────────────────────────
with master_tab2:
    st.markdown("### 🏟️ Machine Learning Spread Predictor")
    if model_team is None:
        st.info("Train the WNBA team model: `python3 predict_matchup.py --gender B`")
    elif not current_team_stats:
        st.warning("Not enough team data yet.")
    else:
        all_teams_s = sorted(current_team_stats.keys())
        cg1,cg2 = st.columns(2)
        with cg1: away_team = st.selectbox("Away Team", all_teams_s, key="g_away_w")
        with cg2: home_team = st.selectbox("Home Team", all_teams_s, index=min(1,len(all_teams_s)-1), key="g_home_w")

        if st.button("Simulate Matchup", key="sim_w"):
            if away_team == home_team:
                st.warning("Select two different teams.")
            else:
                home_s = current_team_stats[home_team]
                away_s = current_team_stats[away_team]
                off_diff = home_s['adj_off_rtg'] - away_s['adj_off_rtg']
                def_diff = away_s['adj_def_rtg'] - home_s['adj_def_rtg']
                raw_feat = {
                    'net_rtg_diff': off_diff+def_diff, 'off_rtg_diff': off_diff,
                    'def_rtg_diff': def_diff,
                    'pace_diff':    home_s['ewma_pace']-away_s['ewma_pace'],
                    'rest_diff':    home_s['days_rest']-away_s['days_rest'],
                    'ewma_adj_off': home_s['adj_off_rtg'], 'ewma_adj_def': home_s['adj_def_rtg'],
                    'away_ewma_adj_off': away_s['adj_off_rtg'], 'away_ewma_adj_def': away_s['adj_def_rtg'],
                }
                feat_order = team_features or [
                    'net_rtg_diff','off_rtg_diff','def_rtg_diff','pace_diff','rest_diff',
                    'ewma_adj_off','ewma_adj_def','away_ewma_adj_off','away_ewma_adj_def',
                ]
                avail  = [f for f in feat_order if f in raw_feat]
                margin = model_team.predict(pd.DataFrame([[raw_feat[f] for f in avail]], columns=avail))[0]
                st.markdown("---")
                if margin > 0:
                    st.success(f"🔥 **{home_team} wins by {margin:.1f} pts.**")
                else:
                    st.info(f"🧊 **{away_team} wins by {abs(margin):.1f} pts.**")
                t1,t2,t3 = st.columns(3)
                t1.metric(f"{home_team} Adj Off", f"{home_s['adj_off_rtg']:.1f}",
                          delta=f"{home_s['adj_off_rtg']-away_s['adj_def_rtg']:.1f} Edge")
                t2.metric(f"{away_team} Adj Off", f"{away_s['adj_off_rtg']:.1f}",
                          delta=f"{away_s['adj_off_rtg']-home_s['adj_def_rtg']:.1f} Edge")
                t3.metric("Projected Pace", f"{(home_s['ewma_pace']+away_s['ewma_pace'])/2:.1f}")

                st.markdown("---")
                st.markdown("#### 🔢 Game Total Predictor")
                proj_pace  = (home_s['ewma_pace']+away_s['ewma_pace'])/2
                proj_total = (home_s['adj_off_rtg']+away_s['adj_off_rtg'])/2*(proj_pace/100)*2
                ou1,ou2 = st.columns(2)
                ou1.metric("AI Projected Total", f"{proj_total:.1f} pts")
                with ou2:
                    ou_line = st.number_input("Current O/U Line", min_value=130.0, max_value=220.0,
                                             value=165.0, step=0.5, key="ou_line_w")
                ou_edge = proj_total - ou_line
                if ou_edge > 3.0:   st.success(f"🔥 OVER: projects {proj_total:.1f} — {ou_edge:+.1f} above line.")
                elif ou_edge < -3.0: st.success(f"🧊 UNDER: projects {proj_total:.1f} — {abs(ou_edge):.1f} below line.")
                else:               st.warning(f"⚠️ PASS: {proj_total:.1f} too close to {ou_line}.")


# ─────────────────────────────────────────────────────────────
# TAB 3: PRIZEPICKS SLIP BUILDER
# ─────────────────────────────────────────────────────────────
with master_tab3:
    st.markdown("### 🎯 PrizePicks Slip Builder")
    st.caption("Add up to 6 picks. The AI tells you OVER, UNDER, or STAY AWAY.")

    if 'wnba_pp_picks' not in st.session_state:
        st.session_state.wnba_pp_picks = [{}]

    b1,b2,_ = st.columns([1,1,5])
    with b1:
        if st.button("➕ Add Pick", key="wnba_add", disabled=len(st.session_state.wnba_pp_picks)>=6):
            st.session_state.wnba_pp_picks.append({}); st.rerun()
    with b2:
        if st.button("🗑️ Clear Slip", key="wnba_clear"):
            st.session_state.wnba_pp_picks = [{}]; st.rerun()

    all_players_pp   = [""]+sorted(df['player_name'].unique())
    all_opponents_pp = ["(Any / Unknown)"]+sorted(df['opponent'].unique())
    _STAT_MODELS = {
        'PTS': (model_low,     model_mid,     model_high,     player_features),
        'REB': (model_reb_low, model_reb_mid, model_reb_high, reb_features),
        'AST': (model_ast_low, model_ast_mid, model_ast_high, ast_features),
        'STL': (model_stl_low, model_stl_mid, model_stl_high, stl_features),
        'BLK': (model_blk_low, model_blk_mid, model_blk_high, blk_features),
        '3PM': (model_3pm_low, model_3pm_mid, model_3pm_high, threepm_features),
    }
    _COMBO_MAP = {'PRA':['PTS','REB','AST'],'PR':['PTS','REB'],'PA':['PTS','AST'],'RA':['REB','AST']}
    _DEFAULTS  = {'PTS':14.5,'REB':5.5,'AST':3.5,'STL':1.5,'BLK':0.5,'3PM':1.5,
                  'PRA':23.5,'PR':19.5,'PA':17.5,'RA':8.5}
    _ALL_STATS = ['PTS','REB','AST','STL','BLK','3PM','PRA','PR','PA','RA']

    slip_results = []
    to_delete    = None

    for idx in range(len(st.session_state.wnba_pp_picks)):
        st.markdown("---")
        hdr_col, del_col = st.columns([11,1])
        with hdr_col: st.markdown(f"**Pick {idx+1}**")
        with del_col:
            if st.button("✕", key=f"wnba_del_{idx}"): to_delete = idx

        c1,c2,c3,c4 = st.columns([3,1,1,2])
        with c1: player  = st.selectbox("Player",   all_players_pp, key=f"wnba_p_{idx}")
        with c2: stat    = st.selectbox("Stat",      _ALL_STATS,     key=f"wnba_s_{idx}")
        with c3: line    = st.number_input("PP Line", value=_DEFAULTS[stat], step=0.5, key=f"wnba_l_{idx}")
        with c4:
            opp_sel  = st.selectbox("Opponent (opt)", all_opponents_pp, key=f"wnba_o_{idx}")
            opponent = "" if opp_sel == "(Any / Unknown)" else opp_sel

        if not player:
            st.caption("← Select a player to see the edge.")
            continue

        p_data = df[df['player_name']==player]
        if len(p_data) < 5:
            st.warning(f"⚠️ {player}: fewer than 5 games in database.")
            continue

        is_combo = stat in _COMBO_MAP
        if not is_combo and stat not in _STAT_MODELS:
            st.warning(f"Unknown stat: {stat}"); continue
        if not is_combo:
            m_low,m_mid,m_high,feat_list = _STAT_MODELS[stat]
            if m_mid is None:
                st.info(f"No {stat} model. Run: `python3 predict_team.py --stat {stat.lower()} --gender B`")
                continue

        try:
            feats = get_live_features(p_data, opponent, df, sport='WNBA')
            if is_combo:
                proj_floor  = sum(_predict(_STAT_MODELS[s][0],feats,_STAT_MODELS[s][3]) or 0 for s in _COMBO_MAP[stat])
                proj_median = sum(_predict(_STAT_MODELS[s][1],feats,_STAT_MODELS[s][3]) or 0 for s in _COMBO_MAP[stat])
                proj_ceil   = sum(_predict(_STAT_MODELS[s][2],feats,_STAT_MODELS[s][3]) or 0 for s in _COMBO_MAP[stat])
            else:
                proj_floor  = _predict(m_low, feats, feat_list)
                proj_median = _predict(m_mid, feats, feat_list)
                proj_ceil   = _predict(m_high,feats, feat_list)

            edge = proj_median - line
            if proj_floor > line:    signal,color = "🔥 STRONG OVER","success"
            elif edge > 1.5:         signal,color = "📈 OVER","success"
            elif proj_ceil < line:   signal,color = "🧊 STRONG UNDER","success"
            elif edge < -1.5:        signal,color = "📉 UNDER","success"
            elif edge > 0:           signal,color = "⚠️ LEAN OVER","warning"
            elif edge < 0:           signal,color = "⚠️ LEAN UNDER","warning"
            else:                    signal,color = "🚫 STAY AWAY","warning"

            # Mark elite scorers — underestimation risk on points lines
            _slip_elite = stat == 'PTS' and _is_elite_scorer(player, df[df['player_name']==player], elite_pts_threshold)
            if _slip_elite:
                signal = "⭐ " + signal

            # P(hit) from Poisson model — actual calibrated probability, not a normalized edge metric.
            _STAT_TO_POISSON = {
                'PTS': 'points', 'REB': 'rebounds', 'AST': 'assists',
                'STL': 'steals', 'BLK': 'blocks',   '3PM': 'threepm',
            }
            p_hit_display = None
            if not is_combo:
                _p_bun = poisson_models.get(_STAT_TO_POISSON.get(stat, ""))
                if _p_bun is not None:
                    _mu, _sigma = predict_mu_sigma(_p_bun, feats)
                    if _mu is not None:
                        _po, _pu, _ = pick_ev(_mu, line, _sigma)
                        p_hit_display = f"{(_po if edge >= 0 else _pu):.1%}"

            r1,r2,r3,r4,r5 = st.columns(5)
            r1.metric(f"🎯 {stat} Proj", f"{proj_median:.1f}")
            r2.metric("🧊 Floor",        f"{proj_floor:.1f}")
            r3.metric("🔥 Ceiling",      f"{proj_ceil:.1f}")
            r4.metric("Edge vs Line",    f"{edge:+.1f}")
            if p_hit_display:
                r5.metric("P(hit)",      p_hit_display)

            conf_part = f"P(hit): **{p_hit_display}**" if p_hit_display else f"edge {edge:+.1f}"
            msg = f"{signal} &nbsp;·&nbsp; **{player}** {stat} {line} &nbsp;|&nbsp; Proj **{proj_median:.1f}** &nbsp;|&nbsp; {conf_part}"
            if color == "success": st.success(msg)
            else:                  st.warning(msg)

            slip_results.append({'Player':player,'Stat':stat,'PP Line':line,
                                 'Projection':round(proj_median,1),'Floor':round(proj_floor,1),
                                 'Ceiling':round(proj_ceil,1),'Edge':f"{edge:+.1f}",
                                 'Signal':signal,'P(hit)':p_hit_display or "—",
                                 'Elite':_slip_elite})
        except Exception as e:
            st.error(f"Error projecting {player}: {e}")

    if to_delete is not None:
        st.session_state.wnba_pp_picks.pop(to_delete); st.rerun()

    if len(slip_results) >= 2:
        st.markdown("---")
        st.markdown("### 📋 Full Slip Summary")
        st.dataframe(pd.DataFrame(slip_results), use_container_width=True, hide_index=True)

        # ── Pick'em Slip EV ────────────────────────────────────────────────────
        # PrizePicks Power Play payouts (no-vig, picks must ALL hit)
        _PP_PAYOUTS = {2: 3.0, 3: 5.0, 4: 10.0, 5: 20.0, 6: 40.0}
        n_legs = len(slip_results)
        payout = _PP_PAYOUTS.get(n_legs)

        # Collect raw P(hit) floats — only legs where Poisson model ran
        _phit_vals = []
        for r in slip_results:
            ph = r.get('P(hit)', '—')
            if ph and ph != '—':
                try:
                    _phit_vals.append(float(ph.strip('%')) / 100)
                except ValueError:
                    pass

        if payout and _phit_vals:
            # Conservative: assume correlation 0 (independence) between different-team picks
            p_slip_indep = 1.0
            for ph in _phit_vals:
                p_slip_indep *= ph
            slip_ev = round(p_slip_indep * payout - 1, 4)

            # Correlated legs (same team) reduce true P(slip) — flag but still show
            n_with_model = len(_phit_vals)
            n_total = n_legs
            ev_color = "green" if slip_ev > 0 else "red"

            se1, se2, se3, se4 = st.columns(4)
            se1.metric(f"Payout ({n_legs}-pick)", f"{payout}x")
            se2.metric("P(all hit)", f"{p_slip_indep:.1%}" if n_with_model == n_total else f"~{p_slip_indep:.1%}*")
            se3.metric("Slip EV", f"{slip_ev:+.3f}")
            se4.metric("Legs w/ Model", f"{n_with_model}/{n_total}")

            if slip_ev > 0:
                st.success(f"✅ **+EV slip** — P(all hit) {p_slip_indep:.1%} × {payout}x payout = **{slip_ev:+.3f} EV per unit**")
            else:
                st.warning(f"⚠️ **-EV slip** — P(all hit) {p_slip_indep:.1%} × {payout}x payout = **{slip_ev:+.3f} EV** · Consider dropping weak legs.")

            if n_with_model < n_total:
                st.caption(f"* {n_total - n_with_model} leg(s) missing Poisson model — P(slip) is a lower bound.")
        elif payout is None:
            st.info(f"PrizePicks supports 2–6 pick slips. Current slip: {n_legs} picks.")

        strong = [r for r in slip_results if "STRONG" in r['Signal']]
        avoid  = [r for r in slip_results if "STAY AWAY" in r['Signal'] or "LEAN" in r['Signal']]
        elite_legs = [r for r in slip_results if r.get('Elite')]
        if strong:
            st.success("🔒 **Lock picks:** "+" · ".join(
                f"{r['Player']} {r['Stat']} {'OVER' if '+' in r['Edge'] else 'UNDER'} {r['PP Line']}"
                for r in strong))
        if avoid:
            st.warning("⚠️ **Consider removing:** "+" · ".join(f"{r['Player']} {r['Stat']}" for r in avoid))
        if elite_legs:
            names = ", ".join(r['Player'] for r in elite_legs)
            st.info(
                f"⭐ **Elite scorer adjustment** — {names}: model may underestimate by ~1–2 pts "
                f"(regression-to-mean). The projection above does NOT include this adjustment. "
                f"Manually add 1–2 pts when evaluating these legs."
            )

        # Correlation check
        st.markdown("---")
        st.markdown("#### 🔗 Correlation Risk")
        from collections import defaultdict
        player_teams: dict = {}
        for r in slip_results:
            rows = df[df['player_name']==r['Player']]['team_name']
            if not rows.empty: player_teams[r['Player']] = rows.iloc[-1]
        team_to_players: dict = defaultdict(list)
        for plyr, team in player_teams.items(): team_to_players[team].append(plyr)
        corr_found = False
        for team, players_on_team in team_to_players.items():
            if len(players_on_team) >= 2:
                corr_found = True
                st.warning(f"⚠️ CORRELATION: {' and '.join(players_on_team)} are teammates ({team}).")
        if not corr_found:
            st.success("✅ No teammate correlation — picks are from different teams.")


# ─────────────────────────────────────────────────────────────
# TAB 4: BET TRACKER
# ─────────────────────────────────────────────────────────────
with master_tab4:
    st.markdown("### Bet Tracker — Persistent Bankroll Management")

    with st.expander("Log New Bet", expanded=True):
        bc1,bc2,bc3 = st.columns(3)
        with bc1:
            bt_player = st.text_input("Player", placeholder="e.g. Caitlin Clark", key="bt_player_w")
            bt_stat   = st.selectbox("Stat", ["PTS","REB","AST","STL","BLK","3PM","Spread","Total","Other"], key="bt_stat_w")
        with bc2:
            bt_line = st.number_input("Line",  value=14.5, step=0.5, key="bt_line_w")
            bt_side = st.radio("Side", ["OVER","UNDER"], horizontal=True, key="bt_side_w")
        with bc3:
            bt_odds  = st.number_input("American Odds", value=-110, step=5, key="bt_odds_w")
            bt_stake = st.number_input("Stake ($)", min_value=0.01, value=10.0, step=1.0, key="bt_stake_w")
        bt_result  = st.radio("Result",["Pending","Win","Loss","Push"], horizontal=True, key="bt_result_w")
        bt_closing = st.number_input("Closing Line (for CLV)", value=bt_line, step=0.5, key="bt_closing_w")

        if st.button("Log Bet", key="bt_log_w"):
            if not bt_player.strip():
                st.error("Enter a player name.")
            else:
                if bt_result == "Win":
                    pnl = bt_stake*(100/abs(bt_odds)) if bt_odds<0 else bt_stake*(bt_odds/100)
                elif bt_result == "Loss":
                    pnl = -bt_stake
                else:
                    pnl = 0.0
                clv = (bt_closing-bt_line) if bt_side=="OVER" else (bt_line-bt_closing) if bt_closing!=bt_line else None
                save_bet({'bet_id':str(uuid.uuid4()),'logged_at':datetime.now().strftime('%Y-%m-%d %H:%M'),
                          'sport':'WNBA','player':bt_player.strip(),'stat':bt_stat,'line':bt_line,
                          'side':bt_side,'odds':bt_odds,'stake':bt_stake,'result':bt_result,
                          'pnl':round(pnl,2),'closing_line':bt_closing if bt_closing!=bt_line else None,'clv':clv})
                st.success(f"Logged: {bt_player.strip()} {bt_stat} {bt_side} {bt_line} — {bt_result}")
                st.rerun()

    log_df = load_bet_log()
    pending_df = log_df[log_df['result']=='Pending'] if not log_df.empty else pd.DataFrame()
    if not pending_df.empty:
        with st.expander("Update Pending Bet", expanded=False):
            pending_labels = [f"{r['player']} {r['stat']} {r['side']} {r['line']} ({r['logged_at']})"
                              for _,r in pending_df.iterrows()]
            sel_label = st.selectbox("Select pending bet", pending_labels, key="upd_sel_w")
            sel_idx   = pending_labels.index(sel_label)
            sel_id    = pending_df['bet_id'].tolist()[sel_idx]
            sel_row   = pending_df.iloc[sel_idx]
            upd_result  = st.radio("New Result",["Win","Loss","Push"], horizontal=True, key="upd_result_w")
            upd_closing = st.number_input("Closing Line", value=float(sel_row['line']), step=0.5, key="upd_closing_w")
            if st.button("Update Bet", key="upd_submit_w"):
                stake,odds = float(sel_row['stake']),int(sel_row['odds'])
                upd_pnl   = stake*(100/abs(odds)) if upd_result=="Win" and odds<0 else \
                            stake*(odds/100) if upd_result=="Win" else \
                            -stake if upd_result=="Loss" else 0.0
                upd_clv   = (upd_closing-float(sel_row['line'])) if sel_row['side']=="OVER" else \
                            (float(sel_row['line'])-upd_closing)
                update_bet_result(sel_id, upd_result, round(upd_pnl,2), upd_closing, round(upd_clv,2))
                st.success(f"Updated: {upd_result}, P&L ${upd_pnl:+.2f}"); st.rerun()

    log_df = load_bet_log()
    if log_df.empty:
        st.info("No bets logged yet.")
    else:
        display_cols = ['logged_at','player','stat','line','side','odds','stake','result','pnl','closing_line','clv']
        avail_cols   = [c for c in display_cols if c in log_df.columns]
        display_df   = log_df[avail_cols].rename(columns={
            'logged_at':'Date','player':'Player','stat':'Stat','line':'Line','side':'Side',
            'odds':'Odds','stake':'Stake','result':'Result','pnl':'P&L',
            'closing_line':'Closing Line','clv':'CLV'})
        def _pnl_color(val):
            if pd.isna(val): return 'color:#aaaaaa'
            return 'color:#7fff7f' if val>0 else 'color:#ff7f7f' if val<0 else 'color:#aaaaaa'
        styled = display_df.style
        if 'P&L' in display_df.columns: styled = styled.map(_pnl_color, subset=['P&L'])
        if 'CLV' in display_df.columns: styled = styled.map(_pnl_color, subset=['CLV'])
        st.dataframe(styled, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("#### Performance Summary")
        settled      = log_df[log_df['result'].isin(['Win','Loss'])]
        total_bets   = len(log_df)
        settled_bets = len(settled)
        wins         = int((settled['result']=='Win').sum())
        losses       = int((settled['result']=='Loss').sum())
        win_rate     = wins/settled_bets*100 if settled_bets>0 else 0.0
        total_staked = float(log_df['stake'].sum())
        total_pnl    = float(log_df['pnl'].sum())
        roi          = total_pnl/total_staked*100 if total_staked>0 else 0.0
        unit_size    = float(log_df['stake'].mean()) if total_bets>0 else 1.0
        units_net    = total_pnl/unit_size if unit_size>0 else 0.0
        sm1,sm2,sm3,sm4 = st.columns(4)
        sm1.metric("Total Bets",     f"{total_bets} ({settled_bets} settled)")
        sm2.metric("Win Rate",       f"{win_rate:.1f}%", delta=f"{wins}W – {losses}L")
        sm3.metric("Net P&L",        f"${total_pnl:+.2f}", delta=f"ROI {roi:+.1f}%")
        sm4.metric("Units Won/Lost", f"{units_net:+.2f}u")
        if total_pnl > 0: st.success(f"You're up ${total_pnl:.2f} ({roi:+.1f}% ROI).")
        elif total_pnl < 0: st.warning(f"You're down ${abs(total_pnl):.2f} ({roi:.1f}% ROI).")

        exp_col,clr_col = st.columns([2,1])
        with exp_col:
            st.download_button("Export Bets to CSV",
                display_df.to_csv(index=False).encode(),
                file_name=f"wnba_bets_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv", key="bt_export_w")
        with clr_col:
            if st.button("Clear All WNBA Bets", key="bt_clear_w"):
                with _db_conn() as conn:
                    conn.execute("DELETE FROM bet_log WHERE sport='WNBA'")
                st.rerun()


# ─────────────────────────────────────────────────────────────
# TAB 5: TONIGHT'S SLATE
# ─────────────────────────────────────────────────────────────
with master_tab5:
    st.markdown("### Tonight's WNBA Slate")
    st.caption("Players from tonight's games with live projections, B2B flags, and pace alerts.")

    slate        = fetch_tonights_slate()
    wnba_injuries = fetch_wnba_injuries()

    if not slate:
        st.info("No WNBA games today or slate not yet posted.")
    else:
        tonight_teams  = set()
        game_opponents: dict = {}
        game_is_home:   dict = {}
        for g in slate:
            tonight_teams.add(g['home']); tonight_teams.add(g['away'])
            game_opponents[g['home']] = g['away']; game_opponents[g['away']] = g['home']
            game_is_home[g['home']]   = 1;         game_is_home[g['away']]   = 0

        game_summaries = ", ".join(g['away']+" @ "+g['home'] for g in slate)
        st.markdown(f"**{len(slate)} game(s) tonight** — {game_summaries}")

        filter_teams = st.multiselect("Filter by team", sorted(tonight_teams), key="slate_team_filter_w")
        sort_by      = st.selectbox("Sort by", ["Proj Pts","Proj Reb","Proj Ast","Proj PRA"], key="slate_sort_w")
        active_teams = filter_teams if filter_teams else sorted(tonight_teams)

        slate_rows = []
        for team in active_teams:
            team_rows = df[df['current_team']==team]
            if team_rows.empty: continue
            opponent        = game_opponents.get(team,"")
            is_home_tonight = game_is_home.get(team,1)
            for player in team_rows['player_name'].unique():
                inj_status = wnba_injuries.get(player,"")
                if inj_status.lower() in ('out','doubtful'): continue
                p_data = df[df['player_name']==player]
                if len(p_data) < 5: continue
                try:
                    feats = get_live_features(p_data, opponent, df, sport='WNBA')
                    feats['is_home'] = is_home_tonight
                    proj_pts = _predict(model_mid,     feats, player_features)
                    proj_reb = _predict(model_reb_mid, feats, reb_features)
                    proj_ast = _predict(model_ast_mid, feats, ast_features)
                    proj_pra = (proj_pts+proj_reb+proj_ast) if all(x is not None for x in [proj_pts,proj_reb,proj_ast]) else None
                    is_b2b       = feats.get('is_b2b',0)
                    opp_pace_val = feats.get('opp_pace',95.0)
                    pace_alert   = "Fast" if opp_pace_val>100 else "Slow" if opp_pace_val<88 else ""
                    slate_rows.append({
                        'Player':   player, 'Team': team, 'Opponent': opponent,
                        'Status':   inj_status if inj_status else "Active",
                        '⭐':       "⭐" if _is_elite_scorer(player, p_data, elite_pts_threshold) else "",
                        'Proj Pts': round(proj_pts,1) if proj_pts is not None else None,
                        'Proj Reb': round(proj_reb,1) if proj_reb is not None else None,
                        'Proj Ast': round(proj_ast,1) if proj_ast is not None else None,
                        'Proj PRA': round(proj_pra,1) if proj_pra is not None else None,
                        'B2B':      "Yes" if is_b2b else "",
                        'Pace Alert': pace_alert,
                    })
                except Exception:
                    continue

        if not slate_rows:
            st.warning("No projectable players found. Ensure WNBA data is seeded.")
        else:
            slate_df = pd.DataFrame(slate_rows)
            sort_col = {"Proj Pts":"Proj Pts","Proj Reb":"Proj Reb",
                        "Proj Ast":"Proj Ast","Proj PRA":"Proj PRA"}.get(sort_by,"Proj Pts")
            if sort_col in slate_df.columns:
                slate_df = slate_df.sort_values(sort_col, ascending=False, na_position='last')
            st.dataframe(slate_df, use_container_width=True, hide_index=True)
            st.caption(
                f"{len(slate_df)} players projected across {len(active_teams)} teams. "
                f"⭐ = top-20% WNBA scorer (≥ {elite_pts_threshold:.1f} pts/g) — "
                f"model may underestimate these players by ~1–2 pts."
            )
