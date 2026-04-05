import streamlit as st
import pandas as pd
import sqlite3
import joblib
from datetime import datetime
import numpy as np
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grade import save_prediction
from tournament_utils import (
    is_tournament_period, is_conference_tourney_period,
    get_tournament_game_flag, adjust_tournament_prediction,
    get_tournament_context_message, get_team_conference
)

st.set_page_config(page_title="FMR PLYR | NCAA Edge Engine", page_icon="🎯", layout="wide")

# Get the absolute path to the main folder so the database never gets lost
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)

# ==========================================
# 1. PIPELINE: DATA INGESTION & WASHING
# ==========================================
@st.cache_data(ttl=3600)
def load_db_data(gender: str = None):
    """Load player logs. gender='W' or 'M' filters to that sport; None loads all."""
    db_path = os.path.join(ROOT_DIR, "ncaa_wbk_props.db")
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM player_logs", conn)
    conn.close()
    if gender and 'gender' in df.columns:
        df = df[df['gender'] == gender.upper()].copy()

    df['player_name'] = df['player_name'].str.strip()
    df['team_name'] = df['team_name'].str.strip()
    df['opponent'] = df['opponent'].str.strip()
    df['player_name'] = df['player_name'].str.replace("’", "'")

    team_cleaner = {
        "Alabama Crimson Tide": "Alabama",
        "Charlotte 49ers": "Charlotte",
        "Cincinnati Bearcats": "Cincinnati",
        "Clemson Tigers": "Clemson",
        "Coastal Carolina Chanticleers": "Coastal Carolina",
        "Colorado Buffaloes": "Colorado",
        "Columbia Lions": "Columbia",
        "Cornell Big Red": "Cornell",
        "Creighton Bluejays": "Creighton",
        "Drexel Dragons": "Drexel",
        "Duke Blue Devils": "Duke",
        "Florida Gators": "Florida",
        "Georgia Bulldogs": "Georgia",
        "Hampton Lady Pirates": "Hampton",
        "Houston Cougars": "Houston",
        "Sam Houston Bearkats": "Sam Houston",
        "Illinois State Redbirds": "Illinois St.",
        "Indiana Hoosiers": "Indiana",
        "Kansas Jayhawks": "Kansas",
        "Kentucky Wildcats": "Kentucky",
        "Lindenwood Lions": "Lindenwood",
        "Little Rock Trojans": "Little Rock",
        "Louisville Cardinals": "Louisville",
        "LSU Tigers": "LSU",
        "Marquette Golden Eagles": "Marquette",
        "Maryland Terrapins": "Maryland",
        "Michigan State Spartans": "Michigan State",
        "Michigan Wolverines": "Michigan",
        "Minnesota Golden Gophers": "Minnesota",
        "Missouri State Bears": "Missouri St.",
        "Missouri Tigers": "Missouri",
        "Monmouth Hawks": "Monmouth",
        "NC State Wolfpack": "NC State",
        "Nebraska Cornhuskers": "Nebraska",
        "North Carolina Tar Heels": "North Carolina",
        "North Texas Mean Green": "North Texas",
        "Northeastern Huskies": "Northeastern",
        "Northwestern Wildcats": "Northwestern",
        "Notre Dame Fighting Irish": "Notre Dame",
        "Oklahoma Sooners": "Oklahoma",
        "Oklahoma State Cowgirls": "Oklahoma St.",
        "Ole Miss Rebels": "Ole Miss",
        "Oregon Ducks": "Oregon",
        "Penn State Nittany Lions": "Penn State",
        "Pittsburgh Panthers": "Pittsburgh",
        "Princeton Tigers": "Princeton",
        "Providence Friars": "Providence",
        "South Carolina Gamecocks": "South Carolina",
        "Stanford Cardinal": "Stanford",
        "Stony Brook Seawolves": "Stony Brook",
        "Syracuse Orange": "Syracuse",
        "Tennessee Lady Volunteers": "Tennessee",
        "Texas A&M Aggies": "Texas A&M",
        "Texas Longhorns": "Texas",
        "Texas Tech Lady Raiders": "Texas Tech",
        "Towson Tigers": "Towson",
        "Tulane Green Wave": "Tulane",
        "UCLA Bruins": "UCLA",
        "UConn Huskies": "UConn",
        "USC Trojans": "USC",
        "UT Martin Skyhawks": "UT Martin",
        "Utah Utes": "Utah",
        "Vanderbilt Commodores": "Vanderbilt",
        "Villanova Wildcats": "Villanova",
        "Virginia Cavaliers": "Virginia",
        "Virginia Tech Hokies": "Virginia Tech",
        "Wake Forest Demon Deacons": "Wake Forest",
        "Washington Adventist Shock": "Washington Adventist",
        "Washington Huskies": "Washington",
        "West Virginia Mountaineers": "West Virginia",
        "William & Mary Tribe": "William & Mary",
        "William Peace Pacers": "William Peace",
        "Wisconsin Badgers": "Wisconsin",
        "Xavier Musketeers": "Xavier",
        "Coppin State Eagles": "Coppin State",
        "coppin state": "Coppin State",
        "Baylor Bears": "Baylor",
        "UTSA Roadrunner": "UTSA",
        "TCU Horned Frogs": "TCU", 
        "Mississippi State Bulldogs": "Mississippi St",
        "SMU Mustangs": "SMU",
    }

    df['team_name'] = df['team_name'].replace(team_cleaner)
    df['opponent'] = df['opponent'].replace(team_cleaner)

    player_cleaner = {
        "Nakia Cheathman": "Nakia Cheatham",
        "Mariona Cos Morales": "Mariona Cos-Morales",
        "Ciera Pearson": "Cierra Pearson",
        "Aver Rogers": "Avery Rogers",
        "Debora Dos Santos": "Debora Reis Dos Santos",
        "Phoenix Stotjin": "Phoenix Stotijn",
        "Flau'Jae Johnson": "Flau'jae Johnson",
        "Jovana Nikolic": "Jovana Nikolić",
        "Meja JÃ€gerskog": "Meja Jägerskog",
        "Lemyiah Harris": "Iemyiah Harris",
        "Ja-Siiyah Holmes": "Ja'Siiyah Holmes",
        "JÃºlia Puente-Valverde": "Júlia Puente-Valverde",
        "Angela Dugalic": "Angela Dugalić",
        "Blanca Quinonez": "Blanca Quiñonez",
        "Jordan Grenn-Wallace": "Jordan Green-Wallace",
        "J. Watkins": "JuJu Watkins",
        "F. Johnson": "Flau'jae Johnson",
        "A. Morrow": "Aneesah Morrow",
        "H. Hidalgo": "Hannah Hidalgo",
        "P. Bueckers": "Paige Bueckers"
    }

    df['player_name'] = df['player_name'].replace(player_cleaner)
    
    df['game_date'] = pd.to_datetime(df['game_date'])
    df = df.sort_values(by=['player_name', 'game_date']).reset_index(drop=True)
    
    return df

@st.cache_data(ttl=3600)
def build_team_database(df, gender: str = None):
    """Calculates current Adjusted EWMA Ratings and Days Rest for all teams.
    gender filters to W or M — prevents cross-gender team rating contamination.
    """
    if gender and 'gender' in df.columns:
        df = df[df['gender'] == gender.upper()].copy()
    df['clean_opponent'] = df['opponent'].str.replace('@', '').str.replace('vs', '').str.strip()
    
    team_games = df.groupby(['game_id', 'game_date', 'team_name', 'clean_opponent']).agg(
        team_pts=('points', 'sum'), team_fga=('fga', 'sum'), team_fta=('fta', 'sum'), team_tov=('tov', 'sum')
    ).reset_index()
    
    team_games['possessions'] = team_games['team_fga'] + (0.44 * team_games['team_fta']) + team_games['team_tov']
    team_games['raw_off_rtg'] = (team_games['team_pts'] / team_games['possessions']) * 100
    
    opp_stats = team_games[['game_id', 'team_name', 'team_pts', 'raw_off_rtg']].rename(
        columns={'team_name': 'clean_opponent', 'team_pts': 'opp_pts', 'raw_off_rtg': 'raw_def_rtg'}
    )
    
    team_games = pd.merge(team_games, opp_stats, on=['game_id', 'clean_opponent'], how='inner')
    team_games = team_games.sort_values(by=['team_name', 'game_date']).reset_index(drop=True)
    
    league_avg_rtg = team_games['raw_off_rtg'].mean()
    
    team_games['opp_rolling_off'] = team_games.groupby('clean_opponent')['raw_off_rtg'].transform(lambda x: x.ewm(span=5, adjust=False).mean().shift(1)).fillna(league_avg_rtg)
    team_games['opp_rolling_def'] = team_games.groupby('clean_opponent')['raw_def_rtg'].transform(lambda x: x.ewm(span=5, adjust=False).mean().shift(1)).fillna(league_avg_rtg)
    
    team_games['adj_off_rtg'] = team_games['raw_off_rtg'] + (league_avg_rtg - team_games['opp_rolling_def'])
    team_games['adj_def_rtg'] = team_games['raw_def_rtg'] + (league_avg_rtg - team_games['opp_rolling_off'])

    current_stats = {}
    for team, t_data in team_games.groupby('team_name'):
        # FIX: for current-state ratings we intentionally do NOT shift —
        # we want the most recent game included since we are predicting the NEXT game.
        # shift(1) is only needed during training to avoid leakage on historical rows.
        ewma_adj_off = t_data['adj_off_rtg'].ewm(span=5, adjust=False).mean().iloc[-1]
        ewma_adj_def = t_data['adj_def_rtg'].ewm(span=5, adjust=False).mean().iloc[-1]
        ewma_pace    = t_data['possessions'].ewm(span=5, adjust=False).mean().iloc[-1]
        
        last_game_date = t_data['game_date'].iloc[-1]
        days_rest = min((datetime.now() - last_game_date).days, 7) # Cap rest at 7 days
        
        current_stats[team] = {
            'adj_off_rtg': ewma_adj_off,
            'adj_def_rtg': ewma_adj_def,
            'ewma_pace': ewma_pace,
            'days_rest': days_rest
        }
    return current_stats

# ==========================================
# 2. PIPELINE: THE AI MODELS
# ==========================================
def _unpack(bundle):
    """Unpack a {model, features} bundle or fall back to plain model."""
    if isinstance(bundle, dict):
        return bundle['model'], bundle['features']
    return bundle, None

def _try_load(path):
    """Load a joblib file if it exists, return (None, None) if missing."""
    try:
        return _unpack(joblib.load(path))
    except FileNotFoundError:
        return None, None

@st.cache_resource
def load_models():
    R = ROOT_DIR

    def _load_trio(prefix):
        """Load floor/median/ceiling bundle for one gender+stat prefix."""
        fl, fl_f = _try_load(os.path.join(R, f'{prefix}_floor_model.joblib'))
        md, md_f = _try_load(os.path.join(R, f'{prefix}_median_model.joblib'))
        ce, ce_f = _try_load(os.path.join(R, f'{prefix}_ceiling_model.joblib'))
        return fl, md, ce, fl_f   # feature list is the same across quantiles

    # Points models (backwards-compat fallback to old names)
    w_pts = _load_trio('fmr_plyr_w')
    m_pts = _load_trio('fmr_plyr_m')
    if w_pts[0] is None:
        w_pts = _load_trio('fmr_plyr')  # legacy filenames

    # Rebounds models
    w_reb = _load_trio('fmr_plyr_w_reb')
    m_reb = _load_trio('fmr_plyr_m_reb')

    # Assists models
    w_ast = _load_trio('fmr_plyr_w_ast')
    m_ast = _load_trio('fmr_plyr_m_ast')

    # Team spread model (gender-specific, falls back to shared)
    team_model_w, team_features_w = _try_load(os.path.join(R, 'fmr_plyr_w_team_model.joblib'))
    team_model_m, team_features_m = _try_load(os.path.join(R, 'fmr_plyr_m_team_model.joblib'))
    if team_model_w is None:
        team_model_w, team_features_w = _try_load(os.path.join(R, 'fmr_plyr_team_model.joblib'))
    if team_model_m is None:
        team_model_m, team_features_m = (None, None)  # don't fall back to W — rating scales differ

    return {
        'W': {'pts': w_pts, 'reb': w_reb, 'ast': w_ast,
              'team': (team_model_w, team_features_w)},
        'M': {'pts': m_pts, 'reb': m_reb, 'ast': m_ast,
              'team': (team_model_m, team_features_m)},
    }

# ==========================================
# 3. HELPER FUNCTIONS (Critical for Player Props!)
# ==========================================
def calc_implied_prob(odds: int) -> float:
    if odds == 0: return 0.0
    if odds < 0: return (abs(odds) / (abs(odds) + 100)) * 100
    else: return (100 / (odds + 100)) * 100

# FIX (Task 4): gender-specific fallbacks — NCAAW team avg ~65, NCAAM ~77.
# A single 65.0 was biasing NCAAM projections downward for unknown opponents.
_DEFENSE_FALLBACK = {'W': 65.0, 'M': 77.0, 'B': 18.0}

def get_opponent_defense(opponent_name, df, gender='W'):
    games = df[df['opponent'] == opponent_name]
    if games.empty:
        return _DEFENSE_FALLBACK.get(gender, 65.0)
    return float(games.groupby('game_id')['points'].sum().tail(5).mean())

def get_opponent_defense_vs_position(opponent_name, position, df, gender='W'):
    if 'position' not in df.columns or pd.isna(position) or not position:
        return get_opponent_defense(opponent_name, df, gender=gender)
    games = df[(df['opponent'] == opponent_name) & (df['position'] == position)]
    if games.empty:
        return get_opponent_defense(opponent_name, df, gender=gender)
    return float(games.groupby('game_id')['points'].sum().tail(5).mean())

def get_live_features(p_data, opponent_name, df_full, manual_mins=None, gender='W'):
    p_data = p_data.sort_values('game_date').copy()

    # FIX (Task 2): No shift(1) here — inference correctly uses full history because
    # we are predicting a future game, not a past one. The EWMA at iloc[-1] includes
    # the most recent game, which is appropriate pre-game context.
    p_data['ewma_pts']  = p_data['points'].ewm(span=5, adjust=False).mean()
    p_data['ewma_mins'] = p_data['minutes'].ewm(span=5, adjust=False).mean()
    p_data['ewma_fga']  = p_data['fga'].ewm(span=5, adjust=False).mean()

    last_game = p_data.iloc[-1]
    last_5    = p_data.tail(5)
    last_3    = p_data.tail(3)

    pts_std = last_5['points'].std()
    if pd.isna(pts_std): pts_std = 0.0

    # FIX (Task 3): use inter-game diff and cap at 10 to match training distribution.
    # datetime.now() was returning 200+ days off-season, a value the model never saw.
    if len(p_data) >= 2:
        days_rest = min(int((p_data.iloc[-1]['game_date'] - p_data.iloc[-2]['game_date']).days), 10)
    else:
        days_rest = 3  # default for first game, matches features.py

    # is_home: read from DB column, fall back to 1 if unknown
    opp_games = df_full[(df_full['player_name'] == p_data.iloc[0]['player_name']) &
                        (df_full['opponent'] == opponent_name)]
    if not opp_games.empty and 'is_home' in opp_games.columns:
        is_home = int(opp_games.sort_values('game_date').iloc[-1]['is_home'])
    else:
        is_home = 1
    team_name = p_data.iloc[0]['team_name'] if 'team_name' in p_data.columns else ''
    if get_tournament_game_flag(team_name, str(opponent_name), gender=gender) == 1:
        is_home = 0

    player_position = p_data.iloc[0]['position'] if 'position' in p_data.columns else None
    opp_def_rating  = get_opponent_defense_vs_position(
        opponent_name, player_position, df_full, gender=gender
    )

    # Extended features (Task 1)
    pts_last_3  = float(last_3['points'].mean())
    mins_last_3 = max(float(last_3['minutes'].mean()), 1.0)
    pts_last_5  = float(last_5['points'].mean())
    mins_last_5 = max(float(last_5['minutes'].mean()), 1.0)
    fta_last_3  = float(last_3['fta'].mean())  if 'fta'  in last_3.columns else 0.0
    tov_last_3  = float(last_3['tov'].mean())  if 'tov'  in last_3.columns else 0.0
    fga_last_3  = float(last_3['fga'].mean())  if 'fga'  in last_3.columns else 0.0

    usg_proxy    = (fga_last_3 + 0.44 * fta_last_3 + tov_last_3) / (mins_last_3 + 1.0)
    volume_proxy = usg_proxy * mins_last_3
    form_trend   = (pts_last_3 / mins_last_3) - (pts_last_5 / mins_last_5)
    season_avg_pts = float(p_data['points'].mean())

    # Rebounds & assists EWMA (Task 5)
    has_reb = 'rebounds' in p_data.columns
    has_ast = 'assists'  in p_data.columns
    ewma_reb = float(p_data['rebounds'].ewm(span=5, adjust=False).mean().iloc[-1]) if has_reb else 0.0
    ewma_ast = float(p_data['assists'].ewm(span=5, adjust=False).mean().iloc[-1])  if has_ast else 0.0
    reb_std_last_5 = float(last_5['rebounds'].std()) if has_reb else 0.0
    ast_std_last_5 = float(last_5['assists'].std())  if has_ast else 0.0
    if np.isnan(reb_std_last_5): reb_std_last_5 = 0.0
    if np.isnan(ast_std_last_5): ast_std_last_5 = 0.0
    season_avg_reb = float(p_data['rebounds'].mean()) if has_reb else 0.0
    season_avg_ast = float(p_data['assists'].mean())  if has_ast else 0.0

    ewma_mins = manual_mins if manual_mins is not None else float(last_game['ewma_mins'])

    return {
        'ewma_pts':            float(last_game['ewma_pts']),
        'ewma_mins':           ewma_mins,
        'ewma_fga':            float(last_game['ewma_fga']),
        'ewma_reb':            ewma_reb,
        'ewma_ast':            ewma_ast,
        'is_home':             is_home,
        'pts_std_last_5':      pts_std,
        'reb_std_last_5':      reb_std_last_5,
        'ast_std_last_5':      ast_std_last_5,
        'days_rest':           days_rest,
        'opp_def_vs_position': opp_def_rating,
        'fta_last_3':          fta_last_3,
        'tov_last_3':          tov_last_3,
        'volume_proxy':        volume_proxy,
        'form_trend':          form_trend,
        'season_avg_pts':      season_avg_pts,
        'season_avg_reb':      season_avg_reb,
        'season_avg_ast':      season_avg_ast,
    }

# ==========================================
# 4. FRONT-END UI
# ==========================================
st.title("🎯 FMR PLYR: NCAA Edge Engine")
st.markdown("Quantile Boosting & Net Rating Architecture — Womens & Mens.")

# ── Gender selector (top level — affects all data and models) ──────────────
_sport_col, _ = st.columns([1, 3])
with _sport_col:
    selected_gender = st.radio(
        "Sport", ["🏀 NCAA Women", "🏀 NCAA Men"],
        horizontal=True, key="sport_gender"
    )
_gender = "W" if "Women" in selected_gender else "M"

# Load data filtered to selected gender
df = load_db_data(gender=_gender)

if df.empty:
    st.warning(
        "**No data found for this sport yet.** The database is still being seeded in the background.\n\n"
        "Check the **Setup Log** on the Home page for progress — this typically takes 10–20 minutes on first deploy."
    )
    st.stop()

current_team_stats = build_team_database(df, gender=_gender)
_all_models = load_models()
_g_models   = _all_models[_gender]

# Points models
model_low,     model_mid,     model_high,     player_features = _g_models['pts']
# Rebounds models
model_reb_low, model_reb_mid, model_reb_high, reb_features    = _g_models['reb']
# Assists models
model_ast_low, model_ast_mid, model_ast_high, ast_features    = _g_models['ast']
# Team spread model
model_team, team_features = _g_models['team']

master_tab1, master_tab2, master_tab3 = st.tabs([
    "🏀 Player Prop Sniper", "🏟️ Game Spread Predictor", "🎯 PrizePicks Slip"
])

# --- TAB 1: PLAYER PROPS ---
with master_tab1:
    st.sidebar.header("Player Target")
    # Tournament context banner — shown when neutral site adjustments are active
    _tourney_banner = get_tournament_context_message("", "", gender=_gender)
    if _tourney_banner:
        st.info(_tourney_banner)
    all_teams = sorted(df['team_name'].unique())
    selected_team = st.sidebar.selectbox("Select Team", all_teams, key="p_team")
    
    team_players = sorted(df[df['team_name'] == selected_team]['player_name'].unique())
    player_options = ["Full Team"] + team_players 
    selected_player = st.sidebar.selectbox("Select Player", player_options, key="p_player")
    
    all_opponents = sorted(df['opponent'].unique())
    selected_opp = st.sidebar.selectbox("Select Opponent", all_opponents, key="p_opp")

    def _predict(model, features_obj, feat_list):
        """Build prediction DataFrame with correct column order."""
        if model is None:
            return None
        cols = feat_list if feat_list else list(features_obj.keys())
        row  = [features_obj.get(f, 0.0) for f in cols]
        return model.predict(pd.DataFrame([row], columns=cols))[0]

    def _safe_round(val, digits=1):
        return round(val, digits) if val is not None else None

    if selected_player == "Full Team":
        st.markdown(f"### 🏀 {selected_team} - Roster Projections")
        team_projections = []
        for player in team_players:
            p_data = df[df['player_name'] == player]
            if len(p_data) < 5: continue
            try:
                feats = get_live_features(p_data, selected_opp, df, gender=_gender)
                row = {"Player": player, "Proj. Mins": _safe_round(feats['ewma_mins'])}
                if model_low:
                    row["🧊 Pts Floor"]  = _safe_round(_predict(model_low,     feats, player_features))
                    row["🎯 Pts Median"] = _safe_round(_predict(model_mid,     feats, player_features))
                    row["🔥 Pts Ceil"]   = _safe_round(_predict(model_high,    feats, player_features))
                if model_reb_mid:
                    row["🎯 Reb"]        = _safe_round(_predict(model_reb_mid, feats, reb_features))
                if model_ast_mid:
                    row["🎯 Ast"]        = _safe_round(_predict(model_ast_mid, feats, ast_features))
                team_projections.append(row)
            except Exception:
                continue
        if team_projections:
            st.dataframe(pd.DataFrame(team_projections), use_container_width=True, hide_index=True)
        elif not any(len(df[df['player_name'] == p]) >= 5 for p in team_players):
            st.warning(f"Not enough historical data for {selected_team} — players need 5+ games. Check the Setup Log on the Home page.")
        else:
            st.warning("Models not yet trained. Run: `python3 predict_team.py --gender " + _gender + "`")

    else:
        p_data = df[df['player_name'] == selected_player]
        if len(p_data) < 5:
            st.error(f"Not enough data to run projections for {selected_player} (need 5+ games).")
        else:
            col_ov1, col_ov2, col_ov3 = st.columns(3)
            base_features = get_live_features(p_data, selected_opp, df, gender=_gender)

            with col_ov1:
                new_mins = st.slider("Projected Mins", 0.0, 45.0, float(base_features['ewma_mins']), 0.1)
            with col_ov2:
                is_starter = st.checkbox("Confirmed Starter?", value=True)
            with col_ov3:
                key_teammate_out = st.checkbox("Key Teammate Out? (Usage Bump)")

            final_features = get_live_features(p_data, selected_opp, df, manual_mins=new_mins, gender=_gender)
            if key_teammate_out: final_features['ewma_fga'] *= 1.15
            if not is_starter:   final_features['ewma_mins'] *= 0.60

            pred_floor   = _predict(model_low,     final_features, player_features)
            pred_median  = _predict(model_mid,     final_features, player_features)
            pred_ceiling = _predict(model_high,    final_features, player_features)
            reb_floor    = _predict(model_reb_low, final_features, reb_features)
            reb_median   = _predict(model_reb_mid, final_features, reb_features)
            reb_ceiling  = _predict(model_reb_high,final_features, reb_features)
            ast_floor    = _predict(model_ast_low, final_features, ast_features)
            ast_median   = _predict(model_ast_mid, final_features, ast_features)
            ast_ceiling  = _predict(model_ast_high,final_features, ast_features)

            # Gender-aware big game alert
            if pred_median is not None and pred_median >= 30.0:
                pronoun = "They're" if _gender == "M" else "She's"
                st.success(f"🚨 {selected_player} is projected for a massive game. {pronoun} locked in.")

            # Points row
            st.markdown("#### 🏀 Points")
            m1, m2, m3 = st.columns(3)
            if pred_floor   is not None: m1.metric("🧊 Floor",   f"{pred_floor:.1f}")
            if pred_median  is not None: m2.metric("🎯 Median",  f"{pred_median:.1f}")
            if pred_ceiling is not None: m3.metric("🔥 Ceiling", f"{pred_ceiling:.1f}")

            # Rebounds row
            if reb_median is not None:
                st.markdown("#### 🏀 Rebounds")
                r1, r2, r3 = st.columns(3)
                r1.metric("🧊 Floor",   f"{reb_floor:.1f}"   if reb_floor   is not None else "—")
                r2.metric("🎯 Median",  f"{reb_median:.1f}"  if reb_median  is not None else "—")
                r3.metric("🔥 Ceiling", f"{reb_ceiling:.1f}" if reb_ceiling is not None else "—")

            # Assists row
            if ast_median is not None:
                st.markdown("#### 🏀 Assists")
                a1, a2, a3 = st.columns(3)
                a1.metric("🧊 Floor",   f"{ast_floor:.1f}"   if ast_floor   is not None else "—")
                a2.metric("🎯 Median",  f"{ast_median:.1f}"  if ast_median  is not None else "—")
                a3.metric("🔥 Ceiling", f"{ast_ceiling:.1f}" if ast_ceiling is not None else "—")

            # ── Track Prediction ───────────────────────────────────────────
            st.markdown("---")
            with st.expander("📌 Track This Prediction (auto-grades after game)", expanded=False):
                tr1, tr2 = st.columns(2)
                track_stat = tr1.selectbox("Stat to track", ["points","rebounds","assists"], key="trk_stat_nc")
                track_line = tr2.number_input("Prop line", value=15.5, step=0.5, key="trk_line_nc")
                stat_pred_map_nc = {
                    "points":   (pred_median,  pred_floor,   pred_ceiling),
                    "rebounds": (reb_median,   reb_floor,    reb_ceiling),
                    "assists":  (ast_median,   ast_floor,    ast_ceiling),
                }
                t_med, t_fl, t_ce = stat_pred_map_nc.get(track_stat, (None, None, None))
                if t_med is not None:
                    st.caption(f"Model median: **{t_med:.1f}** | Edge vs line: **{t_med - track_line:+.1f}**")
                if st.button("Save Prediction", key="trk_save_nc"):
                    if t_med is None:
                        st.warning("No model prediction available for that stat.")
                    else:
                        sport_label = "NCAAW" if _gender == "W" else "NCAAM"
                        pid = save_prediction(
                            sport=sport_label, player=selected_player,
                            team=selected_team, opponent=selected_opp,
                            stat=track_stat, line=track_line,
                            pred_floor=t_fl, pred_median=t_med, pred_ceiling=t_ce,
                        )
                        st.success(f"Tracked — will auto-grade after game. (ID: {pid[:8]})")

            # Edge Calculator
            st.subheader("⚖️ The Edge Calculator")
            prop_tab_pts, prop_tab_reb, prop_tab_ast = st.tabs(
                ["🏀 Points", "🔄 Rebounds", "🎯 Assists"]
            )

            def _edge_ui(pred_med, pred_floor_val, pred_ceil_val, default_line, tab_key):
                tab_books, tab_dfs = st.tabs(["Traditional Sportsbooks (+EV)", "DFS / Pick'em Apps"])
                with tab_books:
                    ev1, ev2, ev3 = st.columns(3)
                    with ev1: sb_line = st.number_input("Sportsbook Line",  value=default_line, step=0.5, key=f"sb_line_{tab_key}")
                    with ev2: sb_odds = st.number_input("American Odds",    value=-110,         step=5,   key=f"sb_odds_{tab_key}")
                    implied_prob  = calc_implied_prob(sb_odds)
                    point_edge_sb = pred_med - sb_line
                    with ev3: st.metric("Implied Probability", f"{implied_prob:.1f}%")
                    if point_edge_sb > 1.5:    st.success(f"🔥 +EV OVER: AI projects {point_edge_sb:+.1f} ABOVE line.")
                    elif point_edge_sb < -1.5: st.success(f"🧊 +EV UNDER: AI projects {abs(point_edge_sb):.1f} BELOW line.")
                    else:                       st.warning("⚠️ NO EDGE: Projection is too close to the line.")
                with tab_dfs:
                    dfs1, dfs2 = st.columns(2)
                    with dfs1: dfs_line = st.number_input("Pick'em App Line", value=default_line, step=0.5, key=f"dfs_line_{tab_key}")
                    edge = pred_med - dfs_line
                    with dfs2:
                        if edge > 1.5:    st.success(f"📈 PLAY MORE: Edge is +{edge:.1f}. (Ceiling: {pred_ceil_val:.1f})")
                        elif edge < -1.5: st.success(f"📉 PLAY LESS: Edge is -{abs(edge):.1f}. (Floor: {pred_floor_val:.1f})")
                        else:              st.warning("⚠️ STAY AWAY: The Pick'em line is perfectly set.")

            with prop_tab_pts:
                if pred_median is not None:
                    _edge_ui(pred_median, pred_floor, pred_ceiling, 15.5, "pts")
                else:
                    st.info("Train points model to unlock: `python3 predict_team.py --gender " + _gender + "`")
            with prop_tab_reb:
                if reb_median is not None:
                    _edge_ui(reb_median, reb_floor, reb_ceiling, 5.5, "reb")
                else:
                    st.info("Train rebounds model: `python3 predict_team.py --stat rebounds --gender " + _gender + "`")
            with prop_tab_ast:
                if ast_median is not None:
                    _edge_ui(ast_median, ast_floor, ast_ceiling, 3.5, "ast")
                else:
                    st.info("Train assists model: `python3 predict_team.py --stat assists --gender " + _gender + "`")

# --- TAB 2: GAME PREDICTOR ---
with master_tab2:
    st.markdown("### 🏟️ Machine Learning Spread Predictor")
    st.write("Using True Net Rating and Pace to simulate tonight's point differential.")
    
    col_g1, col_g2 = st.columns(2)
    with col_g1: away_team = st.selectbox("Select Away Team", all_teams, key="g_away")
    with col_g2: home_team = st.selectbox("Select Home Team", all_teams, index=min(1, len(all_teams)-1), key="g_home")

    if st.button("Simulate Matchup"):
        if away_team not in current_team_stats or home_team not in current_team_stats:
            st.error("Missing critical Net Rating data for one of these teams.")
        elif away_team == home_team:
            st.warning("Please select two different teams.")
        else:
            home_stats = current_team_stats[home_team]
            away_stats = current_team_stats[away_team]

            # FIX: build differential features to match retrained model schema.
            # Old model used raw home/away columns + is_home=1 (constant, zero value).
            # New model uses differential features so each column has real variance.
            off_diff = home_stats['adj_off_rtg'] - away_stats['adj_off_rtg']
            def_diff = away_stats['adj_def_rtg'] - home_stats['adj_def_rtg']  # inverted: lower def = better
            raw_features = {
                'net_rtg_diff':      off_diff + def_diff,
                'off_rtg_diff':      off_diff,
                'def_rtg_diff':      def_diff,
                'pace_diff':         home_stats['ewma_pace']    - away_stats['ewma_pace'],
                'rest_diff':         home_stats['days_rest']    - away_stats['days_rest'],
                'ewma_adj_off':      home_stats['adj_off_rtg'],
                'ewma_adj_def':      home_stats['adj_def_rtg'],
                'away_ewma_adj_off': away_stats['adj_off_rtg'],
                'away_ewma_adj_def': away_stats['adj_def_rtg'],
                'is_tournament':     get_tournament_game_flag(home_team, away_team, gender=_gender),
            }
            # Use saved feature list to guarantee column order.
            # If team_features is None (old model on disk), fall back to the
            # current known feature list — re-run predict_matchup.py to fix permanently.
            _team_feature_order = team_features or [
                'net_rtg_diff', 'off_rtg_diff', 'def_rtg_diff', 'pace_diff', 'rest_diff',
                'ewma_adj_off', 'ewma_adj_def', 'away_ewma_adj_off', 'away_ewma_adj_def',
            ]
            # Only use features the model was actually trained on
            _available = [f for f in _team_feature_order if f in raw_features]
            game_features = pd.DataFrame(
                [[raw_features[f] for f in _available]], columns=_available
            )

            predicted_margin = model_team.predict(game_features)[0]

            tournament_msg = get_tournament_context_message(home_team, away_team, gender=_gender)
            is_neutral = get_tournament_game_flag(home_team, away_team, gender=_gender) == 1
            if is_neutral:
                predicted_margin = adjust_tournament_prediction(predicted_margin, is_neutral_site=True)

            st.markdown("---")
            if tournament_msg:
                st.info(tournament_msg)
            if predicted_margin > 0:
                st.success(f"🔥 **AI PROJECTION: {home_team} wins by {predicted_margin:.1f} points.**")
            else:
                st.info(f"🧊 **AI PROJECTION: {away_team} wins by {abs(predicted_margin):.1f} points.**")

            st.markdown("#### 📊 Under the Hood (Adjusted EWMA Ratings)")
            t1, t2, t3 = st.columns(3)
            t1.metric(f"{home_team} Adjusted Offense", f"{home_stats['adj_off_rtg']:.1f}", delta=f"{home_stats['adj_off_rtg'] - away_stats['adj_def_rtg']:.1f} Edge", delta_color="normal")
            t2.metric(f"{away_team} Adjusted Offense", f"{away_stats['adj_off_rtg']:.1f}", delta=f"{away_stats['adj_off_rtg'] - home_stats['adj_def_rtg']:.1f} Edge", delta_color="normal")
            t3.metric("Projected Pace", f"{(home_stats['ewma_pace'] + away_stats['ewma_pace']) / 2:.1f}")

# ─────────────────────────────────────────────────────────────
# TAB 3: PRIZEPICKS SLIP BUILDER
# ─────────────────────────────────────────────────────────────
with master_tab3:
    st.markdown("### 🎯 PrizePicks Slip Builder")
    st.caption("Add up to 6 picks. Enter the PrizePicks line — the AI tells you OVER, UNDER, or STAY AWAY.")

    # Session state: list of pick dicts
    if 'pp_picks' not in st.session_state:
        st.session_state.pp_picks = [{}]   # start with one blank row

    btn_col1, btn_col2, _ = st.columns([1, 1, 5])
    with btn_col1:
        if st.button("➕ Add Pick", disabled=len(st.session_state.pp_picks) >= 6):
            st.session_state.pp_picks.append({})
            st.rerun()
    with btn_col2:
        if st.button("🗑️ Clear Slip"):
            st.session_state.pp_picks = [{}]
            st.rerun()

    all_players_pp  = [""] + sorted(df['player_name'].unique())
    all_opponents_pp = ["(Any / Unknown)"] + sorted(df['opponent'].unique())

    _STAT_MODELS = {
        'PTS': (model_low,     model_mid,     model_high,     player_features),
        'REB': (model_reb_low, model_reb_mid, model_reb_high, reb_features),
        'AST': (model_ast_low, model_ast_mid, model_ast_high, ast_features),
    }
    _STAT_DEFAULTS = {'PTS': 15.5, 'REB': 5.5, 'AST': 3.5}

    slip_results = []
    to_delete    = None

    for idx in range(len(st.session_state.pp_picks)):
        st.markdown("---")
        hdr, del_btn = st.columns([11, 1])
        with hdr:
            st.markdown(f"**Pick {idx + 1}**")
        with del_btn:
            if st.button("✕", key=f"pp_del_{idx}"):
                to_delete = idx

        c1, c2, c3, c4 = st.columns([3, 1, 1, 2])
        with c1:
            player = st.selectbox("Player", all_players_pp, key=f"pp_player_{idx}")
        with c2:
            stat = st.selectbox("Stat", ["PTS", "REB", "AST"], key=f"pp_stat_{idx}")
        with c3:
            line = st.number_input(
                "PP Line", value=_STAT_DEFAULTS[stat], step=0.5, key=f"pp_line_{idx}"
            )
        with c4:
            opp_sel = st.selectbox("Opponent (opt)", all_opponents_pp, key=f"pp_opp_{idx}")
            opponent = "" if opp_sel == "(Any / Unknown)" else opp_sel

        if not player:
            st.caption("← Select a player to see the edge.")
            continue

        p_data = df[df['player_name'] == player]
        if len(p_data) < 5:
            st.warning(f"⚠️ {player} has fewer than 5 games in the database — projection unavailable.")
            continue

        m_low, m_mid, m_high, feat_list = _STAT_MODELS[stat]
        if m_mid is None:
            st.info(f"No {stat} model trained. Run: `python3 predict_team.py --stat {stat.lower()} --gender {_gender}`")
            continue

        try:
            feats       = get_live_features(p_data, opponent, df, gender=_gender)
            proj_floor  = _predict(m_low,  feats, feat_list)
            proj_median = _predict(m_mid,  feats, feat_list)
            proj_ceil   = _predict(m_high, feats, feat_list)

            if proj_median is None:
                st.warning("Model returned no prediction.")
                continue

            edge   = proj_median - line
            spread = max(proj_ceil - proj_floor, 0.1)

            # Signal classification
            if proj_floor > line:
                signal, color = "🔥 STRONG OVER",  "success"
            elif edge > 1.5:
                signal, color = "📈 OVER",          "success"
            elif proj_ceil < line:
                signal, color = "🧊 STRONG UNDER",  "success"
            elif edge < -1.5:
                signal, color = "📉 UNDER",         "success"
            elif edge > 0:
                signal, color = "⚠️ LEAN OVER",     "warning"
            elif edge < 0:
                signal, color = "⚠️ LEAN UNDER",    "warning"
            else:
                signal, color = "🚫 STAY AWAY",     "warning"

            # Confidence bar: % of floor-ceiling range that favors the call
            if "OVER" in signal:
                conf_pct = min(int(max(proj_median - line, 0) / spread * 100 + 50), 100)
            else:
                conf_pct = min(int(max(line - proj_median, 0) / spread * 100 + 50), 100)
            conf_bar = "█" * (conf_pct // 10) + "░" * (10 - conf_pct // 10)

            # Results row
            r1, r2, r3, r4 = st.columns(4)
            r1.metric(f"🎯 {stat} Proj",  f"{proj_median:.1f}")
            r2.metric("🧊 Floor",         f"{proj_floor:.1f}")
            r3.metric("🔥 Ceiling",       f"{proj_ceil:.1f}")
            r4.metric("Edge vs Line",     f"{edge:+.1f}")

            msg = f"{signal} &nbsp;·&nbsp; **{player}** {stat} {line} &nbsp;|&nbsp; Proj **{proj_median:.1f}** ({edge:+.1f}) &nbsp;|&nbsp; `{conf_bar}` {conf_pct}%"
            if color == "success":
                st.success(msg)
            else:
                st.warning(msg)

            slip_results.append({
                'Player':      player,
                'Stat':        stat,
                'PP Line':     line,
                'Projection':  round(proj_median, 1),
                'Floor':       round(proj_floor,  1),
                'Ceiling':     round(proj_ceil,   1),
                'Edge':        f"{edge:+.1f}",
                'Signal':      signal,
                'Confidence':  f"{conf_bar} {conf_pct}%",
            })

        except Exception as e:
            st.error(f"Error projecting {player}: {e}")

    # Handle row deletion after the loop (avoids mid-loop mutation)
    if to_delete is not None:
        st.session_state.pp_picks.pop(to_delete)
        st.rerun()

    # ── Slip Summary ──────────────────────────────────────────
    if len(slip_results) >= 2:
        st.markdown("---")
        st.markdown("### 📋 Full Slip Summary")
        st.dataframe(
            pd.DataFrame(slip_results),
            use_container_width=True, hide_index=True
        )

        strong = [r for r in slip_results if "STRONG" in r['Signal']]
        playable = [r for r in slip_results if r['Signal'] in ("📈 OVER", "📉 UNDER", "🔥 STRONG OVER", "🧊 STRONG UNDER")]
        avoid    = [r for r in slip_results if "STAY AWAY" in r['Signal'] or "LEAN" in r['Signal']]

        if strong:
            st.success("🔒 **Lock picks:** " + " · ".join(
                f"{r['Player']} {r['Stat']} {'OVER' if '+' in r['Edge'] else 'UNDER'} {r['PP Line']}"
                for r in strong
            ))
        if avoid:
            st.warning("⚠️ **Consider removing:** " + " · ".join(
                f"{r['Player']} {r['Stat']}" for r in avoid
            ))