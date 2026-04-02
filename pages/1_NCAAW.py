import streamlit as st
import pandas as pd
import sqlite3
import joblib
from datetime import datetime
import numpy as np
import os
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
    # Womens models
    w_floor,   w_floor_f   = _try_load(os.path.join(R, 'fmr_plyr_w_floor_model.joblib'))
    w_median,  w_median_f  = _try_load(os.path.join(R, 'fmr_plyr_w_median_model.joblib'))
    w_ceiling, w_ceiling_f = _try_load(os.path.join(R, 'fmr_plyr_w_ceiling_model.joblib'))
    # Mens models
    m_floor,   m_floor_f   = _try_load(os.path.join(R, 'fmr_plyr_m_floor_model.joblib'))
    m_median,  m_median_f  = _try_load(os.path.join(R, 'fmr_plyr_m_median_model.joblib'))
    m_ceiling, m_ceiling_f = _try_load(os.path.join(R, 'fmr_plyr_m_ceiling_model.joblib'))
    # Team model (shared matchup model)
    team_model, team_features = _try_load(os.path.join(R, 'fmr_plyr_team_model.joblib'))
    # Backwards compat — old filenames without gender prefix
    if w_floor is None:
        w_floor,   w_floor_f   = _try_load(os.path.join(R, 'fmr_plyr_floor_model.joblib'))
        w_median,  w_median_f  = _try_load(os.path.join(R, 'fmr_plyr_median_model.joblib'))
        w_ceiling, w_ceiling_f = _try_load(os.path.join(R, 'fmr_plyr_ceiling_model.joblib'))
    return (w_floor, w_median, w_ceiling, w_floor_f,
            m_floor, m_median, m_ceiling, m_floor_f,
            team_model, team_features)

# ==========================================
# 3. HELPER FUNCTIONS (Critical for Player Props!)
# ==========================================
def calc_implied_prob(odds: int) -> float:
    if odds == 0: return 0.0
    if odds < 0: return (abs(odds) / (abs(odds) + 100)) * 100
    else: return (100 / (odds + 100)) * 100

def get_opponent_defense(opponent_name, df):
    games = df[df['opponent'] == opponent_name]
    if games.empty: return 65.0 
    return float(games.groupby('game_id')['points'].sum().tail(5).mean())

def get_opponent_defense_vs_position(opponent_name, position, df):
    if 'position' not in df.columns or pd.isna(position) or not position:
        return get_opponent_defense(opponent_name, df)
    games = df[(df['opponent'] == opponent_name) & (df['position'] == position)]
    if games.empty: return get_opponent_defense(opponent_name, df)
    return float(games.groupby('game_id')['points'].sum().tail(5).mean())

def get_live_features(p_data, opponent_name, df_full, manual_mins=None, gender='W'):
    p_data = p_data.sort_values('game_date')
    p_data['ewma_pts'] = p_data['points'].ewm(span=5, adjust=False).mean()
    p_data['ewma_mins'] = p_data['minutes'].ewm(span=5, adjust=False).mean()
    p_data['ewma_fga'] = p_data['fga'].ewm(span=5, adjust=False).mean()
    
    last_game = p_data.iloc[-1]
    last_5 = p_data.tail(5)
    
    pts_std = last_5['points'].std()
    if pd.isna(pts_std): pts_std = 0
    days_rest = (datetime.now() - last_game['game_date']).days
    # FIX: is_home derived from DB column, not opponent string.
    # Scraper strips @ before saving so string parsing always returned 1.
    # We look at the most recent game vs this opponent in the DB to get is_home.
    opp_games = df_full[(df_full['player_name'] == p_data.iloc[0]['player_name']) &
                        (df_full['opponent'] == opponent_name)]
    if not opp_games.empty and 'is_home' in opp_games.columns:
        is_home = int(opp_games.sort_values('game_date').iloc[-1]['is_home'])
    else:
        is_home = 1  # default to home if unknown
    # Tournament override: neutral site games have no home court advantage
    team_name = p_data.iloc[0]['team_name'] if 'team_name' in p_data.columns else ''
    if get_tournament_game_flag(team_name, str(opponent_name), gender=gender) == 1:
        is_home = 0
    
    player_position = p_data.iloc[0]['position'] if 'position' in p_data.columns else None
    opp_def_rating = get_opponent_defense_vs_position(opponent_name, player_position, df_full)
    
    ewma_mins = manual_mins if manual_mins is not None else float(last_game['ewma_mins'])
        
    return {
        'ewma_pts': float(last_game['ewma_pts']),
        'ewma_mins': ewma_mins,
        'ewma_fga': float(last_game['ewma_fga']),
        'is_home': is_home,
        'pts_std_last_5': pts_std,
        'days_rest': days_rest,
        'opp_def_vs_position': opp_def_rating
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
        "Sport", ["🏀 NCAAW", "🏀 NCAAM"],
        horizontal=True, key="sport_gender"
    )
_gender = "W" if "NCAAW" in selected_gender else "M"

# Load data filtered to selected gender
df = load_db_data(gender=_gender)
current_team_stats = build_team_database(df, gender=_gender)
(model_low_w, model_mid_w, model_high_w, player_features_w,
 model_low_m, model_mid_m, model_high_m, player_features_m,
 model_team, team_features) = load_models()

# Resolve aliases based on selected gender — GAP 17 fix
# model_low/mid/high and player_features used throughout Tab1
if _gender == "W":
    model_low, model_mid, model_high = model_low_w, model_mid_w, model_high_w
    player_features = player_features_w
else:
    model_low, model_mid, model_high = model_low_m, model_mid_m, model_high_m
    player_features = player_features_m

master_tab1, master_tab2 = st.tabs(["🏀 Player Prop Sniper", "🏟️ Game Spread Predictor"])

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

    if selected_player == "Full Team":
        st.markdown(f"### 🏀 {selected_team} - Roster Projections")
        team_projections = []
        for player in team_players:
            p_data = df[df['player_name'] == player]
            if len(p_data) < 3: continue
            try:
                features = get_live_features(p_data, selected_opp, df, gender=_gender)
                if player_features:
                    X_pred = pd.DataFrame([[features[f] for f in player_features]], columns=player_features)
                else:
                    X_pred = pd.DataFrame([features])
                team_projections.append({
                    "Player": player,
                    "🧊 Floor": round(model_low.predict(X_pred)[0], 1),
                    "🎯 Median": round(model_mid.predict(X_pred)[0], 1),
                    "🔥 Ceiling": round(model_high.predict(X_pred)[0], 1),
                    "Proj. Mins": round(features['ewma_mins'], 1)
                })
            except Exception:
                continue
        if team_projections:
            st.dataframe(pd.DataFrame(team_projections), use_container_width=True, hide_index=True)
        else:
            st.warning("Not enough historical data to project this roster.")

    else:
        p_data = df[df['player_name'] == selected_player]
        if len(p_data) < 3:
            st.error(f"Not enough data to run advanced projections for {selected_player}.")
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
            if not is_starter: final_features['ewma_mins'] *= 0.60
                
            if player_features:
                X_pred = pd.DataFrame([[final_features[f] for f in player_features]], columns=player_features)
            else:
                X_pred = pd.DataFrame([final_features])
            pred_floor   = model_low.predict(X_pred)[0]
            pred_median  = model_mid.predict(X_pred)[0]
            pred_ceiling = model_high.predict(X_pred)[0]

            if pred_median >= 30.0:
                st.success(f"🚨 {selected_player} is projected for a massive game... she is really good at basketball.")

            m1, m2, m3 = st.columns(3)
            m1.metric("🧊 Floor", f"{pred_floor:.1f}")
            m2.metric("🎯 Median", f"{pred_median:.1f}")
            m3.metric("🔥 Ceiling", f"{pred_ceiling:.1f}")

            # The Edge Calculator
            st.markdown("---")
            st.subheader("⚖️ The Edge Calculator")
            tab_books, tab_dfs = st.tabs(["Traditional Sportsbooks (+EV)", "DFS / Pick'em Apps"])
            
            with tab_books:
                ev1, ev2, ev3 = st.columns(3)
                with ev1: sb_line = st.number_input("Sportsbook Line", value=15.5, step=0.5, key="sb_line")
                with ev2: sb_odds = st.number_input("American Odds", value=-110, step=5)
                implied_prob = calc_implied_prob(sb_odds)
                point_edge_sb = pred_median - sb_line
                with ev3: st.metric("Implied Probability", f"{implied_prob:.1f}%")
                
                if point_edge_sb > 1.5: st.success(f"🔥 +EV OVER: AI projects {point_edge_sb:+.1f} points ABOVE line.")
                elif point_edge_sb < -1.5: st.success(f"🧊 +EV UNDER: AI projects {abs(point_edge_sb):.1f} points BELOW line.")
                else: st.warning("⚠️ NO EDGE: Projection is too close to the line.")

            with tab_dfs:
                dfs1, dfs2 = st.columns(2)
                with dfs1: dfs_line = st.number_input("Pick'em App Line", value=15.5, step=0.5, key="dfs_line")
                point_edge_dfs = pred_median - dfs_line
                with dfs2:
                    if point_edge_dfs > 1.5: st.success(f"📈 PLAY MORE: Edge is +{point_edge_dfs:.1f} pts. (Ceiling: {pred_ceiling:.1f})")
                    elif point_edge_dfs < -1.5: st.success(f"📉 PLAY LESS: Edge is -{abs(point_edge_dfs):.1f} pts. (Floor: {pred_floor:.1f})")
                    else: st.warning("⚠️ STAY AWAY: The Pick'em line is perfectly set.")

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