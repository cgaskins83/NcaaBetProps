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

st.set_page_config(page_title="FMR PLYR | WNBA Edge Engine", page_icon="🏀", layout="wide")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)

# ==========================================
# 1. PIPELINE: DATA INGESTION & WASHING
# ==========================================
@st.cache_data(ttl=3600)
def load_db_data():
    """Load WNBA player logs (gender='B')."""
    db_path = os.path.join(ROOT_DIR, "ncaa_wbk_props.db")
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM player_logs WHERE gender = 'B'", conn)
    conn.close()

    if df.empty:
        return df

    df['player_name'] = df['player_name'].str.strip()
    df['team_name']   = df['team_name'].str.strip()
    df['opponent']    = df['opponent'].str.strip()

    team_cleaner = {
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
        "Seattle Storm":          "Seattle Storm",
        "Washington Mystics":     "Washington Mystics",
        # ESPN alternate names
        "Dream":                  "Atlanta Dream",
        "Sky":                    "Chicago Sky",
        "Sun":                    "Connecticut Sun",
        "Wings":                  "Dallas Wings",
        "Valkyries":              "Golden State Valkyries",
        "Fever":                  "Indiana Fever",
        "Aces":                   "Las Vegas Aces",
        "Sparks":                 "Los Angeles Sparks",
        "Lynx":                   "Minnesota Lynx",
        "Liberty":                "New York Liberty",
        "Mercury":                "Phoenix Mercury",
        "Storm":                  "Seattle Storm",
        "Mystics":                "Washington Mystics",
    }

    df['team_name'] = df['team_name'].replace(team_cleaner)
    df['opponent']  = df['opponent'].replace(team_cleaner)

    df['game_date'] = pd.to_datetime(df['game_date'])
    df = df.sort_values(by=['player_name', 'game_date']).reset_index(drop=True)
    return df


@st.cache_data(ttl=3600)
def build_team_database(df):
    """Calculates current Adjusted EWMA Ratings and Days Rest for all WNBA teams."""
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
    pts  = _trio('fmr_plyr_b')
    reb  = _trio('fmr_plyr_b_reb')
    ast  = _trio('fmr_plyr_b_ast')
    team_model, team_features = _try_load(os.path.join(R, 'fmr_plyr_b_team_model.joblib'))
    return pts, reb, ast, team_model, team_features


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
        return 18.0   # WNBA starter average fallback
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
    p_data['ewma_pts']  = p_data['points'].ewm(span=5, adjust=False).mean()
    p_data['ewma_mins'] = p_data['minutes'].ewm(span=5, adjust=False).mean()
    p_data['ewma_fga']  = p_data['fga'].ewm(span=5, adjust=False).mean()

    last_game = p_data.iloc[-1]
    last_5    = p_data.tail(5)
    last_3    = p_data.tail(3)

    pts_std = last_5['points'].std()
    if pd.isna(pts_std): pts_std = 0.0

    # Cap days_rest at 10 using inter-game diff (not datetime.now())
    if len(p_data) >= 2:
        days_rest = min(int((p_data.iloc[-1]['game_date'] - p_data.iloc[-2]['game_date']).days), 10)
    else:
        days_rest = 3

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

    # Extended features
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

    # Rebounds & assists
    has_reb = 'rebounds' in p_data.columns
    has_ast = 'assists'  in p_data.columns
    ewma_reb       = float(p_data['rebounds'].ewm(span=5, adjust=False).mean().iloc[-1]) if has_reb else 0.0
    ewma_ast       = float(p_data['assists'].ewm(span=5, adjust=False).mean().iloc[-1])  if has_ast else 0.0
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
st.title("🏀 FMR PLYR: WNBA Edge Engine")
st.markdown("Quantile Boosting & Net Rating Architecture — WNBA Player Props & Game Spreads.")

_pts_models, _reb_models, _ast_models, model_team, team_features = load_models()
model_low,     model_mid,     model_high,     player_features = _pts_models
model_reb_low, model_reb_mid, model_reb_high, reb_features    = _reb_models
model_ast_low, model_ast_mid, model_ast_high, ast_features    = _ast_models

df = load_db_data()

if df.empty:
    st.warning(
        "**No WNBA data found.** Seed historical data first:\n\n"
        "```bash\npython seed_wnba.py --days 340\n"
        "python3 predict_team.py --gender B\n"
        "python3 predict_matchup.py --gender B\n```"
    )
    st.stop()

current_team_stats = build_team_database(df)

master_tab1, master_tab2, master_tab3 = st.tabs([
    "🏀 Player Prop Sniper", "🏟️ Game Spread Predictor", "🎯 PrizePicks Slip"
])

# ── shared helper ────────────────────────────────────────────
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
    st.sidebar.header("WNBA Player Target")
    all_teams = sorted(df['team_name'].unique())
    selected_team   = st.sidebar.selectbox("Select Team",     all_teams, key="w_team")
    team_players    = sorted(df[df['team_name'] == selected_team]['player_name'].unique())
    selected_player = st.sidebar.selectbox("Select Player", ["Full Team"] + team_players, key="w_player")
    all_opponents   = sorted(df['opponent'].unique())
    selected_opp    = st.sidebar.selectbox("Select Opponent", all_opponents, key="w_opp")

    def _safe_round(val, digits=1):
        return round(val, digits) if val is not None else None

    if model_low is None:
        st.info("Train WNBA models: `python3 predict_team.py --gender B`")
    elif selected_player == "Full Team":
        st.markdown(f"### 🏀 {selected_team} — Roster Projections")
        rows = []
        for player in team_players:
            p_data = df[df['player_name'] == player]
            if len(p_data) < 5: continue
            try:
                feats = get_live_features(p_data, selected_opp, df)
                row   = {"Player": player, "Proj. Mins": _safe_round(feats['ewma_mins'])}
                if model_low:
                    row["🧊 Pts Floor"]  = _safe_round(_predict(model_low,     feats, player_features))
                    row["🎯 Pts Median"] = _safe_round(_predict(model_mid,     feats, player_features))
                    row["🔥 Pts Ceil"]   = _safe_round(_predict(model_high,    feats, player_features))
                if model_reb_mid:
                    row["🎯 Reb"]        = _safe_round(_predict(model_reb_mid, feats, reb_features))
                if model_ast_mid:
                    row["🎯 Ast"]        = _safe_round(_predict(model_ast_mid, feats, ast_features))
                rows.append(row)
            except Exception:
                continue
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.warning("Not enough historical data to project this roster.")
    else:
        p_data = df[df['player_name'] == selected_player]
        if len(p_data) < 5:
            st.error(f"Not enough data for {selected_player} (need 5+ games).")
        else:
            base_features = get_live_features(p_data, selected_opp, df)
            col_ov1, col_ov2, col_ov3 = st.columns(3)
            with col_ov1:
                new_mins = st.slider("Projected Mins", 0.0, 40.0, float(base_features['ewma_mins']), 0.1)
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

            if pred_median is not None and pred_median >= 30.0:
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

            # ── Track Prediction ───────────────────────────────────────────
            st.markdown("---")
            with st.expander("📌 Track This Prediction (auto-grades after game)", expanded=False):
                tr1, tr2 = st.columns(2)
                track_stat = tr1.selectbox("Stat to track", ["points","rebounds","assists"], key="trk_stat_w")
                track_line = tr2.number_input("Prop line", value=12.5, step=0.5, key="trk_line_w")
                stat_pred_map_w = {
                    "points":   (pred_median, pred_floor, pred_ceiling),
                    "rebounds": (reb_median,  reb_floor,  reb_ceiling),
                    "assists":  (ast_median,  ast_floor,  ast_ceiling),
                }
                t_med, t_fl, t_ce = stat_pred_map_w.get(track_stat, (None, None, None))
                if t_med is not None:
                    st.caption(f"Model median: **{t_med:.1f}** | Edge vs line: **{t_med - track_line:+.1f}**")
                if st.button("Save Prediction", key="trk_save_w"):
                    if t_med is None:
                        st.warning("No model prediction available for that stat.")
                    else:
                        pid = save_prediction(
                            sport="WNBA", player=selected_player,
                            team=selected_team, opponent=selected_opp,
                            stat=track_stat, line=track_line,
                            pred_floor=t_fl, pred_median=t_med, pred_ceiling=t_ce,
                        )
                        st.success(f"Tracked — will auto-grade after game. (ID: {pid[:8]})")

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
                    else:                 st.warning("⚠️ NO EDGE: Projection is too close to the line.")
                with t_dfs:
                    d1, d2 = st.columns(2)
                    with d1: dfs_line = st.number_input("Pick'em App Line", value=default_line, step=0.5, key=f"dfs_line_{key}")
                    edge_dfs = med - dfs_line
                    with d2:
                        if edge_dfs > 1.5:    st.success(f"📈 PLAY MORE: +{edge_dfs:.1f} pts. (Ceil: {ce:.1f})")
                        elif edge_dfs < -1.5: st.success(f"📉 PLAY LESS: -{abs(edge_dfs):.1f} pts. (Floor: {fl:.1f})")
                        else:                  st.warning("⚠️ STAY AWAY: Line is perfectly set.")

            prop_tab_pts, prop_tab_reb, prop_tab_ast = st.tabs(["🏀 Points", "🔄 Rebounds", "🎯 Assists"])
            with prop_tab_pts:
                if pred_median is not None: _edge_ui(pred_median, pred_floor, pred_ceiling, 14.5, "w_pts")
                else: st.info("Train points model: `python3 predict_team.py --gender B`")
            with prop_tab_reb:
                if reb_median is not None: _edge_ui(reb_median, reb_floor, reb_ceiling, 5.5, "w_reb")
                else: st.info("Train rebounds model: `python3 predict_team.py --stat rebounds --gender B`")
            with prop_tab_ast:
                if ast_median is not None: _edge_ui(ast_median, ast_floor, ast_ceiling, 3.5, "w_ast")
                else: st.info("Train assists model: `python3 predict_team.py --stat assists --gender B`")

# ─────────────────────────────────────────────────────────────
# TAB 2: GAME SPREAD PREDICTOR
# ─────────────────────────────────────────────────────────────
with master_tab2:
    st.markdown("### 🏟️ Machine Learning Spread Predictor")
    st.write("Using True Net Rating and Pace to simulate tonight's WNBA point differential.")

    if model_team is None:
        st.info("Train the WNBA team model: `python3 predict_matchup.py --gender B`")
    elif not current_team_stats:
        st.warning("Not enough team data to build ratings yet.")
    else:
        all_teams_spread = sorted(current_team_stats.keys())
        col_g1, col_g2 = st.columns(2)
        with col_g1: away_team = st.selectbox("Away Team", all_teams_spread, key="g_away_w")
        with col_g2: home_team = st.selectbox("Home Team", all_teams_spread, index=min(1, len(all_teams_spread) - 1), key="g_home_w")

        if st.button("Simulate Matchup", key="sim_w"):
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

# ─────────────────────────────────────────────────────────────
# TAB 3: PRIZEPICKS SLIP BUILDER
# ─────────────────────────────────────────────────────────────
with master_tab3:
    st.markdown("### 🎯 PrizePicks Slip Builder")
    st.caption("Add up to 6 picks. Enter the PrizePicks line — the AI tells you OVER, UNDER, or STAY AWAY.")

    if 'wnba_pp_picks' not in st.session_state:
        st.session_state.wnba_pp_picks = [{}]

    b1, b2, _ = st.columns([1, 1, 5])
    with b1:
        if st.button("➕ Add Pick", key="wnba_add", disabled=len(st.session_state.wnba_pp_picks) >= 6):
            st.session_state.wnba_pp_picks.append({})
            st.rerun()
    with b2:
        if st.button("🗑️ Clear Slip", key="wnba_clear"):
            st.session_state.wnba_pp_picks = [{}]
            st.rerun()

    all_players_pp   = [""] + sorted(df['player_name'].unique())
    all_opponents_pp = ["(Any / Unknown)"] + sorted(df['opponent'].unique())
    _STAT_MODELS = {
        'PTS': (model_low,     model_mid,     model_high,     player_features),
        'REB': (model_reb_low, model_reb_mid, model_reb_high, reb_features),
        'AST': (model_ast_low, model_ast_mid, model_ast_high, ast_features),
    }
    _DEFAULTS = {'PTS': 14.5, 'REB': 5.5, 'AST': 3.5}

    slip_results = []
    to_delete    = None

    for idx in range(len(st.session_state.wnba_pp_picks)):
        st.markdown("---")
        hdr_col, del_col = st.columns([11, 1])
        with hdr_col: st.markdown(f"**Pick {idx + 1}**")
        with del_col:
            if st.button("✕", key=f"wnba_del_{idx}"):
                to_delete = idx

        c1, c2, c3, c4 = st.columns([3, 1, 1, 2])
        with c1: player  = st.selectbox("Player", all_players_pp, key=f"wnba_p_{idx}")
        with c2: stat    = st.selectbox("Stat", ["PTS", "REB", "AST"], key=f"wnba_s_{idx}")
        with c3: line    = st.number_input("PP Line", value=_DEFAULTS[stat], step=0.5, key=f"wnba_l_{idx}")
        with c4:
            opp_sel  = st.selectbox("Opponent (opt)", all_opponents_pp, key=f"wnba_o_{idx}")
            opponent = "" if opp_sel == "(Any / Unknown)" else opp_sel

        if not player:
            st.caption("← Select a player to see the edge.")
            continue

        p_data = df[df['player_name'] == player]
        if len(p_data) < 5:
            st.warning(f"⚠️ {player}: fewer than 5 games in database.")
            continue

        m_low, m_mid, m_high, feat_list = _STAT_MODELS[stat]
        if m_mid is None:
            st.info(f"No {stat} model. Run: `python3 predict_team.py --stat {stat.lower()} --gender B`")
            continue

        try:
            feats       = get_live_features(p_data, opponent, df)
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

            conf_pct = min(int(max(abs(edge), 0) / spread * 100 + 50), 100)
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
        st.session_state.wnba_pp_picks.pop(to_delete)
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
