import streamlit as st
import sqlite3
import os
from datetime import datetime

st.set_page_config(
    page_title="FMR PLYR | Basketball Props Engine",
    page_icon="🏀",
    layout="wide"
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, ROOT_DIR)
from config import DB_NAME as DB_PATH
LOG_PATH = os.path.join(ROOT_DIR, "setup.log")

st.title("FMR PLYR")
st.subheader("Multi-Sport Basketball Props Engine")
st.markdown("AI-powered player prop predictions with Floor / Median / Ceiling quantile models.")
st.divider()

# --- Navigation cards ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.page_link("pages/1_NCAA.py", label="NCAA Basketball", icon="🏀")
    st.caption("Men's & Women's player props — points, rebounds, assists, steals, blocks, 3PM")
with col2:
    st.page_link("pages/2_WNBA.py", label="WNBA", icon="🏅")
    st.caption("WNBA player props")
with col3:
    st.page_link("pages/3_NBA.py", label="NBA", icon="🏆")
    st.caption("NBA player props — full slate, PrizePicks edge finder, CLV tracker")
with col4:
    st.page_link("pages/4_Accuracy.py", label="Model Accuracy", icon="📊")
    st.caption("Calibration dashboard — hit rate by edge size, sport, and stat type")

col5, col6, _, _ = st.columns(4)
with col5:
    st.page_link("pages/7_PrizePicks.py", label="Live Edge Board", icon="⚡")
    st.caption("One-click NBA / WNBA PrizePicks edge list — tiered by Poisson EV")
with col6:
    st.page_link("pages/6_Optimizer.py", label="Slate Optimizer", icon="🎯")
    st.caption("Best N-leg combinations from today's PrizePicks slate")


st.divider()

# --- DB status ---
st.subheader("Database Status")
try:
    with sqlite3.connect(DB_PATH) as conn:
        totals = {}
        for label, g in [("NCAA W", "W"), ("NCAA M", "M"), ("WNBA", "B"), ("NBA", "N")]:
            row = conn.execute(
                "SELECT COUNT(*), MAX(game_date) FROM player_logs WHERE gender = ?", (g,)
            ).fetchone()
            totals[label] = row

    c1, c2, c3, c4 = st.columns(4)
    for col, (label, (cnt, last)) in zip([c1, c2, c3, c4], totals.items()):
        col.metric(label, f"{cnt:,} rows", f"Last: {last or 'none'}")

except Exception as e:
    st.warning(f"Could not read database: {e}")

# --- Background setup progress ---
if os.path.exists(LOG_PATH):
    st.divider()
    st.subheader("Setup Log")
    with open(LOG_PATH, "r") as f:
        lines = f.readlines()
    last_lines = lines[-30:] if len(lines) > 30 else lines
    st.code("".join(last_lines), language=None)
