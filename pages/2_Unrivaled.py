import streamlit as st

st.set_page_config(page_title="Unrivaled AI Prop Sniper", layout="wide")

st.title("👑 Unrivaled 3v3 Prop Analytics")
st.markdown("Hunting edges for the fastest league in basketball. **(Model currently training...)**")

# The 2026 Unrivaled Teams (Including the new expansion teams!)
unrivaled_teams = [
    "Breeze BC", "Hive BC", "Laces BC", "Lunar Owls BC", 
    "Mist BC", "Phantom BC", "Rose BC", "Vinyl BC"
]

st.sidebar.header("Scouting Dashboard")
selected_team = st.sidebar.selectbox("Select Team", unrivaled_teams)

st.warning(f"Connecting to data pipeline for {selected_team}... API integration pending.")