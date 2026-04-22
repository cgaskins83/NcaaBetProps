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

st.divider()

# --- Pick'em Platform Setup ---
st.subheader("Pick'em Platform Setup")
st.caption(
    "Store credentials once — tokens are auto-refreshed daily by the update cron. "
    "Credentials are saved locally only, never sent anywhere except each platform's own login API."
)

from token_manager import (
    _load_creds, set_credentials, refresh, token_age_hours,
    PP_COOKIE_FILE, UD_TOKEN_FILE, DB_TOKEN_FILE,
    _refresh_prizepicks, _refresh_underdog, _refresh_dabble,
)

creds = _load_creds()

_PLATFORMS = [
    ("PrizePicks", "prizepicks", PP_COOKIE_FILE),
    ("Underdog Fantasy", "underdog", UD_TOKEN_FILE),
    ("Dabble", "dabble", DB_TOKEN_FILE),
]

pc1, pc2, pc3 = st.columns(3)
for col, (label, key, token_file) in zip([pc1, pc2, pc3], _PLATFORMS):
    with col:
        has_creds = key in creds
        age       = token_age_hours(key)
        age_str   = f"{age:.0f}h old" if age is not None else "missing"
        status    = ("⚠️ stale" if age and age > 22 else "✅ fresh") if age is not None else "❌ no token"

        st.markdown(f"**{label}**")
        st.caption(f"Credentials: {'✅ stored' if has_creds else '❌ not set'}  |  Token: {status} ({age_str})")

        with st.expander("Set / update credentials"):
            email = st.text_input("Email", key=f"{key}_email", placeholder="you@email.com")
            pw    = st.text_input("Password", key=f"{key}_pw", type="password")
            if st.button(f"Save & refresh {label}", key=f"{key}_save"):
                if email and pw:
                    fn = {"prizepicks": _refresh_prizepicks,
                          "underdog":   _refresh_underdog,
                          "dabble":     _refresh_dabble}[key]
                    # Save creds then immediately try a refresh
                    import json
                    all_creds = _load_creds()
                    all_creds[key] = {"email": email, "password": pw}
                    from token_manager import CREDS_FILE
                    CREDS_FILE.write_text(json.dumps(all_creds, indent=2))
                    CREDS_FILE.chmod(0o600)
                    ok = fn(email, pw)
                    if ok:
                        st.success(f"✅ {label} token refreshed successfully.")
                    else:
                        st.error(
                            f"Login failed. Check email/password.\n\n"
                            f"If {label} uses Google/Apple sign-in, use the manual token flow instead:"
                        )
                        st.code(f"python3 fetch_{'prizepicks_lines' if key == 'prizepicks' else key + '_lines'}.py --set-{'cookie' if key == 'prizepicks' else 'token'}")
                else:
                    st.warning("Enter both email and password.")

        if has_creds and age is not None and age > 22:
            if st.button(f"Refresh {label} token now", key=f"{key}_refresh"):
                ok = refresh(key)
                if ok:
                    st.success(f"✅ {label} token refreshed.")
                    st.rerun()
                else:
                    st.error("Refresh failed — try re-entering credentials above.")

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
