"""
pages/7_LineShop.py — Multi-Site Line Shopping

Loads today's lines from PrizePicks, Underdog Fantasy, and Dabble simultaneously,
then shows them side by side with your model projection.

The key insight: a 0.5–1.0 pt line difference between platforms is often the
entire edge. The best line for an OVER is the lowest available; for an UNDER
it's the highest available. This page surfaces those discrepancies instantly.

Requires stored credentials for each platform you want to include:
  PrizePicks:  python3 fetch_prizepicks_lines.py --set-cookie
  Underdog:    python3 fetch_underdog_lines.py   --set-token
  Dabble:      python3 fetch_dabble_lines.py     --set-token
"""

import os
import sys
import streamlit as st
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# PrizePicks imports
from fetch_prizepicks_lines import (
    load_cookie as pp_load_cookie,
    fetch_projections as pp_fetch,
    parse_lines as pp_parse,
    load_model_bundle, load_db_data,
    _build_name_index, _resolve_player_name, predict_stat,
    LEAGUE_IDS, STAT_MAP as PP_STAT_MAP,
    COOKIE_FILE as PP_COOKIE_FILE,
    _normalize_name,
)
# Underdog imports
from fetch_underdog_lines import (
    load_token as ud_load_token,
    fetch_projections as ud_fetch,
    parse_lines as ud_parse,
    TOKEN_FILE as UD_TOKEN_FILE,
    SPORT_SLUGS as UD_SPORT_SLUGS,
)
# Dabble imports
from fetch_dabble_lines import (
    load_token as db_load_token,
    fetch_projections as db_fetch,
    parse_lines as db_parse,
    TOKEN_FILE as DB_TOKEN_FILE,
)
from features_core import get_live_features
from injury_feed import injury_badge, RISKY_STATUSES

st.set_page_config(
    page_title="FMR PLYR | Line Shopper",
    page_icon="🛒",
    layout="wide",
)

st.title("🛒 Line Shopper")
st.caption(
    "Compares PrizePicks, Underdog Fantasy, and Dabble lines side by side. "
    "Best line for OVER = lowest available. Best line for UNDER = highest available."
)

# ── Platform status sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.header("Platform Status")
    pp_ready = PP_COOKIE_FILE.exists()
    ud_ready = UD_TOKEN_FILE.exists()
    db_ready = DB_TOKEN_FILE.exists()

    try:
        from token_manager import token_age_hours
        _pp_age = token_age_hours("prizepicks")
        _ud_age = token_age_hours("underdog")
        _db_age = token_age_hours("dabble")
    except Exception:
        _pp_age = _ud_age = _db_age = None

    def _status_line(name, ready, age):
        if not ready:
            return f"❌ {name} — not configured"
        if age is None:
            return f"✅ {name} — token saved"
        if age > 22:
            return f"⚠️ {name} — token {age:.0f}h old (may be expired)"
        return f"✅ {name} — token {age:.0f}h old"

    st.write(_status_line("PrizePicks", pp_ready, _pp_age))
    st.write(_status_line("Underdog",   ud_ready, _ud_age))
    st.write(_status_line("Dabble",     db_ready, _db_age))

    stale = any(a and a > 22 for a in [_pp_age, _ud_age, _db_age] if a)
    if stale:
        st.warning(
            "One or more tokens may be expired.\n\n"
            "Run to auto-refresh (requires stored credentials):\n"
            "```\npython3 token_manager.py --refresh all\n```\n"
            "Or set up auto-refresh:\n"
            "```\npython3 token_manager.py --set prizepicks\n```"
        )

    if not any([pp_ready, ud_ready, db_ready]):
        st.error("No platforms configured. See the docstring at the top of this file for setup.")

    st.divider()
    sport       = st.selectbox("Sport", ["NBA", "WNBA"], key="ls_sport")
    min_edge    = st.slider("Min model edge to highlight", 0.0, 5.0, 1.5, step=0.5, key="ls_edge")
    stat_filter = st.selectbox("Stat filter", ["All", "points", "rebounds", "assists",
                                               "steals", "blocks", "threepm"], key="ls_stat")
    hide_no_model = st.checkbox("Hide players with no model data", value=False, key="ls_hide")


# ── Fetch helpers ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=300, show_spinner="Loading PrizePicks lines…")
def _get_pp_lines(sport: str) -> pd.DataFrame:
    try:
        payload = pp_fetch(LEAGUE_IDS[sport], pp_load_cookie())
        df = pp_parse(payload)
        if df.empty:
            return df
        df = df[df["stat"].notna()].copy()
        df["source"] = "PrizePicks"
        df = df.rename(columns={"pp_stat": "raw_stat", "game_time": "game_time"})
        return df
    except SystemExit:
        return pd.DataFrame()
    except Exception as e:
        st.warning(f"PrizePicks fetch error: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner="Loading Underdog lines…")
def _get_ud_lines(sport: str) -> pd.DataFrame:
    try:
        payload = ud_fetch(sport, ud_load_token())
        df = ud_parse(payload, sport)
        if df.empty:
            return df
        df = df[df["stat"].notna()].copy()
        df["source"] = "Underdog"
        df = df.rename(columns={"ud_stat": "raw_stat"})
        return df
    except SystemExit:
        return pd.DataFrame()
    except Exception as e:
        st.warning(f"Underdog fetch error: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner="Loading Dabble lines…")
def _get_db_lines(sport: str) -> pd.DataFrame:
    try:
        payload = db_fetch(sport, db_load_token())
        df = db_parse(payload)
        if df.empty:
            return df
        df = df[df["stat"].notna()].copy()
        df["source"] = "Dabble"
        df = df.rename(columns={"raw_stat": "raw_stat"})
        return df
    except SystemExit:
        return pd.DataFrame()
    except Exception as e:
        st.warning(f"Dabble fetch error: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner="Running model projections…")
def _score_all(sport: str) -> pd.DataFrame:
    """
    Merge all platform lines + model projections into one comparison table.
    Key: (normalized_player, stat) — one row per player-stat combination.
    """
    frames = []
    if pp_ready:
        frames.append(_get_pp_lines(sport))
    if ud_ready:
        frames.append(_get_ud_lines(sport))
    if db_ready:
        frames.append(_get_db_lines(sport))

    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()

    all_lines = pd.concat(frames, ignore_index=True)
    all_lines["_nkey"] = all_lines["player"].apply(_normalize_name)

    # Load DB + model once
    try:
        df_full  = load_db_data(sport)
        name_idx = _build_name_index(df_full)
    except Exception:
        df_full  = pd.DataFrame()
        name_idx = {}

    stats   = [s for s in all_lines["stat"].dropna().unique()]
    bundles = {s: load_model_bundle(sport, s) for s in stats}

    feat_cache = {}

    def _project(player, stat, opponent, is_home):
        if df_full.empty or stat not in bundles:
            return None, None, None
        db_name = _resolve_player_name(player, name_idx)
        p_data  = df_full[df_full["player_name"] == db_name]
        if len(p_data) < 5:
            return None, None, None
        db_opp    = _resolve_player_name(opponent, name_idx) if opponent else opponent
        cache_key = (db_name, db_opp, is_home)
        if cache_key not in feat_cache:
            feats = get_live_features(p_data, db_opp, df_full, sport=sport)
            feats["is_home"] = is_home
            feat_cache[cache_key] = feats
        feats      = feat_cache[cache_key]
        bfl, bmd, bce = bundles[stat]
        return predict_stat(bfl, feats), predict_stat(bmd, feats), predict_stat(bce, feats)

    # ── Build comparison table ─────────────────────────────────────────────────
    # Group by (normalized player name, stat) → one row showing all site lines
    groups = all_lines.groupby(["_nkey", "stat"])
    rows   = []

    for (nkey, stat), grp in groups:
        # Use first row for shared info
        first    = grp.iloc[0]
        player   = first["player"]
        team     = first["team"]
        opponent = first.get("opponent", "")
        is_home  = int(first.get("is_home", 1))
        game     = first.get("game_time", "")

        # Collect per-source lines
        pp_line = grp.loc[grp["source"] == "PrizePicks", "line"].values
        ud_line = grp.loc[grp["source"] == "Underdog",   "line"].values
        db_line = grp.loc[grp["source"] == "Dabble",     "line"].values

        pp_val = float(pp_line[0]) if len(pp_line) else None
        ud_val = float(ud_line[0]) if len(ud_line) else None
        db_val = float(db_line[0]) if len(db_line) else None

        # Line spread — max difference across sites (0 if only one site)
        available = [v for v in [pp_val, ud_val, db_val] if v is not None]
        line_diff = round(max(available) - min(available), 1) if len(available) >= 2 else 0.0

        # Model projection
        floor, median, ceiling = _project(player, stat, opponent, is_home)

        # Best line for over (lowest) and under (highest)
        best_over  = min(available) if available else None
        best_under = max(available) if available else None

        # Edge relative to each site
        edge_pp = round(median - pp_val, 2) if median is not None and pp_val is not None else None
        edge_ud = round(median - ud_val, 2) if median is not None and ud_val is not None else None
        edge_db = round(median - db_val, 2) if median is not None and db_val is not None else None

        # Best available edge (using the most favourable line)
        edges_abs = {k: abs(v) for k, v in {"PP": edge_pp, "UD": edge_ud, "DB": edge_db}.items() if v is not None}
        best_site  = max(edges_abs, key=edges_abs.get) if edges_abs else None
        best_edge  = {"PP": edge_pp, "UD": edge_ud, "DB": edge_db}.get(best_site)

        signal = ""
        if best_edge is not None:
            if best_edge >= min_edge:    signal = f"OVER ▲ @ {best_site}"
            elif best_edge <= -min_edge: signal = f"UNDER ▼ @ {best_site}"

        rows.append({
            "Player":      player,
            "Injury":      injury_badge(player, sport),
            "Team":        team,
            "Game":        game,
            "Stat":        stat,
            "PP Line":     pp_val,
            "UD Line":     ud_val,
            "DB Line":     db_val,
            "Line Diff":   line_diff,
            "Floor":       floor,
            "Median":      median,
            "Ceiling":     ceiling,
            "Best OVER @": best_over,
            "Best UNDER @": best_under,
            "Edge (PP)":   edge_pp,
            "Edge (UD)":   edge_ud,
            "Edge (DB)":   edge_db,
            "Best Signal": signal,
        })

    return pd.DataFrame(rows)


# ── Main view ──────────────────────────────────────────────────────────────────
if st.button("🔄 Refresh Lines", type="primary"):
    st.cache_data.clear()

with st.spinner("Fetching & comparing lines…"):
    df = _score_all(sport)

if df is None or df.empty:
    st.info(
        "No lines to compare yet.\n\n"
        "Make sure at least one platform is configured (see sidebar) "
        "and that games are scheduled today."
    )
    st.stop()

# ── Filters ───────────────────────────────────────────────────────────────────
view = df.copy()
if stat_filter != "All":
    view = view[view["Stat"] == stat_filter]
if hide_no_model:
    view = view[view["Median"].notna()]

# ── Summary metrics ────────────────────────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
m1.metric("Props compared",   len(view))
m2.metric("Line discrepancies", (view["Line Diff"] > 0).sum(),
          help="Props where at least two platforms have different lines")
m3.metric("Best signals",     view["Best Signal"].ne("").sum())
injured = view["Injury"].str.startswith("🏥").sum()
m4.metric("Injured (Out/Doubtful)", injured)

st.divider()

# ── Discrepancy highlights ─────────────────────────────────────────────────────
discord = view[view["Line Diff"] > 0].sort_values("Line Diff", ascending=False)
if not discord.empty:
    st.subheader("⚡ Line Discrepancies")
    st.caption(
        "Props where platforms disagree. The bigger the gap, the more important "
        "it is to pick the right site — or it reveals sharp line movement."
    )

    def _color_diff(val):
        try:
            v = float(val)
            if v >= 1.0: return "color: #4ade80; font-weight: bold"
            if v >= 0.5: return "color: #fbbf24"
            return ""
        except Exception:
            return ""

    def _color_signal(val):
        if "OVER" in str(val):  return "color: #4ade80; font-weight: bold"
        if "UNDER" in str(val): return "color: #f87171; font-weight: bold"
        return ""

    cols = ["Player", "Injury", "Stat", "PP Line", "UD Line", "DB Line",
            "Line Diff", "Median", "Best Signal"]
    cols = [c for c in cols if c in discord.columns]

    st.dataframe(
        discord[cols].style
            .map(_color_diff,   subset=["Line Diff"])
            .map(_color_signal, subset=["Best Signal"]),
        use_container_width=True,
        hide_index=True,
    )
    st.divider()

# ── Full comparison table ─────────────────────────────────────────────────────
st.subheader("📋 Full Comparison")
st.caption("Sorted by best absolute edge. Green = strong signal, yellow = lean.")

view_sorted = view.copy()
view_sorted["_ae"] = view_sorted[["Edge (PP)", "Edge (UD)", "Edge (DB)"]].abs().max(axis=1)
view_sorted = view_sorted.sort_values("_ae", ascending=False).drop(columns="_ae")

display_cols = [
    "Player", "Injury", "Team", "Game", "Stat",
    "PP Line", "UD Line", "DB Line", "Line Diff",
    "Floor", "Median", "Ceiling",
    "Edge (PP)", "Edge (UD)", "Edge (DB)", "Best Signal",
]
display_cols = [c for c in display_cols if c in view_sorted.columns]

def _color_edge(val):
    try:
        v = float(val)
        if abs(v) >= 3.5: return "color: #4ade80; font-weight: bold"
        if abs(v) >= 1.5: return "color: #fbbf24"
        return "color: #9ca3af"
    except Exception:
        return ""

edge_cols = [c for c in ["Edge (PP)", "Edge (UD)", "Edge (DB)"] if c in view_sorted.columns]

st.dataframe(
    view_sorted[display_cols].style
        .map(_color_edge,   subset=edge_cols)
        .map(_color_signal, subset=["Best Signal"]),
    use_container_width=True,
    hide_index=True,
)

# ── Export ─────────────────────────────────────────────────────────────────────
csv = view_sorted[display_cols].to_csv(index=False).encode()
st.download_button(
    "Export comparison to CSV", data=csv,
    file_name=f"lineshop_{sport}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.csv",
    mime="text/csv",
)
