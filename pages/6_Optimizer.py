"""
pages/6_Optimizer.py — PrizePicks Slate Optimizer

Fetches today's PrizePicks lines, scores every single-stat prop with the model,
then finds the optimal N-leg combination for your chosen entry type.

Requires a stored PrizePicks cookie (run `python3 fetch_prizepicks_lines.py --set-cookie`
once, then it persists in .prizepicks_cookie).
"""

import os
import sys
import itertools
import streamlit as st
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fetch_prizepicks_lines import (
    load_cookie, fetch_projections, parse_lines,
    load_model_bundle, load_db_data, _build_name_index,
    _resolve_player_name, predict_stat, LEAGUE_IDS, STAT_MAP,
    COOKIE_FILE, load_current_rosters, _normalize_name,
)
from features_core import get_live_features
from injury_feed import get_injury_map, RISKY_STATUSES, CAUTION_STATUSES

st.set_page_config(
    page_title="FMR PLYR | Slate Optimizer",
    page_icon="🎯",
    layout="wide",
)

st.title("🎯 Slate Optimizer")
st.caption(
    "Fetches today's PrizePicks lines, runs model projections, and finds "
    "the highest-edge N-leg combination for your entry type."
)

# ── Cookie guard ───────────────────────────────────────────────────────────────
if not COOKIE_FILE.exists():
    st.error(
        "No PrizePicks cookie found.\n\n"
        "Run this in your terminal once:\n"
        "```\npython3 fetch_prizepicks_lines.py --set-cookie\n```\n"
        "Then refresh this page."
    )
    st.stop()

# ── Sidebar controls ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Optimizer Settings")
    sport = st.selectbox("Sport", ["NBA", "WNBA"], key="opt_sport")
    entry_type = st.radio(
        "Entry Type",
        ["Flex (best edge, any direction)", "Demon (all OVER)", "Goblin (all UNDER)"],
        key="opt_entry",
    )
    n_legs = st.slider("Number of Legs", 2, 6, 3, key="opt_legs")
    min_edge = st.slider("Min edge per pick", 0.5, 6.0, 1.5, step=0.5, key="opt_min_edge")
    max_same_game = st.slider("Max picks from one game", 1, 4, 2, key="opt_max_game")
    exclude_injured = st.checkbox("Exclude Out/Doubtful players", value=True, key="opt_exclude_inj")
    show_all = st.checkbox("Show all scored picks below", value=True, key="opt_show_all")

st.divider()

# ── Fetch + score button ───────────────────────────────────────────────────────
if st.button("🔄 Fetch Lines & Build Slate", type="primary"):
    st.session_state["opt_results"] = None   # clear previous run

@st.cache_data(ttl=300, show_spinner="Fetching PrizePicks lines…")
def _fetch_and_score(sport: str) -> pd.DataFrame:
    """
    Fetch all PrizePicks lines for `sport`, score with model.
    Cached 5 minutes so re-renders don't re-hit the API.
    """
    cookie  = load_cookie()
    payload = fetch_projections(LEAGUE_IDS[sport], cookie)
    lines   = parse_lines(payload)
    if lines.empty:
        return pd.DataFrame()
    lines = lines[lines["stat"].notna()].copy()

    df_full  = load_db_data(sport)
    bundles  = {s: load_model_bundle(sport, s) for s in set(STAT_MAP.values()) - {None}}
    name_idx = _build_name_index(df_full) if not df_full.empty else {}
    roster   = load_current_rosters(sport)
    inj_map  = get_injury_map(sport)

    rows      = []
    feat_cache = {}

    for _, row in lines.iterrows():
        player  = row["player"]
        stat    = row["stat"]
        line    = row["line"]
        is_home = int(row.get("is_home", 1))
        team    = row.get("team", "")
        opp     = row.get("opponent", "")

        floor = median = ceiling = edge = None

        if not df_full.empty and stat in bundles:
            db_name    = _resolve_player_name(player, name_idx)
            p_data     = df_full[df_full["player_name"] == db_name]
            db_opp     = _resolve_player_name(opp, name_idx) if opp else opp

            if len(p_data) >= 5:
                cache_key = (db_name, db_opp, is_home)
                if cache_key not in feat_cache:
                    feats = get_live_features(p_data, db_opp, df_full, sport=sport)
                    feats["is_home"] = is_home
                    feat_cache[cache_key] = feats
                feats = feat_cache[cache_key]

                bfl, bmd, bce = bundles[stat]
                floor   = predict_stat(bfl, feats)
                median  = predict_stat(bmd, feats)
                ceiling = predict_stat(bce, feats)
                if median is not None and line is not None:
                    edge = round(median - line, 2)

        inj_info   = inj_map.get(_normalize_name(player))
        inj_status = inj_info["status"] if inj_info else ""
        inj_detail = inj_info["detail"] if inj_info else ""

        direction = ""
        if edge is not None:
            if edge > 0:  direction = "OVER"
            elif edge < 0: direction = "UNDER"

        rows.append({
            "player":    player,
            "team":      team,
            "opponent":  opp,
            "game":      f"{row.get('game_time', '')}",
            "game_key":  frozenset({team, opp}),   # used for same-game cap
            "stat":      row["pp_stat"],
            "_stat":     stat,
            "odds_type": row["odds_type"],
            "line":      line,
            "floor":     floor,
            "median":    median,
            "ceiling":   ceiling,
            "edge":      edge,
            "abs_edge":  abs(edge) if edge is not None else None,
            "direction": direction,
            "inj_status": inj_status,
            "inj_detail": inj_detail,
        })

    return pd.DataFrame(rows)


# ── Run when button pressed or on first load if cached ────────────────────────
run_now = st.button("🔄 Fetch Lines & Build Slate", type="primary", key="opt_run")

scored = None
try:
    scored = _fetch_and_score(sport)
except SystemExit:
    st.error(
        "Cookie expired or invalid. Re-run:\n"
        "```\npython3 fetch_prizepicks_lines.py --set-cookie\n```"
    )
    st.stop()
except Exception as e:
    st.error(f"Could not fetch lines: {e}")
    st.stop()

if scored is None or scored.empty:
    st.info("No lines returned. Either no games today or the cookie needs refreshing.")
    st.stop()

# ── Filter pool ───────────────────────────────────────────────────────────────
pool = scored[scored["edge"].notna()].copy()

if exclude_injured:
    risky = pool["inj_status"].str.lower().isin(RISKY_STATUSES)
    n_excluded = risky.sum()
    pool = pool[~risky]
    if n_excluded:
        st.info(f"Excluded {n_excluded} Out/Doubtful player(s) from slate.")

# Entry type filter
if "Demon" in entry_type:
    pool = pool[pool["direction"] == "OVER"]
elif "Goblin" in entry_type:
    pool = pool[pool["direction"] == "UNDER"]

pool = pool[pool["abs_edge"] >= min_edge].copy()

if pool.empty:
    st.warning(
        f"No picks meet the filter (min edge {min_edge}, entry type: {entry_type}). "
        "Try lowering the minimum edge."
    )
    st.stop()

# ── Combination search ─────────────────────────────────────────────────────────
# Pre-filter to top 30 by edge to keep C(n,k) manageable
top_pool = pool.nlargest(30, "abs_edge").reset_index(drop=True)

st.subheader(f"🏆 Best {n_legs}-Leg Slates")
st.caption(
    f"Searching {len(top_pool)} top picks "
    f"({'C(%d,%d)' % (len(top_pool), n_legs)} = "
    f"{len(list(itertools.combinations(range(min(len(top_pool), 30)), n_legs))):,} combos) — "
    f"max {max_same_game} picks per game."
)

@st.cache_data(show_spinner="Finding optimal combinations…")
def _find_best_combos(
    pool_json: str, n_legs: int, max_same_game: int, top_k: int = 10
) -> list[dict]:
    pool_df = pd.read_json(pool_json, orient="records")
    best    = []

    indices = list(pool_df.index)
    for combo in itertools.combinations(indices, n_legs):
        legs = pool_df.loc[list(combo)]
        # Respect same-game cap: count occurrences of each game_key
        game_counts = legs["game_key"].value_counts()
        if game_counts.max() > max_same_game:
            continue
        total_edge = float(legs["abs_edge"].sum())
        best.append((total_edge, list(combo)))

    best.sort(reverse=True, key=lambda x: x[0])
    results = []
    for rank, (total_edge, combo_idx) in enumerate(best[:top_k], 1):
        legs = pool_df.loc[combo_idx]
        results.append({
            "Rank":        rank,
            "Total Edge":  round(total_edge, 2),
            "Legs":        " | ".join(
                f"{r['player']} {r['direction']} {r['line']} {r['stat']} (edge {r['edge']:+.1f})"
                for _, r in legs.iterrows()
            ),
            "Games":       ", ".join(sorted({f"{r['team']} vs {r['opponent']}" for _, r in legs.iterrows()})),
            "Injury Flag": " / ".join(
                f"⚠️ {r['player']} ({r['inj_status']})"
                for _, r in legs.iterrows() if r["inj_status"]
            ),
        })
    return results

# Convert game_key (frozenset) to string for JSON serialization
top_pool_ser = top_pool.copy()
top_pool_ser["game_key"] = top_pool_ser["game_key"].apply(lambda s: str(sorted(s)))

combos = _find_best_combos(
    top_pool_ser.to_json(orient="records"),
    n_legs, max_same_game
)

if not combos:
    st.warning(
        "No valid combinations found with the current same-game cap. "
        "Try raising 'Max picks from one game'."
    )
else:
    combo_df = pd.DataFrame(combos)
    st.dataframe(combo_df, use_container_width=True, hide_index=True)

st.divider()

# ── All scored picks ───────────────────────────────────────────────────────────
if show_all:
    st.subheader("📋 All Scored Picks")
    st.caption("Sorted by absolute edge. Green = model strongly agrees with the play.")

    display = pool.copy()
    display["Injury"] = display.apply(
        lambda r: f"{'🏥' if r['inj_status'].lower() in RISKY_STATUSES else '⚠️'} {r['inj_status']}"
        if r["inj_status"] else "", axis=1
    )
    display = display.rename(columns={
        "player": "Player", "team": "Team", "opponent": "Opp",
        "stat": "Stat", "odds_type": "Type",
        "line": "Line", "floor": "Floor", "median": "Median", "ceiling": "Ceiling",
        "edge": "Edge", "direction": "Signal", "game": "Game",
    }).sort_values("abs_edge", ascending=False)

    display_cols = ["Player", "Injury", "Team", "Opp", "Stat", "Type",
                    "Line", "Floor", "Median", "Ceiling", "Edge", "Signal", "Game"]
    display_cols = [c for c in display_cols if c in display.columns]

    def _color_edge(val):
        try:
            v = float(val)
            if abs(v) >= 3.5:  return "color: #4ade80; font-weight: bold"
            if abs(v) >= 1.5:  return "color: #fbbf24"
            return "color: #9ca3af"
        except Exception:
            return ""

    st.dataframe(
        display[display_cols].style.map(_color_edge, subset=["Edge"]),
        use_container_width=True,
        hide_index=True,
    )

    # Summary stats
    overs  = (display["Signal"] == "OVER").sum()
    unders = (display["Signal"] == "UNDER").sum()
    avg_e  = display["abs_edge"].mean()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Picks in pool", len(display))
    c2.metric("OVER signals",  overs)
    c3.metric("UNDER signals", unders)
    c4.metric("Avg |Edge|",    f"{avg_e:.2f}")

    csv = display[display_cols].to_csv(index=False).encode()
    st.download_button(
        "Export picks to CSV", data=csv,
        file_name=f"slate_{sport}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
    )
