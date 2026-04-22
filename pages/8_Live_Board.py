"""
pages/8_Live_Board.py — Live PrizePicks Edge Board (NBA / WNBA)

One-click fetches today's board from PrizePicks, scores every single-stat prop
with the Poisson model, and displays a tiered edge list sorted by EV.

Tiers (Poisson EV):
  ELITE    — EV ≥ 10%   (~55%+ P(hit))
  SOLID    — EV ≥ 4%    (~52%+ P(hit))
  MARGINAL — EV ≥ 1%    (~50.5%+ P(hit))
  SKIP     — EV < 1%    (no meaningful edge)

Falls back to abs(edge) tiers when Poisson model not yet trained.
"""

import os
import sys
import streamlit as st
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fetch_prizepicks_lines import (
    load_cookie, fetch_projections, parse_lines,
    load_model_bundle, load_db_data, _build_name_index,
    _resolve_player_name, predict_stat, LEAGUE_IDS, STAT_MAP,
    COOKIE_FILE, load_current_rosters, _normalize_name, SPORT_GENDER,
)
from features_core import get_live_features
from injury_feed import get_injury_map, RISKY_STATUSES, CAUTION_STATUSES
from poisson_utils import load_poisson_bundle as _load_poisson, predict_mu_sigma, pick_ev

st.set_page_config(
    page_title="FMR PLYR | Live Edge Board",
    page_icon="⚡",
    layout="wide",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.tier-ELITE    {background:#0d2918;color:#4ade80;padding:3px 10px;border-radius:4px;font-weight:700;font-size:12px;font-family:monospace;}
.tier-SOLID    {background:#0c1f33;color:#60a5fa;padding:3px 10px;border-radius:4px;font-weight:700;font-size:12px;font-family:monospace;}
.tier-MARGINAL {background:#1c1400;color:#fbbf24;padding:3px 10px;border-radius:4px;font-weight:700;font-size:12px;font-family:monospace;}
.tier-SKIP     {background:#1c0a0a;color:#f87171;padding:3px 10px;border-radius:4px;font-weight:700;font-size:12px;font-family:monospace;}
</style>
""", unsafe_allow_html=True)

TIER_EMOJI  = {"ELITE": "🔥", "SOLID": "✅", "MARGINAL": "⚠️", "SKIP": "❌"}
TIER_BORDER = {"ELITE": "#4ade80", "SOLID": "#60a5fa", "MARGINAL": "#fbbf24", "SKIP": "#374151"}
TIER_BG     = {"ELITE": "#020f07", "SOLID": "#020b15", "MARGINAL": "#0a0800", "SKIP": "#080808"}

def _tier_badge(tier: str) -> str:
    return f'<span class="tier-{tier}">{TIER_EMOJI.get(tier, "")} {tier}</span>'


def _ev_to_tier(ev) -> str:
    """Convert Poisson EV to tier label."""
    if ev is None:
        return "SKIP"
    if ev >= 0.10:
        return "ELITE"
    if ev >= 0.04:
        return "SOLID"
    if ev >= 0.01:
        return "MARGINAL"
    return "SKIP"


def _edge_to_tier(abs_edge) -> str:
    """Fallback tier when Poisson model not available."""
    if abs_edge is None:
        return "SKIP"
    if abs_edge >= 4.0:
        return "ELITE"
    if abs_edge >= 2.5:
        return "SOLID"
    if abs_edge >= 1.5:
        return "MARGINAL"
    return "SKIP"


st.title("⚡ Live Edge Board")
st.caption(
    "Fetches today's PrizePicks lines for NBA / WNBA, scores every prop with the model, "
    "and surfaces edge sorted by Poisson EV."
)

# ── Cookie guard ──────────────────────────────────────────────────────────────
if not COOKIE_FILE.exists():
    st.error(
        "No PrizePicks cookie found.\n\n"
        "Run this in your terminal once:\n"
        "```\npython3 fetch_prizepicks_lines.py --set-cookie\n```\n"
        "Then refresh this page."
    )
    st.stop()

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Board Settings")
    sport = st.selectbox("Sport", ["NBA", "WNBA"], key="lb_sport")
    tiers = st.multiselect(
        "Tier Filter",
        ["ELITE", "SOLID", "MARGINAL", "SKIP"],
        default=["ELITE", "SOLID", "MARGINAL"],
        key="lb_tiers",
    )
    stat_filter = st.multiselect(
        "Stats",
        ["Points", "Rebounds", "Assists", "Steals", "Blocked Shots", "3-PT Made"],
        default=[],
        key="lb_stats",
        placeholder="All stats",
    )
    odds_filter = st.selectbox(
        "Odds Type", ["All", "standard", "demon", "goblin"], key="lb_odds"
    )
    exclude_injured = st.checkbox("Exclude Out/Doubtful", value=True, key="lb_inj")
    show_no_model   = st.checkbox("Show props without model", value=False, key="lb_nomodel")


# ── Scoring function ──────────────────────────────────────────────────────────
@st.cache_data(ttl=300, show_spinner="Fetching and scoring board…")
def fetch_and_score_board(sport: str) -> pd.DataFrame:
    cookie  = load_cookie()
    payload = fetch_projections(LEAGUE_IDS[sport], cookie)
    lines   = parse_lines(payload)
    if lines.empty:
        return pd.DataFrame()

    lines = lines[lines["stat"].notna()].copy()

    df_full  = load_db_data(sport)
    bundles  = {s: load_model_bundle(sport, s) for s in set(STAT_MAP.values()) - {None}}
    gender   = SPORT_GENDER.get(sport, "n")
    poisson_bundles = {s: _load_poisson(gender, s) for s in set(STAT_MAP.values()) - {None}}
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

        floor = median = ceiling = edge = p_over = p_under = ev = None
        model_found = False

        if not df_full.empty and stat in bundles:
            db_name = _resolve_player_name(player, name_idx)
            p_data  = df_full[df_full["player_name"] == db_name]

            if len(p_data) >= 5:
                pp_opp   = row.get("opponent", "")
                db_opp   = _resolve_player_name(pp_opp, name_idx) if pp_opp else pp_opp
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
                    model_found = True

                p_bun = poisson_bundles.get(stat)
                if p_bun is not None and line is not None:
                    mu, sigma = predict_mu_sigma(p_bun, feats)
                    if mu is not None:
                        p_over, p_under, ev = pick_ev(mu, line, sigma)

        # Tier
        tier = _ev_to_tier(ev) if ev is not None else _edge_to_tier(abs(edge) if edge is not None else None)

        # Direction: prefer Poisson, fall back to edge sign
        if ev is not None and ev > 0:
            direction = "OVER" if (p_over or 0) >= (p_under or 0) else "UNDER"
        elif edge is not None:
            direction = "OVER" if edge >= 0 else "UNDER"
        else:
            direction = ""

        inj_info   = inj_map.get(_normalize_name(player)) or {}
        inj_status = inj_info.get("status", "")

        rows.append({
            "player":     player,
            "team":       team,
            "opponent":   opp,
            "game":       row.get("game_time", ""),
            "pp_stat":    row["pp_stat"],
            "stat":       stat,
            "odds_type":  row["odds_type"],
            "line":       line,
            "floor":      floor,
            "median":     median,
            "ceiling":    ceiling,
            "edge":       edge,
            "p_over":     round(p_over,  3) if p_over  is not None else None,
            "p_under":    round(p_under, 3) if p_under is not None else None,
            "ev":         round(ev,      3) if ev      is not None else None,
            "direction":  direction,
            "tier":       tier,
            "model_found": model_found,
            "inj_status": inj_status,
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        # Sort: EV desc (nulls last), then abs edge
        df["_sort"] = df["ev"].fillna(df["edge"].abs().fillna(-99))
        df = df.sort_values("_sort", ascending=False).drop(columns="_sort")
    return df


# ── Fetch button ──────────────────────────────────────────────────────────────
col_btn, col_refresh = st.columns([2, 6])
with col_btn:
    run = st.button("🔄 Fetch Live Board", type="primary", key="lb_run")

board: pd.DataFrame | None = None
try:
    board = fetch_and_score_board(sport)
except SystemExit:
    st.error("Cookie expired. Re-run:\n```\npython3 fetch_prizepicks_lines.py --set-cookie\n```")
    st.stop()
except Exception as e:
    st.error(f"Could not fetch board: {e}")
    st.stop()

if board is None or board.empty:
    st.info("No lines returned. Either no games today or the cookie needs refreshing.")
    st.stop()

# ── Apply filters ─────────────────────────────────────────────────────────────
display = board.copy()

if exclude_injured:
    n_excl = display["inj_status"].str.lower().isin(RISKY_STATUSES).sum()
    display = display[~display["inj_status"].str.lower().isin(RISKY_STATUSES)]
    if n_excl:
        st.info(f"Excluded {n_excl} Out/Doubtful player(s).")

if not show_no_model:
    display = display[display["model_found"]]

if tiers:
    display = display[display["tier"].isin(tiers)]

if stat_filter:
    display = display[display["pp_stat"].isin(stat_filter)]

if odds_filter != "All":
    display = display[display["odds_type"] == odds_filter]

if display.empty:
    st.warning("No props match current filters. Try loosening the tier filter or enabling 'Show props without model'.")
    st.stop()

# ── Summary metrics ───────────────────────────────────────────────────────────
m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Total Props",   len(display))
m2.metric("🔥 Elite",     int((display["tier"] == "ELITE").sum()))
m3.metric("✅ Solid",     int((display["tier"] == "SOLID").sum()))
m4.metric("⚠️ Marginal",  int((display["tier"] == "MARGINAL").sum()))
avg_ev = display["ev"].dropna().mean()
m5.metric("Avg EV",       f"{avg_ev:+.1%}" if pd.notna(avg_ev) else "—")
m6.metric("No Model",     int((~display["model_found"]).sum()))

_poisson_live = display["ev"].notna().any()
if not _poisson_live:
    st.warning(
        "Poisson models not found — tiers are based on median edge only. "
        "Run `python3 predict_team.py --gender N` (and B for WNBA) to enable EV tiers."
    )

st.divider()

# ── Card view ─────────────────────────────────────────────────────────────────
for _, row in display.iterrows():
    tier   = row["tier"]
    border = TIER_BORDER.get(tier, "#374151")
    bg     = TIER_BG.get(tier, "#080808")
    side   = row["direction"]

    st.markdown(
        f'<div style="background:{bg};border-left:4px solid {border};'
        f'border-radius:6px;padding:10px 16px;margin:4px 0;">',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5, c6, c7, c8 = st.columns([2.5, 0.8, 0.9, 0.8, 0.8, 0.8, 1.2, 1.0])

    # Player / context
    inj = row["inj_status"]
    inj_icon = " 🏥" if inj.lower() in RISKY_STATUSES else (" ⚠️" if inj.lower() in CAUTION_STATUSES else "")
    odds_badge = " 😈" if row["odds_type"] == "demon" else " 👺" if row["odds_type"] == "goblin" else ""
    c1.markdown(f"**{row['player']}**{inj_icon} · *{row['team']}*{odds_badge}")

    c2.markdown(f"`{row['pp_stat']}`")

    # Line + model projection
    line_md = f"Line: **{row['line']}**"
    if row["median"] is not None:
        line_md += f'<br><span style="color:#9ca3af;font-size:11px;">proj: {row["median"]:.1f}</span>'
    c3.markdown(line_md, unsafe_allow_html=True)

    # Direction
    arrow = "⬆️" if side == "OVER" else ("⬇️" if side == "UNDER" else "—")
    c4.markdown(f"{arrow} **{side}**" if side else "—")

    # P(hit)
    p_hit = row["p_over"] if side == "OVER" else row["p_under"]
    c5.markdown(f"{p_hit:.1%}" if p_hit is not None else "—")

    # Edge
    if row["edge"] is not None:
        edge_color = "#4ade80" if abs(row["edge"]) >= 2.5 else "#fbbf24" if abs(row["edge"]) >= 1.5 else "#9ca3af"
        c6.markdown(f'<span style="color:{edge_color};font-weight:600">{row["edge"]:+.1f}</span>', unsafe_allow_html=True)
    else:
        c6.markdown("—")

    # Tier badge
    c7.markdown(_tier_badge(tier) if row["model_found"] else '<span style="color:#6b7280;font-size:11px;">NO MODEL</span>', unsafe_allow_html=True)

    # EV
    if row["ev"] is not None:
        ev_color = "#4ade80" if row["ev"] >= 0.10 else "#60a5fa" if row["ev"] >= 0.04 else "#fbbf24" if row["ev"] >= 0.01 else "#9ca3af"
        c8.markdown(f'<span style="color:{ev_color};font-weight:700">EV {row["ev"]:+.3f}</span>', unsafe_allow_html=True)
    elif row["edge"] is not None:
        c8.markdown(f"edge {row['edge']:+.1f}")

    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

# ── Export ────────────────────────────────────────────────────────────────────
export_cols = ["player", "team", "opponent", "pp_stat", "odds_type",
               "line", "floor", "median", "ceiling",
               "edge", "p_over", "p_under", "ev", "direction", "tier", "game"]
export_cols = [c for c in export_cols if c in display.columns]

st.download_button(
    "📥 Export to CSV",
    data=display[export_cols].to_csv(index=False).encode(),
    file_name=f"edge_board_{sport}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.csv",
    mime="text/csv",
)
