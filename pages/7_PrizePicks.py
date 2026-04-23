"""
pages/7_PrizePicks.py — Live PrizePicks Edge Board (NBA / WNBA)

Unified live board: fetches today's standard lines, scores every prop with
Tweedie Poisson models, and surfaces edge sorted by EV.

Features:
  - Cookie management (paste-to-update, persists to disk)
  - EV-based tier system (ELITE / SOLID / MARGINAL / SKIP)
  - Kelly % sizing column (half-Kelly, capped at 10%)
  - "Last fetched at" timestamp
  - Prediction auto-tracking for grading
  - Injury exclusion filter
  - CSV export
"""
import streamlit as st
import pandas as pd
import sys
import os
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fetch_prizepicks_lines import (
    fetch_projections, parse_lines,
    load_model_bundle, predict_stat,
    load_db_data, load_current_rosters,
    _build_name_index, _resolve_player_name, _normalize_name,
    LEAGUE_IDS, STAT_MAP, SPORT_GENDER,
    COOKIE_FILE, save_cookie,
)
from features_core import get_live_features
from poisson_utils import load_poisson_bundle, predict_mu_sigma, pick_ev
from grade import save_prediction
from injury_feed import injury_badge, get_injury_map, RISKY_STATUSES, CAUTION_STATUSES

st.set_page_config(
    page_title="FMR PLYR | Live Edge Board",
    page_icon="⚡",
    layout="wide",
)

# ── Styling ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.tier-ELITE    {background:#0d2918;color:#4ade80;padding:4px 12px;border-radius:4px;font-weight:700;font-size:12px;font-family:monospace;}
.tier-SOLID    {background:#0c1f33;color:#60a5fa;padding:4px 12px;border-radius:4px;font-weight:700;font-size:12px;font-family:monospace;}
.tier-MARGINAL {background:#1c1400;color:#fbbf24;padding:4px 12px;border-radius:4px;font-weight:700;font-size:12px;font-family:monospace;}
.tier-SKIP     {background:#1c0a0a;color:#f87171;padding:4px 12px;border-radius:4px;font-weight:700;font-size:12px;font-family:monospace;}
</style>
""", unsafe_allow_html=True)

TIER_EMOJI  = {"ELITE": "🔥", "SOLID": "✅", "MARGINAL": "⚠️", "SKIP": "❌"}
TIER_BORDER = {"ELITE": "#4ade80", "SOLID": "#60a5fa", "MARGINAL": "#fbbf24", "SKIP": "#374151"}
TIER_BG     = {"ELITE": "#020f07", "SOLID": "#020b15", "MARGINAL": "#0a0800", "SKIP": "#080808"}

STAT_LABELS = {
    "points":   "Points",
    "rebounds": "Rebounds",
    "assists":  "Assists",
    "steals":   "Steals",
    "blocks":   "Blocked Shots",
    "threepm":  "3-PT Made",
}


def _tier_badge(tier: str) -> str:
    return f'<span class="tier-{tier}">{TIER_EMOJI.get(tier, "")} {tier}</span>'


def _ev_to_tier(ev) -> str:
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
    """Fallback tier when Poisson model unavailable."""
    if abs_edge is None:
        return "SKIP"
    if abs_edge >= 4.0:
        return "ELITE"
    if abs_edge >= 2.5:
        return "SOLID"
    if abs_edge >= 1.5:
        return "MARGINAL"
    return "SKIP"


def _kelly_pct(p_hit: float | None) -> str | None:
    """Half-Kelly percentage for a pick'em leg (2x payout). Capped at 10%."""
    if p_hit is None or p_hit <= 0.5:
        return None
    full_kelly = 2 * p_hit - 1   # EV = full-Kelly for even-money bets
    half_kelly = full_kelly / 2
    return f"{min(half_kelly, 0.10):.1%}"


# ── Page header ────────────────────────────────────────────────────────────────
st.title("⚡ Live Edge Board — NBA / WNBA")
st.caption(
    "Standard lines only · Tweedie Poisson EV · Half-Kelly sizing · Auto-tracks predictions"
)

# ── Cookie management ──────────────────────────────────────────────────────────
_saved_cookie = COOKIE_FILE.read_text().strip() if COOKIE_FILE.exists() else ""

with st.expander(
    "🍪 PrizePicks Cookie" + (" ✅ saved" if _saved_cookie else " — not set"),
    expanded=not bool(_saved_cookie),
):
    if _saved_cookie:
        st.success("Cookie loaded. Paste a new one below to replace it (cookies expire ~24 hrs).")
    else:
        st.caption(
            "1. Open prizepicks.com and log in.\n"
            "2. DevTools → Network → reload → click any api.prizepicks.com request.\n"
            "3. Find the **Cookie** request header, copy the full value, paste below."
        )
    new_cookie = st.text_area(
        "Paste updated cookie here", height=80,
        placeholder="__cf_bm=...; _pp_session=...; ...",
        key="pp_cookie_input",
    )
    if st.button("💾 Save Cookie", key="pp_save_cookie"):
        if new_cookie.strip():
            save_cookie(new_cookie.strip())
            st.success("Cookie saved.")
            st.rerun()
        else:
            st.warning("Nothing to save — paste a cookie first.")

cookie = COOKIE_FILE.read_text().strip() if COOKIE_FILE.exists() else ""
if not cookie:
    st.warning("No cookie saved. Paste your PrizePicks cookie above to get started.")
    st.stop()

# ── Sidebar controls ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Board Settings")
    sport        = st.selectbox("Sport", ["NBA", "WNBA"], key="pp_sport")
    f_tiers      = st.multiselect(
        "Tier Filter",
        ["ELITE", "SOLID", "MARGINAL", "SKIP"],
        default=["ELITE", "SOLID", "MARGINAL"],
        key="pp_tiers",
    )
    f_stats      = st.multiselect(
        "Stat Filter",
        list(STAT_LABELS.values()),
        default=[],
        key="pp_stats",
        placeholder="All stats",
    )
    excl_injured = st.checkbox("Exclude Out/Doubtful", value=True, key="pp_excl_inj")
    model_only   = st.checkbox("Only props with model data", value=True, key="pp_model_only")
    track_preds  = st.checkbox("Track predictions (auto-grade)", value=True, key="pp_track")

# ── Fetch button ───────────────────────────────────────────────────────────────
col_btn, col_ts = st.columns([2, 6])
with col_btn:
    run_fetch = st.button("🔄 Fetch Live Board", type="primary", use_container_width=True)

with col_ts:
    last_fetch = st.session_state.get("pp_last_fetch")
    if last_fetch:
        st.caption(f"Last fetched: **{last_fetch}**")

if run_fetch:
    with st.spinner(f"Fetching {sport} standard lines from PrizePicks…"):
        try:
            payload  = fetch_projections(LEAGUE_IDS[sport], cookie, odds_type="standard")
            lines_df = parse_lines(payload)
        except SystemExit:
            st.error("Cookie expired or invalid — paste a fresh cookie above.")
            st.stop()
        except Exception as e:
            st.error(f"Failed to fetch: {e}")
            st.stop()

    if lines_df.empty:
        st.warning("No lines returned. Either no games today or the cookie needs refreshing.")
        st.stop()

    lines_df = lines_df[lines_df["stat"].notna()].copy()

    # Load DB + models
    try:
        df_full = load_db_data(sport)
    except Exception as e:
        st.warning(f"Could not load DB: {e}")
        df_full = pd.DataFrame()

    bundles         = {}
    poisson_bundles = {}
    gender_code     = SPORT_GENDER.get(sport, "n")
    for stat in set(STAT_MAP.values()) - {None}:
        bfl, bmd, bce = load_model_bundle(sport, stat)
        bundles[stat] = (bfl, bmd, bce)
        poisson_bundles[stat] = load_poisson_bundle(gender_code, stat)

    name_index = _build_name_index(df_full) if not df_full.empty else {}
    roster_map = load_current_rosters(sport)
    inj_map    = get_injury_map(sport)
    feat_cache = {}
    results    = []

    progress = st.progress(0)
    total    = len(lines_df)

    for i, (_, row) in enumerate(lines_df.iterrows()):
        progress.progress((i + 1) / total)
        player  = row["player"]
        stat    = row["stat"]
        line    = row["line"]
        is_home = int(row.get("is_home", 1))
        pp_team = row.get("team", "")

        floor = median = ceiling = edge = p_hit = p_other = ev_val = None
        model_found = False
        new_team    = False

        if not df_full.empty and stat in bundles:
            db_name = _resolve_player_name(player, name_index)
            p_data  = df_full[df_full["player_name"] == db_name]

            if len(p_data) >= 5:
                model_found = True

                roster_team = roster_map.get(_normalize_name(player), "")
                if roster_team and pp_team and _normalize_name(roster_team) != _normalize_name(pp_team):
                    new_team = True

                pp_opp    = row.get("opponent", "")
                db_opp    = _resolve_player_name(pp_opp, name_index) if pp_opp else pp_opp
                cache_key = (db_name, db_opp, is_home)

                if cache_key not in feat_cache:
                    feats = get_live_features(p_data, db_opp, df_full, sport=sport)
                    feats["is_home"] = is_home
                    feat_cache[cache_key] = feats
                feats = feat_cache[cache_key]

                bfl, bmd, bce = bundles[stat]
                floor   = predict_stat(bfl, feats) if bfl else None
                median  = predict_stat(bmd, feats) if bmd else None
                ceiling = predict_stat(bce, feats) if bce else None

                if median is not None and line is not None:
                    edge = round(median - line, 2)

                p_bun = poisson_bundles.get(stat)
                if p_bun is not None and line is not None:
                    mu, sigma = predict_mu_sigma(p_bun, feats)
                    if mu is not None:
                        po, pu, ev = pick_ev(mu, line, sigma)
                        ev_val  = ev
                        if po >= pu:
                            p_hit, p_other = po, pu
                        else:
                            p_hit, p_other = pu, po

        # Tier: EV primary, abs(edge) fallback
        tier = _ev_to_tier(ev_val) if ev_val is not None else _edge_to_tier(abs(edge) if edge is not None else None)

        # Direction
        if ev_val is not None:
            side = "OVER" if (p_hit is not None and p_hit == (
                pick_ev(predict_mu_sigma(poisson_bundles.get(stat), feat_cache.get((
                    _resolve_player_name(player, name_index),
                    _resolve_player_name(row.get("opponent",""), name_index) if row.get("opponent","") else "",
                    int(row.get("is_home",1))
                ), {}))[0] if poisson_bundles.get(stat) else 0) and p_hit >= 0.5
            ) else "UNDER") else (
                "OVER" if (edge is not None and edge >= 0) else ("UNDER" if edge is not None else "—")
            )
        elif edge is not None:
            side = "OVER" if edge >= 0 else "UNDER"
        else:
            side = "—"

        # Simpler direction: use edge sign, since p_hit is already the winning side
        if ev_val is not None and edge is not None:
            side = "OVER" if edge >= 0 else "UNDER"
        elif ev_val is not None:
            side = "OVER"  # mu > line implied by positive EV on over
        elif edge is not None:
            side = "OVER" if edge >= 0 else "UNDER"
        else:
            side = "—"

        inj_status = inj_map.get(_normalize_name(player), {}).get("status", "")

        results.append({
            "player":       player,
            "inj_status":   inj_status,
            "inj_badge":    injury_badge(player, sport),
            "team":         pp_team,
            "opponent":     row.get("opponent", ""),
            "is_home":      is_home,
            "stat_label":   STAT_LABELS.get(stat, stat or ""),
            "_stat":        stat,
            "line":         line,
            "floor":        floor,
            "median":       median,
            "ceiling":      ceiling,
            "edge":         edge,
            "p_hit":        round(p_hit, 3) if p_hit is not None else None,
            "ev":           round(ev_val, 3) if ev_val is not None else None,
            "kelly":        _kelly_pct(p_hit),
            "side":         side,
            "tier":         tier,
            "model_found":  model_found,
            "new_team":     new_team,
            "game_date":    row.get("game_date_et", ""),
            "game_time":    row.get("game_time", ""),
        })

    progress.empty()
    board_df = pd.DataFrame(results)

    # Sort by EV desc (nulls last), then abs(edge) desc
    if not board_df.empty:
        board_df["_sort"] = board_df["ev"].fillna(board_df["edge"].abs().fillna(-99) * 0.01)
        board_df = board_df.sort_values("_sort", ascending=False).drop(columns="_sort")

    # Track predictions
    if track_preds and not board_df.empty:
        trackable = board_df[
            board_df["side"].isin(["OVER", "UNDER"]) &
            board_df["median"].notna() &
            board_df["opponent"].str.strip().ne("") &
            ~board_df["inj_status"].str.lower().isin(RISKY_STATUSES)
        ]
        saved = 0
        for _, r in trackable.iterrows():
            pid = save_prediction(
                sport=sport, player=r["player"],
                team=r["team"], opponent=r["opponent"],
                stat=r["_stat"], line=r["line"],
                pred_floor=r["floor"], pred_median=r["median"], pred_ceiling=r["ceiling"],
                game_date=r["game_date"].replace("-", "/") if r["game_date"] else None,
                p_hit=r["p_hit"] if pd.notna(r.get("p_hit")) else None,
            )
            if pid:
                saved += 1
        st.caption(f"📌 {saved} prediction(s) tracked for auto-grading.")

    st.session_state["pp_board"]       = board_df
    st.session_state["pp_board_sport"] = sport
    st.session_state["pp_last_fetch"]  = datetime.now().strftime("%I:%M %p")
    st.rerun()

# ── Display board ──────────────────────────────────────────────────────────────
board_df = st.session_state.get("pp_board")

if board_df is None:
    st.info("Hit **Fetch Live Board** to load today's props.")
    st.stop()

if board_df.empty:
    st.info("Board is empty after filtering.")
    st.stop()

# Apply filters
display = board_df.copy()

if excl_injured:
    n_excl  = display["inj_status"].str.lower().isin(RISKY_STATUSES).sum()
    display = display[~display["inj_status"].str.lower().isin(RISKY_STATUSES)]
    if n_excl:
        st.info(f"Excluded {n_excl} Out/Doubtful player(s).")

if model_only:
    display = display[display["model_found"]]

if f_tiers:
    display = display[display["tier"].isin(f_tiers)]

if f_stats:
    display = display[display["stat_label"].isin(f_stats)]

if display.empty:
    st.warning("No props match current filters. Try loosening the tier or stat filter.")
    st.stop()

# ── Summary metrics ────────────────────────────────────────────────────────────
m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Total Props",  len(display))
m2.metric("🔥 Elite",    int((display["tier"] == "ELITE").sum()))
m3.metric("✅ Solid",    int((display["tier"] == "SOLID").sum()))
m4.metric("⚠️ Marginal", int((display["tier"] == "MARGINAL").sum()))
avg_ev = display["ev"].dropna().mean()
m5.metric("Avg EV",      f"{avg_ev:+.1%}" if pd.notna(avg_ev) else "—")
overs  = (display["side"] == "OVER").sum()
unders = (display["side"] == "UNDER").sum()
m6.metric("OVER / UNDER", f"{overs} / {unders}")

if display["ev"].isna().all():
    st.warning(
        "Poisson models not found — tiers are edge-based only. "
        "Run `python3 predict_team.py --gender N` (and B for WNBA) to enable EV tiers."
    )

st.divider()

# ── Card view ──────────────────────────────────────────────────────────────────
for _, row in display.iterrows():
    tier   = row["tier"]
    side   = row["side"]
    border = TIER_BORDER.get(tier, "#374151")
    bg     = TIER_BG.get(tier, "#080808")

    st.markdown(
        f'<div style="background:{bg};border-left:4px solid {border};'
        f'border-radius:6px;padding:10px 16px;margin:4px 0;">',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5, c6, c7, c8, c9 = st.columns([2.5, 0.7, 0.7, 0.8, 0.7, 0.7, 0.8, 1.1, 0.9])

    home_away    = "🏠" if row.get("is_home") else "✈️"
    inj_str      = f" {row['inj_badge']}" if row.get("inj_badge") else ""
    inj_warn     = " ⚠️" if row["inj_status"].lower() in CAUTION_STATUSES else ""
    new_team_str = " 🔄" if row.get("new_team") else ""
    opp_str      = f" vs {row['opponent']}" if row.get("opponent") else ""

    c1.markdown(
        f"**{row['player']}**{inj_str}{inj_warn}{new_team_str} "
        f"· *{row['team']}* {home_away}{opp_str}"
    )
    c2.markdown(f"`{row['stat_label']}`")

    line_str = f"**{row['line']}**"
    if pd.notna(row.get("median")):
        line_str += f'<br><span style="color:#9ca3af;font-size:11px;">proj: {row["median"]:.1f}</span>'
    c3.markdown(line_str, unsafe_allow_html=True)

    if pd.notna(row.get("floor")) and pd.notna(row.get("ceiling")):
        c4.markdown(
            f'<span style="color:#9ca3af;font-size:11px;">'
            f'🧊{row["floor"]:.1f}–🔥{row["ceiling"]:.1f}</span>',
            unsafe_allow_html=True,
        )
    else:
        c4.markdown("—")

    arrow = "⬆️" if side == "OVER" else ("⬇️" if side == "UNDER" else "—")
    edge_color = "#4ade80" if (row.get("edge") or 0) > 0 else "#f87171"
    c5.markdown(
        f'{arrow} **{side}**'
        + (f'<br><span style="color:{edge_color};font-size:11px;">'
           f'{row["edge"]:+.1f}</span>' if pd.notna(row.get("edge")) else ""),
        unsafe_allow_html=True,
    )

    if pd.notna(row.get("p_hit")):
        c6.markdown(f"**{row['p_hit']:.1%}**")
    else:
        c6.markdown("—")

    if pd.notna(row.get("ev")):
        ev_color = "#4ade80" if row["ev"] >= 0.10 else "#60a5fa" if row["ev"] >= 0.04 else "#fbbf24"
        c7.markdown(
            f'<span style="color:{ev_color};font-weight:700;font-family:monospace">'
            f'EV {row["ev"]:+.3f}</span>',
            unsafe_allow_html=True,
        )
    else:
        c7.markdown("—")

    # Kelly % column
    kelly = row.get("kelly")
    if kelly:
        c8.markdown(
            f'<span style="color:#a78bfa;font-weight:600;font-family:monospace">'
            f'HK {kelly}</span>',
            unsafe_allow_html=True,
        )
    else:
        c8.markdown("—")

    c9.markdown(
        _tier_badge(tier) if row["model_found"] else
        '<span style="color:#6b7280;font-size:11px;">NO MODEL</span>',
        unsafe_allow_html=True,
    )

    if row.get("game_time"):
        st.markdown(
            f'&nbsp;&nbsp;<span style="color:#6b7280;font-size:11px;">'
            f'🕐 {row["game_time"]}</span>',
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

# ── Export ─────────────────────────────────────────────────────────────────────
export_cols = [
    "player", "team", "opponent", "stat_label", "line",
    "floor", "median", "ceiling", "edge", "p_hit", "ev", "kelly",
    "side", "tier", "game_time",
]
export_cols = [c for c in export_cols if c in display.columns]

st.download_button(
    "📥 Export CSV",
    display[export_cols].to_csv(index=False),
    file_name=f"edge_board_{sport}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.csv",
    mime="text/csv",
    use_container_width=True,
)
