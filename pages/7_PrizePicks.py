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
    COOKIE_FILE, save_cookie, _sanitize_cookie,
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


# EV tier thresholds per sport.
# WNBA uses looser cutoffs — smaller sample = noisier EV estimates; tighter thresholds
# would suppress too many real edges relative to the NBA.
_EV_THRESHOLDS = {
    "NBA":  (0.10, 0.04, 0.01),   # ELITE / SOLID / MARGINAL
    "WNBA": (0.07, 0.03, 0.005),  # looser: smaller N, wider confidence intervals
}
_EDGE_THRESHOLDS = {
    "NBA":  (4.0, 2.5, 1.5),
    "WNBA": (3.0, 2.0, 1.0),
}


def _ev_to_tier(ev, sport: str = "NBA") -> str:
    if ev is None:
        return "SKIP"
    e, s, m = _EV_THRESHOLDS.get(sport, _EV_THRESHOLDS["NBA"])
    if ev >= e:
        return "ELITE"
    if ev >= s:
        return "SOLID"
    if ev >= m:
        return "MARGINAL"
    return "SKIP"


def _edge_to_tier(abs_edge, sport: str = "NBA") -> str:
    """Fallback tier when Poisson model unavailable."""
    if abs_edge is None:
        return "SKIP"
    e, s, m = _EDGE_THRESHOLDS.get(sport, _EDGE_THRESHOLDS["NBA"])
    if abs_edge >= e:
        return "ELITE"
    if abs_edge >= s:
        return "SOLID"
    if abs_edge >= m:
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
_saved_cookie = _sanitize_cookie(COOKIE_FILE.read_text()) if COOKIE_FILE.exists() else ""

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

cookie = _sanitize_cookie(COOKIE_FILE.read_text()) if COOKIE_FILE.exists() else ""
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

    # Drop Demon / Goblin lines — these are OVER-only bets with non-standard
    # multipliers. They are not comparable to standard pick'em props and would
    # inflate hit-rate stats since the model trivially predicts UNDER on them.
    if "odds_type" in lines_df.columns:
        demon_goblin = lines_df[lines_df["odds_type"].isin(["demon", "goblin"])]
        if not demon_goblin.empty:
            st.caption(f"ℹ️ Excluded {len(demon_goblin)} Demon/Goblin line(s) — standard picks only.")
        lines_df = lines_df[lines_df["odds_type"] == "standard"].copy()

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
                        # Sanity-check: if the Poisson mu is more than 30% off from
                        # the player's own ewma, the model is extrapolating out-of-sample.
                        # Fall back to ewma as mu with sigma = 40% of ewma (typical spread).
                        ewma_ref = feats.get("ewma_pts") or feats.get("ewma_reb") or feats.get("ewma_ast") or mu
                        if ewma_ref > 1.0 and abs(mu - ewma_ref) / ewma_ref > 0.30:
                            mu    = ewma_ref
                            sigma = max(ewma_ref * 0.40, 1.5)
                        # Cap probabilities at 97% — true 100% confidence is never warranted
                        po, pu, ev = pick_ev(mu, line, sigma)
                        po = min(po, 0.97); pu = min(pu, 0.97)
                        ev = round(max(po, pu) * 2 - 1, 4)
                        ev_val = ev
                        # Store both sides — p_hit will be aligned to side below
                        _po, _pu = po, pu

        # Tier: EV primary, abs(edge) fallback — thresholds are sport-specific
        tier = _ev_to_tier(ev_val, sport) if ev_val is not None else _edge_to_tier(abs(edge) if edge is not None else None, sport)

        # Direction: median model edge takes priority; Poisson is fallback
        if edge is not None:
            side = "OVER" if edge >= 0 else "UNDER"
        elif ev_val is not None:
            side = "OVER" if (_po >= _pu) else "UNDER"
        else:
            side = "—"

        # p_hit must match the displayed side — never show the opposite side's probability
        if ev_val is not None:
            p_hit = _po if side == "OVER" else _pu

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
        board_df["_sort"] = board_df["ev"].fillna(pd.to_numeric(board_df["edge"], errors="coerce").abs().fillna(-99) * 0.01)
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

# ── Quick Line Check (spot-check any player/line without a full board fetch) ───
with st.expander("🔍 Quick Line Check", expanded=False):
    st.caption("Check any player against a custom line instantly — no board fetch needed.")
    sc1, sc2, sc3 = st.columns([2, 1, 1])
    sc_player = sc1.text_input("Player name", placeholder="e.g. LeBron James", key="sc_player")
    sc_stat   = sc2.selectbox("Stat", list(STAT_LABELS.keys()),
                              format_func=lambda k: STAT_LABELS[k], key="sc_stat")
    sc_line   = sc3.number_input("Line", min_value=0.0, max_value=100.0, value=20.5, step=0.5, key="sc_line")
    sc_sport  = st.session_state.get("pp_sport", "NBA")

    if st.button("⚡ Check Line", key="sc_run") and sc_player.strip():
        with st.spinner("Running model…"):
            try:
                _sc_df = load_db_data(sc_sport)
                _sc_ni = _build_name_index(_sc_df) if not _sc_df.empty else {}
                _sc_db_name = _resolve_player_name(sc_player.strip(), _sc_ni)
                _sc_pdata   = _sc_df[_sc_df["player_name"] == _sc_db_name]

                if len(_sc_pdata) < 5:
                    st.warning(f"'{sc_player}' not found or fewer than 5 games. Check spelling.")
                else:
                    _sc_feats = get_live_features(_sc_pdata, "", _sc_df, sport=sc_sport)
                    _sc_feats["is_home"] = 1

                    _sc_bfl, _sc_bmd, _sc_bce = load_model_bundle(sc_sport, sc_stat)
                    _sc_floor  = predict_stat(_sc_bfl, _sc_feats)
                    _sc_median = predict_stat(_sc_bmd, _sc_feats)
                    _sc_ceil   = predict_stat(_sc_bce, _sc_feats)
                    _sc_edge   = round(_sc_median - sc_line, 2) if _sc_median is not None else None

                    gender_code = SPORT_GENDER.get(sc_sport, "n")
                    _sc_pbun = load_poisson_bundle(gender_code, sc_stat)
                    _sc_p_hit = _sc_ev = _sc_kelly = None
                    if _sc_pbun is not None and _sc_median is not None:
                        _sc_mu, _sc_sigma = predict_mu_sigma(_sc_pbun, _sc_feats)
                        if _sc_mu is not None:
                            _sc_po, _sc_pu, _sc_ev = pick_ev(_sc_mu, sc_line, _sc_sigma)
                            _sc_p_hit = _sc_po if (_sc_edge or 0) >= 0 else _sc_pu
                            if _sc_p_hit > 0.5:
                                _sc_kelly = min((2 * _sc_p_hit - 1) / 2, 0.10)

                    _sc_tier = _ev_to_tier(_sc_ev, sc_sport) if _sc_ev is not None else \
                               _edge_to_tier(abs(_sc_edge) if _sc_edge is not None else None, sc_sport)

                    sc_m1, sc_m2, sc_m3, sc_m4, sc_m5, sc_m6 = st.columns(6)
                    sc_m1.metric("Floor",   f"{_sc_floor:.1f}"  if _sc_floor  is not None else "—")
                    sc_m2.metric("Median",  f"{_sc_median:.1f}" if _sc_median is not None else "—")
                    sc_m3.metric("Ceiling", f"{_sc_ceil:.1f}"   if _sc_ceil   is not None else "—")
                    sc_m4.metric("Edge",    f"{_sc_edge:+.1f}"  if _sc_edge   is not None else "—")
                    sc_m5.metric("P(hit)",  f"{_sc_p_hit:.1%}"  if _sc_p_hit  is not None else "—")
                    sc_m6.metric("EV",      f"{_sc_ev:+.3f}"    if _sc_ev     is not None else "—")

                    _side = "OVER" if (_sc_edge or 0) >= 0 else "UNDER"
                    st.markdown(
                        f"{_tier_badge(_sc_tier)} &nbsp;·&nbsp; **{_sc_db_name}** "
                        f"{STAT_LABELS[sc_stat]} **{sc_line}** → {_side}"
                        + (f" &nbsp;·&nbsp; HK **{_sc_kelly:.1%}**" if _sc_kelly else ""),
                        unsafe_allow_html=True,
                    )
            except Exception as e:
                st.error(f"Spot-check failed: {e}")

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
