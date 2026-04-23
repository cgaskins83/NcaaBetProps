"""
pages/7_PrizePicks.py — Live PrizePicks Edge Board (NBA / WNBA)
Fetches today's board, runs every prop through trained models, and surfaces edge.
Mirrors the ⚡ PrizePicks Live page in the MLB app.
"""
import streamlit as st
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fetch_prizepicks_lines import (
    fetch_projections, parse_lines,
    load_model_bundle, predict_stat,
    load_db_data, load_current_rosters,
    _build_name_index, _resolve_player_name, _normalize_name,
    LEAGUE_IDS, STAT_MAP, STAT_SUFFIX, SPORT_GENDER,
    COOKIE_FILE, save_cookie,
)
from features_core import get_live_features
from poisson_utils import load_poisson_bundle, predict_mu_sigma, pick_ev
from grade import save_prediction
from injury_feed import injury_badge, RISKY_STATUSES

st.set_page_config(
    page_title="FMR PLYR | PrizePicks Live",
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


def _tier(p_hit, edge):
    """Assign an ELITE/SOLID/MARGINAL/SKIP tier from P(hit) and edge."""
    if p_hit is None or edge is None:
        return "SKIP"
    ph = abs(p_hit - 0.5) + 0.5   # convert to one-sided win prob (0.5..1.0)
    ae = abs(edge)
    if ph >= 0.65 and ae >= 2.5:
        return "ELITE"
    if ph >= 0.58 and ae >= 1.5:
        return "SOLID"
    if ph >= 0.52 and ae >= 0.5:
        return "MARGINAL"
    return "SKIP"


def tier_badge(tier):
    return f'<span class="tier-{tier}">{TIER_EMOJI.get(tier, "")} {tier}</span>'


# ── Page header ────────────────────────────────────────────────────────────────
st.title("⚡ PrizePicks Live — NBA / WNBA Edge Finder")
st.caption(
    "Fetches today's board directly from PrizePicks (standard lines only) and runs "
    "every prop through your trained models to surface edge."
)

# ── Cookie management ──────────────────────────────────────────────────────────
_saved_cookie = COOKIE_FILE.read_text().strip() if COOKIE_FILE.exists() else ""

with st.expander(
    "🍪 PrizePicks Cookie" + (" ✅ saved" if _saved_cookie else " — not set"),
    expanded=not bool(_saved_cookie),
):
    if _saved_cookie:
        st.success("Cookie loaded from saved file. Paste a new one below to replace it (cookies expire ~24 hrs).")
    else:
        st.caption(
            "1. Open prizepicks.com in your browser and log in.\n"
            "2. Open DevTools → Network tab → reload the page.\n"
            "3. Click any request to **api.prizepicks.com**, find the **Cookie** request header.\n"
            "4. Copy the full value and paste it below, then click **Save Cookie**."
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

# ── Controls ───────────────────────────────────────────────────────────────────
cc1, cc2, cc3, cc4 = st.columns(4)
sport       = cc1.selectbox("Sport", ["NBA", "WNBA"], key="pp_sport")
f_stats     = cc2.multiselect(
    "Stat Filter",
    list(STAT_LABELS.values()),
    default=list(STAT_LABELS.values()),
    key="pp_stats",
)
f_tiers     = cc3.multiselect(
    "Tier Filter",
    ["ELITE", "SOLID", "MARGINAL", "SKIP"],
    default=["ELITE", "SOLID", "MARGINAL"],
    key="pp_tiers",
)
f_model_only = cc4.checkbox("Only props with model data", value=True, key="pp_model_only")
track_preds  = cc4.checkbox("Track predictions (auto-grade)", value=True, key="pp_track")

if st.button("🔄 Fetch Live Board", type="primary", use_container_width=True):
    with st.spinner(f"Fetching {sport} lines from PrizePicks (standard only)..."):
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
    st.info(f"Found {len(lines_df)} standard single-stat lines. Running models...")

    # Load DB + models
    try:
        df_full = load_db_data(sport)
    except Exception as e:
        st.warning(f"Could not load DB: {e}")
        df_full = pd.DataFrame()

    bundles = {}
    poisson_bundles = {}
    gender_code = SPORT_GENDER.get(sport, "n")
    for stat in set(STAT_MAP.values()) - {None}:
        bfl, bmd, bce = load_model_bundle(sport, stat)
        bundles[stat] = (bfl, bmd, bce)
        poisson_bundles[stat] = load_poisson_bundle(gender_code, stat)

    name_index  = _build_name_index(df_full) if not df_full.empty else {}
    roster_map  = load_current_rosters(sport)
    feat_cache  = {}
    results     = []

    progress = st.progress(0)
    total    = len(lines_df)

    for i, (_, row) in enumerate(lines_df.iterrows()):
        progress.progress((i + 1) / total)
        player  = row["player"]
        stat    = row["stat"]
        line    = row["line"]
        is_home = int(row.get("is_home", 1))
        pp_team = row.get("team", "")
        inj     = injury_badge(player, sport)

        floor = median = ceiling = edge = p_hit = ev_val = None
        model_found = False
        new_team    = False

        if not df_full.empty and stat in bundles:
            db_name = _resolve_player_name(player, name_index)
            p_data  = df_full[df_full["player_name"] == db_name]

            if len(p_data) >= 5:
                model_found = True

                # New-team check
                roster_team = roster_map.get(_normalize_name(player), "")
                if roster_team and pp_team and _normalize_name(roster_team) != _normalize_name(pp_team):
                    new_team = True

                pp_opp  = row.get("opponent", "")
                db_opp  = _resolve_player_name(pp_opp, name_index) if pp_opp else pp_opp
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
                if p_bun is not None:
                    mu, sigma = predict_mu_sigma(p_bun, feats)
                    if mu is not None:
                        po, pu, ev = pick_ev(mu, line, sigma)
                        ev_val = ev
                        p_hit  = po if (edge is None or edge >= 0) else pu

        tier   = _tier(p_hit, edge)
        side   = "OVER" if (edge is not None and edge >= 1.5) else \
                 "UNDER" if (edge is not None and edge <= -1.5) else "—"

        results.append({
            "player":      player,
            "injury":      inj,
            "team":        pp_team,
            "opponent":    row.get("opponent", ""),
            "is_home":     is_home,
            "stat_label":  STAT_LABELS.get(stat, stat or ""),
            "_stat":       stat,
            "line":        line,
            "floor":       floor,
            "median":      median,
            "ceiling":     ceiling,
            "edge":        edge,
            "p_hit":       round(p_hit, 3) if p_hit is not None else None,
            "ev":          round(ev_val, 3) if ev_val is not None else None,
            "side":        side,
            "tier":        tier,
            "model_found": model_found,
            "new_team":    new_team,
            "game_date":   row.get("game_date_et", ""),
            "game_time":   row.get("game_time", ""),
        })

    progress.empty()
    board_df = pd.DataFrame(results)

    # Sort by absolute edge
    if not board_df.empty and board_df["edge"].notna().any():
        board_df = (board_df
                    .assign(_ae=board_df["edge"].abs())
                    .sort_values("_ae", ascending=False)
                    .drop(columns="_ae"))

    # Track predictions
    if track_preds and not board_df.empty:
        trackable = board_df[
            board_df["side"].isin(["OVER", "UNDER"]) &
            board_df["median"].notna() &
            board_df["opponent"].str.strip().ne("") &
            ~board_df["injury"].str.startswith("🏥")
        ]
        saved = 0
        for _, r in trackable.iterrows():
            pid = save_prediction(
                sport=sport, player=r["player"],
                team=r["team"], opponent=r["opponent"],
                stat=r["_stat"], line=r["line"],
                pred_floor=r["floor"], pred_median=r["median"], pred_ceiling=r["ceiling"],
                game_date=r["game_date"].replace("-", "/") if r["game_date"] else None,
                p_hit=r["p_hit"] if pd.notna(r["p_hit"]) else None,
            )
            if pid:
                saved += 1
        st.caption(f"📌 {saved} prediction(s) tracked for auto-grading.")

    st.session_state["pp_board"]      = board_df
    st.session_state["pp_board_sport"] = sport

# ── Display board ──────────────────────────────────────────────────────────────
board_df = st.session_state.get("pp_board")

if board_df is not None and not board_df.empty:

    # Apply filters
    display = board_df.copy()
    if f_stats:
        display = display[display["stat_label"].isin(f_stats)]
    if f_tiers:
        display = display[display["tier"].isin(f_tiers)]
    if f_model_only:
        display = display[display["model_found"]]

    if display.empty:
        st.info("No props match current filters.")
    else:
        # Summary metrics
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Total Props",   len(display))
        m2.metric("🔥 Elite",      len(display[display["tier"] == "ELITE"]))
        m3.metric("✅ Solid",      len(display[display["tier"] == "SOLID"]))
        m4.metric("⚠️ Marginal",   len(display[display["tier"] == "MARGINAL"]))
        m5.metric("No Model",      len(board_df[~board_df["model_found"]]))
        overs  = (display["side"] == "OVER").sum()
        unders = (display["side"] == "UNDER").sum()
        m6.metric("OVER / UNDER",  f"{overs} / {unders}")

        st.divider()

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

            c1, c2, c3, c4, c5, c6, c7, c8 = st.columns([2.5, 0.7, 0.7, 0.8, 0.8, 0.8, 1.2, 0.9])

            home_away = "🏠" if row.get("is_home") else "✈️"
            inj_str   = f" {row['injury']}" if row.get("injury") else ""
            team_str  = f" · *{row['team']}* {home_away}"
            new_team_str = " ⚠️ New team" if row.get("new_team") else ""
            opp_str   = f" vs {row['opponent']}" if row.get("opponent") else ""

            c1.markdown(f"**{row['player']}**{inj_str}{team_str}{new_team_str}{opp_str}")
            c2.markdown(f"`{row['stat_label']}`")

            line_str = f"**{row['line']}**"
            if pd.notna(row.get("median")):
                line_str += f'<br><span style="color:#9ca3af;font-size:11px;">proj: {row["median"]:.1f}</span>'
            c3.markdown(line_str, unsafe_allow_html=True)

            if pd.notna(row.get("floor")) and pd.notna(row.get("ceiling")):
                c4.markdown(
                    f'<span style="color:#9ca3af;font-size:11px;">'
                    f'🧊{row["floor"]:.1f} – 🔥{row["ceiling"]:.1f}</span>',
                    unsafe_allow_html=True,
                )

            arrow = "⬆️" if side == "OVER" else ("⬇️" if side == "UNDER" else "—")
            edge_color = "#4ade80" if (row.get("edge") or 0) > 0 else "#f87171"
            c5.markdown(
                f'{arrow} **{side}**'
                + (f'<br><span style="color:{edge_color};font-size:11px;">'
                   f'Edge {row["edge"]:+.1f}</span>' if pd.notna(row.get("edge")) else ""),
                unsafe_allow_html=True,
            )

            if pd.notna(row.get("p_hit")):
                c6.markdown(f"P(hit): **{row['p_hit']:.1%}**")

            if pd.notna(row.get("ev")):
                ev_color = "#4ade80" if row["ev"] > 0 else "#f87171"
                c7.markdown(
                    f'<span style="color:{ev_color};font-weight:700;font-family:monospace">'
                    f'EV {row["ev"]:+.3f}</span>',
                    unsafe_allow_html=True,
                )

            c8.markdown(
                tier_badge(tier) if row["model_found"] else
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

        # Export CSV
        export_cols = [
            "player", "team", "opponent", "stat_label", "line",
            "floor", "median", "ceiling", "edge", "p_hit", "ev",
            "side", "tier", "game_time",
        ]
        st.download_button(
            "📥 Export CSV",
            display[export_cols].to_csv(index=False),
            file_name=f"pp_live_{sport}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            use_container_width=True,
        )

elif board_df is not None and board_df.empty:
    st.info("Board is empty after filtering.")
