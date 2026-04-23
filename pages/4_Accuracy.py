import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grade import load_predictions as _load_predictions, grade_pending_predictions, is_playoff_game, get_coverage_stats, get_probability_calibration

@st.cache_data(ttl=300)   # re-reads DB at most every 5 minutes
def load_predictions():
    return _load_predictions()

st.set_page_config(page_title="FMR PLYR | Model Accuracy", page_icon="📊", layout="wide")

st.title("📊 Model Accuracy & Calibration")
st.caption("Tracks every saved prediction against actual results. The only honest measure of whether the model is working.")

# ── Manual grade trigger ───────────────────────────────────────────────────
if st.button("🔄 Grade Pending Predictions Now", type="secondary"):
    n = grade_pending_predictions()
    if n:
        st.success(f"Graded {n} prediction(s).")
        load_predictions.clear()  # invalidate cache so table updates immediately
    else:
        st.info("No new results to grade yet — check back after tonight's games.")

st.divider()

# ── Coverage health check ──────────────────────────────────────────────────
cov7  = get_coverage_stats(days=7)
cov30 = get_coverage_stats(days=30)

if cov7["total"] > 0 or cov30["total"] > 0:
    st.subheader("🔍 Grading Coverage")
    st.caption(
        "Coverage = % of saved predictions that successfully graded. "
        "Below 80% means name or date matching is failing silently."
    )
    cv1, cv2, cv3, cv4 = st.columns(4)
    cv1.metric("Last 7 days — Saved",  cov7["total"])
    cv2.metric("Last 7 days — Graded", cov7["graded"],
               delta=f"{cov7['coverage_pct']}% coverage" if cov7["coverage_pct"] is not None else None)
    cv3.metric("Last 30 days — Saved",  cov30["total"])
    cv4.metric("Last 30 days — Graded", cov30["graded"],
               delta=f"{cov30['coverage_pct']}% coverage" if cov30["coverage_pct"] is not None else None)

    if cov7["coverage_pct"] is not None:
        if cov7["coverage_pct"] < 80:
            st.warning(
                f"⚠️ Coverage is **{cov7['coverage_pct']}%** over the last 7 days "
                f"({cov7['pending']} predictions still pending). "
                "Check that player names in saved predictions match the database exactly, "
                "and that games have been scraped after they ended."
            )
        else:
            st.success(f"✅ Coverage is **{cov7['coverage_pct']}%** — grading pipeline is healthy.")
    st.divider()

# ── Load data ──────────────────────────────────────────────────────────────
df = load_predictions()

# Exclude Demon / Goblin picks — OVER-only bets with non-standard multipliers.
# They inflate hit rates because the model trivially predicts UNDER on them.
if 'odds_type' in df.columns:
    before = len(df)
    df = df[df['odds_type'].isin(['standard', None]) | df['odds_type'].isna()].copy()
    excluded = before - len(df)
    if excluded > 0:
        st.caption(f"ℹ️ Excluded {excluded} Demon/Goblin prediction(s) from accuracy stats.")

if df.empty:
    st.info(
        "No predictions tracked yet.\n\n"
        "Go to any player card on the NBA, NCAA, or WNBA pages and click "
        "**📌 Track This Prediction** before the game tips off."
    )
    st.stop()

# ── Playoff context guard ──────────────────────────────────────────────────
# Regular-season and playoff predictions use different opponent profiles,
# team rotations, and pace. Mixing them in a single accuracy metric produces
# meaningless calibration numbers. Force the user to view one context at a time.
if 'is_playoff' not in df.columns:
    df['is_playoff'] = 0   # backfill for rows written before this column existed

today_is_playoff = bool(is_playoff_game())
default_ctx = "Playoffs" if today_is_playoff else "Regular Season"

ctx_label = st.radio(
    "Game context  *(never mix — accuracy means different things in each)*",
    ["Regular Season", "Playoffs"],
    index=["Regular Season", "Playoffs"].index(default_ctx),
    horizontal=True,
    key="acc_ctx",
)
ctx_flag = 1 if ctx_label == "Playoffs" else 0
df = df[df['is_playoff'] == ctx_flag].copy()

if df.empty:
    ctx_name = ctx_label.lower()
    st.info(
        f"No {ctx_name} predictions tracked yet.\n\n"
        "Track a prediction from any player card before tip-off and it will "
        "appear here after the game is graded."
    )
    st.stop()

# ── Filters ────────────────────────────────────────────────────────────────
f1, f2, f3 = st.columns(3)
sport_opts = ["All"] + sorted(df['sport'].dropna().unique().tolist())
stat_opts  = ["All"] + sorted(df['stat'].dropna().unique().tolist())
sport_sel  = f1.selectbox("Sport",  sport_opts,  key="acc_sport")
stat_sel   = f2.selectbox("Stat",   stat_opts,   key="acc_stat")
show_only  = f3.selectbox("Show",   ["All", "Graded only", "Pending only"], key="acc_show")

view = df.copy()
if sport_sel != "All": view = view[view['sport'] == sport_sel]
if stat_sel  != "All": view = view[view['stat']  == stat_sel]
if show_only == "Graded only":  view = view[~view['result'].isin(['Pending'])]
if show_only == "Pending only": view = view[view['result'] == 'Pending']

# ── Classify hit/miss ──────────────────────────────────────────────────────
graded = view[view['result'].isin(['Over Hit','Under Hit','Over Miss','Under Miss','Push'])]
hit    = graded[graded['result'].isin(['Over Hit','Under Hit'])]
miss   = graded[graded['result'].isin(['Over Miss','Under Miss'])]
push   = graded[graded['result'] == 'Push']

total_graded = len(graded)
hit_rate     = len(hit) / total_graded * 100 if total_graded > 0 else None
avg_edge     = float(view['edge'].dropna().mean()) if not view['edge'].dropna().empty else None

# ── Top-line metrics ───────────────────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Tracked",   len(view))
m2.metric("Graded",          total_graded,
          delta=f"{len(view) - total_graded} pending")
m3.metric("Hit Rate",
          f"{hit_rate:.1f}%" if hit_rate is not None else "—",
          delta=f"{len(hit)}W – {len(miss)}L – {len(push)}P" if total_graded > 0 else None)
m4.metric("Avg Edge",
          f"{avg_edge:+.2f}" if avg_edge is not None else "—",
          help="Avg model median minus prop line — positive = model projects over the line")

st.divider()

# ── Calibration table — hit rate by edge bucket ────────────────────────────
if total_graded >= 5:
    st.subheader("📐 Calibration — Hit Rate by Edge Size")
    st.caption("Does a bigger edge actually mean a higher hit rate? This tells you whether to trust the model's conviction.")

    def edge_bucket(e):
        if e is None or pd.isna(e): return "Unknown"
        ae = abs(e)
        if ae < 1.0:   return "0–1 (Marginal)"
        if ae < 2.0:   return "1–2 (Lean)"
        if ae < 3.5:   return "2–3.5 (Edge)"
        if ae < 6.0:   return "3.5–6 (Strong)"
        return "6+ (Elite)"

    bucket_order = ["0–1 (Marginal)","1–2 (Lean)","2–3.5 (Edge)","3.5–6 (Strong)","6+ (Elite)"]

    graded['bucket'] = graded['edge'].apply(edge_bucket)
    cal = (graded.groupby('bucket')
           .apply(lambda g: pd.Series({
               'Predictions': len(g),
               'Hits': g['result'].isin(['Over Hit','Under Hit']).sum(),
               'Hit Rate': f"{g['result'].isin(['Over Hit','Under Hit']).mean()*100:.1f}%",
               'Avg Edge': f"{g['edge'].abs().mean():+.2f}",
           }))
           .reset_index())
    # Sort by bucket order
    cal['_ord'] = cal['bucket'].apply(lambda b: bucket_order.index(b) if b in bucket_order else 99)
    cal = cal.sort_values('_ord').drop(columns='_ord').rename(columns={'bucket':'Edge Bucket'})

    def _color_hitrate(val):
        try:
            v = float(str(val).replace('%',''))
            if v >= 65:  return 'color: #4ade80; font-weight: bold'
            if v >= 55:  return 'color: #fbbf24'
            return 'color: #f87171'
        except Exception:
            return ''

    st.dataframe(
        cal.style.map(_color_hitrate, subset=['Hit Rate']),
        use_container_width=True, hide_index=True
    )
    st.divider()

# ── Probability calibration — predicted P(hit) vs actual hit rate ──────────
if total_graded >= 10 and 'p_hit' in df.columns and df['p_hit'].notna().sum() >= 10:
    st.subheader("🎯 Probability Calibration — Predicted vs Actual")
    st.caption(
        "Does P(hit)=60% actually hit 60% of the time? "
        "A well-calibrated model tracks the diagonal. "
        "Bars above the line = model underconfident; below = overconfident."
    )

    _sport_for_cal = sport_sel if sport_sel != "All" else None
    cal_df = get_probability_calibration(sport=_sport_for_cal)

    if not cal_df.empty and len(cal_df) >= 2:
        import altair as alt

        # Diagonal reference line
        _diag = pd.DataFrame({"x": [0.50, 1.00], "y": [0.50, 1.00]})

        line_chart = (
            alt.Chart(_diag)
            .mark_line(strokeDash=[4, 4], color="#6b7280", strokeWidth=1)
            .encode(x=alt.X("x:Q"), y=alt.Y("y:Q"))
        )

        bar_chart = (
            alt.Chart(cal_df)
            .mark_bar(opacity=0.7)
            .encode(
                x=alt.X("bucket_label:N", sort=None,
                         axis=alt.Axis(title="Predicted P(hit) bucket", labelAngle=-30)),
                y=alt.Y("actual_rate:Q",
                         scale=alt.Scale(domain=[0, 1]),
                         axis=alt.Axis(title="Actual hit rate", format=".0%")),
                color=alt.condition(
                    alt.datum.actual_rate >= alt.datum.predicted_prob,
                    alt.value("#4ade80"), alt.value("#f87171")
                ),
                tooltip=[
                    alt.Tooltip("bucket_label:N",  title="Bucket"),
                    alt.Tooltip("predicted_prob:Q", title="Predicted P(hit)", format=".1%"),
                    alt.Tooltip("actual_rate:Q",    title="Actual hit rate",  format=".1%"),
                    alt.Tooltip("n:Q",              title="Samples"),
                ],
            )
        )

        predicted_line = (
            alt.Chart(cal_df)
            .mark_rule(color="#60a5fa", strokeWidth=1.5, strokeDash=[2, 2])
            .encode(
                x=alt.X("bucket_label:N", sort=None),
                y=alt.Y("predicted_prob:Q"),
                tooltip=[alt.Tooltip("predicted_prob:Q", title="Predicted", format=".1%")],
            )
        )

        st.altair_chart(
            (bar_chart + predicted_line).properties(height=300),
            use_container_width=True,
        )

        # Summary table
        cal_display = cal_df[["bucket_label", "predicted_prob", "actual_rate", "n"]].copy()
        cal_display["predicted_prob"] = cal_display["predicted_prob"].apply(lambda x: f"{x:.1%}")
        cal_display["actual_rate"]    = cal_display["actual_rate"].apply(lambda x: f"{x:.1%}")
        cal_display = cal_display.rename(columns={
            "bucket_label":   "P(hit) Bucket",
            "predicted_prob": "Predicted",
            "actual_rate":    "Actual",
            "n":              "Samples",
        })
        st.dataframe(cal_display, use_container_width=True, hide_index=True)
    else:
        st.info(
            "Not enough data for probability calibration yet — need graded predictions "
            "with P(hit) values. These populate automatically when using `--track` after "
            "retraining with Tweedie models."
        )

    st.divider()

# ── Hit rate by sport ──────────────────────────────────────────────────────
if total_graded >= 5:
    sp1, sp2 = st.columns(2)

    with sp1:
        st.subheader("By Sport")
        by_sport = (graded.groupby('sport')
                    .apply(lambda g: pd.Series({
                        'Predictions': len(g),
                        'Hit Rate': f"{g['result'].isin(['Over Hit','Under Hit']).mean()*100:.1f}%",
                    }))
                    .reset_index().rename(columns={'sport':'Sport'}))
        st.dataframe(by_sport, use_container_width=True, hide_index=True)

    with sp2:
        st.subheader("By Stat")
        by_stat = (graded.groupby('stat')
                   .apply(lambda g: pd.Series({
                       'Predictions': len(g),
                       'Hit Rate': f"{g['result'].isin(['Over Hit','Under Hit']).mean()*100:.1f}%",
                   }))
                   .reset_index().rename(columns={'stat':'Stat'}))
        st.dataframe(by_stat, use_container_width=True, hide_index=True)

    st.divider()

# ── Full prediction log ────────────────────────────────────────────────────
st.subheader("Full Prediction Log")

display = view[[
    'saved_at','sport','player','opponent','stat',
    'line','pred_floor','pred_median','pred_ceiling',
    'edge','signal','actual_val','result'
]].rename(columns={
    'saved_at':'Date','sport':'Sport','player':'Player',
    'opponent':'Opp','stat':'Stat','line':'Line',
    'pred_floor':'Floor','pred_median':'Median','pred_ceiling':'Ceiling',
    'edge':'Edge','signal':'Signal','actual_val':'Actual','result':'Result',
})

def _color_result(val):
    if val in ('Over Hit','Under Hit'):  return 'color: #4ade80; font-weight: bold'
    if val in ('Over Miss','Under Miss'): return 'color: #f87171'
    if val == 'Push':                     return 'color: #fbbf24'
    return 'color: #9ca3af'

st.dataframe(
    display.style.map(_color_result, subset=['Result']),
    use_container_width=True, hide_index=True
)

# ── Export ─────────────────────────────────────────────────────────────────
csv = display.to_csv(index=False).encode()
st.download_button(
    "Export to CSV", data=csv,
    file_name=f"model_predictions_{pd.Timestamp.now().strftime('%Y%m%d')}.csv",
    mime="text/csv"
)
