"""Streamlit + Plotly dashboard over pipeline artifacts.

Run with ``make dashboard`` (requires the ``dashboard`` extra) after ``make pipeline``.
Tabs: forecast explorer (actuals vs P10/P50/P90 per series and cutoff), backtest leaderboard,
and reorder recommendations (order-up-to levels and the inventory/stockout trade-off curve).
"""

from __future__ import annotations

from statistics import NormalDist

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pharmacy_demand_forecasting.config import get_settings

settings = get_settings()
ART = settings.artifacts_dir

st.set_page_config(page_title="Pharmacy demand forecasting", layout="wide")
st.title("Pharmacy demand forecasting → reorder points")
st.caption("Rolling-origin backtest on seeded synthetic data. Run `make pipeline` to refresh.")


@st.cache_data
def load_forecasts(name: str) -> pd.DataFrame:
    return pd.read_parquet(ART / "backtest" / f"{name}_forecasts.parquet")


@st.cache_data
def load_csv(rel: str) -> pd.DataFrame:
    return pd.read_csv(ART / rel)


tab_fc, tab_lb, tab_inv = st.tabs(["Forecasts", "Backtest leaderboard", "Reorder points"])

with tab_fc:
    dataset = st.radio("Dataset", ["atc", "stores"], horizontal=True)
    fc = load_forecasts(dataset)
    c1, c2, c3 = st.columns(3)
    series = c1.selectbox("Series", sorted(fc["series_id"].astype(str).unique()))
    cutoff = c2.selectbox("Cutoff", sorted(fc["cutoff"].astype(str).unique()))
    model = c3.selectbox(
        "Model",
        sorted(fc["model"].unique()),
        index=sorted(fc["model"].unique()).index("lgbm_quantile"),
    )
    sel = fc[
        (fc["series_id"].astype(str) == series)
        & (fc["cutoff"].astype(str) == cutoff)
        & (fc["model"] == model)
    ].sort_values("date")
    fig = go.Figure()
    if "q90" in sel and sel["q90"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=sel["date"], y=sel["q90"], line={"width": 0}, showlegend=False, hoverinfo="skip"
            )
        )
        fig.add_trace(
            go.Scatter(
                x=sel["date"],
                y=sel["q10"],
                fill="tonexty",
                line={"width": 0},
                name="P10–P90",
                fillcolor="rgba(37,99,235,0.18)",
            )
        )
    fig.add_trace(
        go.Scatter(x=sel["date"], y=sel["yhat"], name="forecast", line={"color": "#2563eb"})
    )
    fig.add_trace(
        go.Scatter(
            x=sel["date"],
            y=sel["y"],
            name="actual",
            mode="markers",
            marker={"color": "#111827", "size": 5},
        )
    )
    fig.update_layout(height=420, margin={"t": 20}, yaxis_title="units / sales")
    st.plotly_chart(fig, use_container_width=True)

with tab_lb:
    for name in ("stores", "atc"):
        st.subheader(name)
        st.dataframe(load_csv(f"backtest/{name}_metrics.csv").round(4), hide_index=True)
        st.caption("Hierarchical reconciliation (WAPE by level)")
        st.dataframe(load_csv(f"backtest/{name}_hierarchy.csv").round(4), hide_index=True)

with tab_inv:
    inv_path = ART / "inventory" / "curves.csv"
    if not inv_path.exists():
        st.info("Run the inventory stage first (`make pipeline`).")
    else:
        curves = load_csv("inventory/curves.csv")
        c1, c2 = st.columns(2)
        lead = c1.selectbox("Supplier lead time (days)", sorted(curves["lead_time"].unique()))
        alpha = c2.selectbox("Target service level", sorted(curves["service_level"].unique()))
        g = curves[(curves["lead_time"] == lead) & (curves["service_level"] == alpha)]
        fig = go.Figure()
        for policy, label in (("A", "A: MA + z·σ"), ("B", "B: forecast quantile")):
            p = g[g["policy"] == policy].sort_values("avg_inventory")
            fig.add_trace(
                go.Scatter(
                    x=p["avg_inventory"], y=p["stockout_days"], mode="lines+markers", name=label
                )
            )
        fig.update_layout(
            xaxis_title="average on-hand inventory (units, all classes)",
            yaxis_title="stockout days (52 weeks × 8 classes)",
            height=420,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(load_csv("inventory/matched_inventory.csv").round(3), hide_index=True)
        recs = ART / "inventory" / "reorder_recommendations.csv"
        if recs.exists():
            st.subheader("Current order-up-to levels (Policy B, nominal)")
            st.caption(f"z for {alpha:.0%} service: {NormalDist().inv_cdf(alpha):.2f}")
            st.dataframe(pd.read_csv(recs).round(1), hide_index=True)
