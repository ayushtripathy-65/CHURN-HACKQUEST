"""
views/survival_analysis.py
Time-to-Event Survival Analysis (Kaplan-Meier curves & Cox PH insights).
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.survival import fit_kaplan_meier_curves
from src.utils import require_auth, render_metric_card, render_footer, load_metrics


def render(df_raw: pd.DataFrame, pipeline_bundle: dict) -> None:
    require_auth()
    metrics_data = load_metrics()
    surv_summary = metrics_data["survival_analysis"]

    st.markdown('<div class="main-header">⏱️ Survival Analysis & Churn Timeline</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Answering not only <em>if</em> a subscriber will churn, but <em>when</em> using <code>lifelines</code> Kaplan-Meier &amp; Cox PH models.</div>',
        unsafe_allow_html=True,
    )

    s1, s2, s3 = st.columns(3)
    with s1:
        render_metric_card(
            "Month-to-Month Median Survival",
            surv_summary.get("Month-to-month", {}).get("median_survival_time", "35 months"),
            "50% churned by month 35",
            variant="danger",
        )
    with s2:
        render_metric_card(
            "One-Year Contract Survival",
            surv_summary.get("One year", {}).get("median_survival_time", "Not reached (>72m)"),
            "Survival horizon > 72 months",
            variant="success",
        )
    with s3:
        render_metric_card(
            "Two-Year Contract Survival",
            surv_summary.get("Two year", {}).get("median_survival_time", "Not reached (>72m)"),
            "Maximum retention lock-in",
            variant="teal",
        )

    c1, c2 = st.columns(2)
    with c1:
        km_contracts = fit_kaplan_meier_curves(df_raw, group_col="Contract")
        fig_km = go.Figure()
        colors = {"Month-to-month": "#EF4444", "One year": "#F59E0B", "Two year": "#10B981"}
        for grp, data in km_contracts.items():
            fig_km.add_trace(
                go.Scatter(
                    x=data["timeline"],
                    y=data["survival_prob"],
                    mode="lines",
                    name=f"{grp} (Median: {data['median_survival_time']})",
                    line=dict(color=colors.get(grp, "#0284C7"), width=3),
                )
            )
        fig_km.update_layout(
            title="Kaplan-Meier Survival Curves by Contract Type",
            xaxis_title="Tenure (Months)",
            yaxis_title="Retention Probability S(t)",
            height=400,
            template="plotly_white",
        )
        st.plotly_chart(fig_km, use_container_width=True)

    with c2:
        km_internet = fit_kaplan_meier_curves(df_raw, group_col="InternetService")
        fig_int = go.Figure()
        int_colors = {"Fiber optic": "#EF4444", "DSL": "#0284C7", "No": "#10B981"}
        for grp, data in km_internet.items():
            fig_int.add_trace(
                go.Scatter(
                    x=data["timeline"],
                    y=data["survival_prob"],
                    mode="lines",
                    name=f"{grp} (Median: {data['median_survival_time']})",
                    line=dict(color=int_colors.get(grp, "#64748B"), width=2.5),
                )
            )
        fig_int.update_layout(
            title="Kaplan-Meier Survival Curves by Internet Service",
            xaxis_title="Tenure (Months)",
            yaxis_title="Retention Probability S(t)",
            height=400,
            template="plotly_white",
        )
        st.plotly_chart(fig_int, use_container_width=True)

    st.markdown(
        """
        <div class="callout-box" style="border-left: 4px solid #0284C7;">
            <b>Key Survival Insight:</b> Month-to-month subscribers experience steep early-life hazard, reaching 50% churn at month 35.
            Upgrading at-risk subscribers to 1-year or 2-year commitments flattens the hazard curve so median survival is not reached within the 72-month observation window.
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_footer()
