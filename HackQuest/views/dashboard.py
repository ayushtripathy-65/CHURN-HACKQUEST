"""
views/dashboard.py
Minimalistic Executive Overview & Key KPIs Dashboard.
Displays refined KPI cards from metrics.json, clean behavioral charts,
and recent saved predictions / campaign history from SQLite.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import get_data_summary
from src.auth import get_saved_predictions, get_campaign_history
from src.utils import (
    require_auth,
    render_page_header,
    render_metric_card,
    render_footer,
    load_metrics,
    style_plotly_fig,
)


def render(df_raw: pd.DataFrame, pipeline_bundle: dict) -> None:
    user = require_auth()
    metrics_data = load_metrics()
    summary = get_data_summary(df_raw)

    perf = metrics_data["performance"]
    ci = metrics_data["confidence_intervals_95"]
    gains = metrics_data["gains_and_lift"]
    fin_b = metrics_data["financial_impact"]["strategy_b_model_targeting"]
    comp = metrics_data["financial_impact"]["comparison"]

    render_page_header(
        "Executive Dashboard",
        f"Signed in as <strong>{user['name']}</strong> (<span class='badge-pill-info'>{user['role_label']}</span>) · "
        f"All metrics synchronized from <code>artifacts/metrics.json</code>.",
    )

    # Row 1: Core Business KPIs
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card(
            "Subscribers",
            f"{summary['total_customers']:,}",
            f"{summary['churn_count']:,} churned ({summary['churn_rate']:.1f}%)",
        )
    with c2:
        render_metric_card(
            "Annual Revenue at Risk",
            f"${summary['revenue_at_risk_annual']:,.0f}",
            f"Monthly Run-Rate: ${summary['monthly_revenue']:,.0f}",
            variant="danger",
        )
    with c3:
        render_metric_card(
            "Targeted Net Gain",
            f"+${fin_b['net_gain']:,.0f}",
            f"{fin_b['roi_pct']:.1f}% ROI ({comp['roi_multiplier']:.1f}x vs mass)",
            variant="success",
        )
    with c4:
        render_metric_card(
            "Top 20% Capture",
            f"{gains['top_20_capture_rate_pct']:.1f}%",
            f"Lift: {gains['top_20_lift']:.2f}x · 95% CI {ci['top_20_capture']['display']}",
            variant="teal",
        )

    # Row 2: Model Performance KPIs
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card("ROC-AUC", f"{perf['roc_auc']:.3f}", f"95% CI: {ci['roc_auc']['display']}", variant="purple")
    with m2:
        render_metric_card("PR-AUC", f"{perf['pr_auc']:.3f}", f"95% CI: {ci['pr_auc']['display']}", variant="purple")
    with m3:
        render_metric_card(
            "Recall @ 0.35 Cutoff",
            f"{perf['recall']*100:.1f}%",
            f"{perf['caught_churners_test']} of {perf['total_churners_test']} test churners",
            variant="warning",
        )
    with m4:
        render_metric_card(
            "Batch Throughput",
            f"{metrics_data['batch_scoring_benchmark']['rows_per_second']:,}/s",
            f"100K rows in {metrics_data['batch_scoring_benchmark']['duration_seconds']:.3f}s",
            variant="teal",
        )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    col_l, col_r = st.columns(2, gap="large")
    with col_l:
        contract_churn = (
            df_raw.groupby("Contract", observed=False)["Churn"]
            .apply(lambda s: (s == "Yes").mean() * 100)
            .reset_index()
        )
        contract_churn.columns = ["Contract", "Churn Rate (%)"]
        fig = px.bar(
            contract_churn,
            x="Contract",
            y="Churn Rate (%)",
            color="Contract",
            text="Churn Rate (%)",
            title="Churn Rate by Contract Commitment",
            color_discrete_map={"Month-to-month": "#EF4444", "One year": "#F59E0B", "Two year": "#10B981"},
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(yaxis_range=[0, 55], showlegend=False)
        style_plotly_fig(fig, height=320)
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        inet_churn = (
            df_raw.groupby("InternetService", observed=False)["Churn"]
            .apply(lambda s: (s == "Yes").mean() * 100)
            .reset_index()
        )
        inet_churn.columns = ["InternetService", "Churn Rate (%)"]
        fig2 = px.bar(
            inet_churn,
            x="InternetService",
            y="Churn Rate (%)",
            color="InternetService",
            text="Churn Rate (%)",
            title="Churn Rate by Internet Service",
            color_discrete_map={"Fiber optic": "#EF4444", "DSL": "#0284C7", "No": "#10B981"},
        )
        fig2.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig2.update_layout(yaxis_range=[0, 55], showlegend=False)
        style_plotly_fig(fig2, height=320)
        st.plotly_chart(fig2, use_container_width=True)

    # Recent SQLite Activity
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    tab_pred, tab_camp = st.tabs(["💾 Recent Saved Predictions", "📋 Campaign Export History"])

    with tab_pred:
        preds = get_saved_predictions(limit=15) if user["role"] == "admin" else get_saved_predictions(user_email=user["email"], limit=15)
        if preds:
            df_p = pd.DataFrame(preds)
            df_p["churn_prob"] = (df_p["churn_prob"] * 100).round(1).astype(str) + "%"
            df_p["prob_90d"] = (df_p["prob_90d"] * 100).round(1).astype(str) + "%"
            st.dataframe(df_p, use_container_width=True, hide_index=True)
        else:
            st.info("No saved predictions yet. Score a customer in **Real-Time Churn Predictor** to save results.")

    with tab_camp:
        camps = get_campaign_history(limit=15) if user["role"] == "admin" else get_campaign_history(user_email=user["email"], limit=15)
        if camps:
            st.dataframe(pd.DataFrame(camps), use_container_width=True, hide_index=True)
        else:
            st.info("No saved campaigns yet. Export a targeted list in **Retention Playbook & Campaign**.")

    render_footer()
