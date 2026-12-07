"""
views/dashboard.py
Executive Overview & Key KPIs Dashboard.
Displays single-source-of-truth metrics from metrics.json, dataset KPIs,
and recent saved predictions / campaign history from SQLite.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import get_data_summary
from src.auth import get_saved_predictions, get_campaign_history
from src.utils import require_auth, render_metric_card, render_footer, load_metrics


def render(df_raw: pd.DataFrame, pipeline_bundle: dict) -> None:
    user = require_auth()
    metrics_data = load_metrics()
    summary = get_data_summary(df_raw)

    perf = metrics_data["performance"]
    ci = metrics_data["confidence_intervals_95"]
    gains = metrics_data["gains_and_lift"]
    fin_b = metrics_data["financial_impact"]["strategy_b_model_targeting"]
    comp = metrics_data["financial_impact"]["comparison"]

    st.markdown('<div class="main-header">📊 Executive Overview & Key KPIs</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="sub-header">Signed in as <strong>{user["name"]}</strong> '
        f'(<span class="badge-pill-info">{user["role_label"]}</span>) · '
        f'Unified metrics powered by <code>artifacts/metrics.json</code>.</div>',
        unsafe_allow_html=True,
    )

    # Row 1: Business & Dataset KPIs
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card(
            "Total Subscribers",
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
            "Targeted Net Profit",
            f"+${fin_b['net_gain']:,.0f}",
            f"{fin_b['roi_pct']:.1f}% ROI ({comp['roi_multiplier']:.1f}x vs mass blast)",
            variant="success",
        )
    with c4:
        render_metric_card(
            "Top 20% Churn Capture",
            f"{gains['top_20_capture_rate_pct']:.1f}%",
            f"Lift: {gains['top_20_lift']:.2f}x | CI: {ci['top_20_capture']['display']}",
            variant="teal",
        )

    # Row 2: Model Health KPIs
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
            "Batch Scoring Speed",
            f"{metrics_data['batch_scoring_benchmark']['rows_per_second']:,}/s",
            f"100K rows in {metrics_data['batch_scoring_benchmark']['duration_seconds']:.3f}s",
            variant="teal",
        )

    st.markdown("---")
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("### 📜 Churn Rate by Contract Type")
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
            color_discrete_map={"Month-to-month": "#EF4444", "One year": "#F59E0B", "Two year": "#10B981"},
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(height=330, yaxis_range=[0, 55], template="plotly_white", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.markdown("### 🌐 Churn Rate by Internet Service")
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
            color_discrete_map={"Fiber optic": "#EF4444", "DSL": "#0284C7", "No": "#10B981"},
        )
        fig2.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig2.update_layout(height=330, yaxis_range=[0, 55], template="plotly_white", showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    # Recent SQLite Activity: Saved Predictions & Campaign History
    st.markdown("---")
    tab_pred, tab_camp = st.tabs(["💾 Recent Saved Predictions", "📋 Campaign Export History"])

    with tab_pred:
        preds = get_saved_predictions(limit=15) if user["role"] == "admin" else get_saved_predictions(user_email=user["email"], limit=15)
        if preds:
            df_p = pd.DataFrame(preds)
            df_p["churn_prob"] = (df_p["churn_prob"] * 100).round(1).astype(str) + "%"
            df_p["prob_90d"] = (df_p["prob_90d"] * 100).round(1).astype(str) + "%"
            st.dataframe(df_p, use_container_width=True)
        else:
            st.info("No saved predictions yet. Visit **Real-Time Churn Predictor** to score and save customer predictions.")

    with tab_camp:
        camps = get_campaign_history(limit=15) if user["role"] == "admin" else get_campaign_history(user_email=user["email"], limit=15)
        if camps:
            st.dataframe(pd.DataFrame(camps), use_container_width=True)
        else:
            st.info("No saved campaigns yet. Visit **Retention Playbook & Campaign Generator** to export and log a campaign.")

    render_footer()
