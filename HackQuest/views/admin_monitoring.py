"""
views/admin_monitoring.py
Admin / Data Scientist Model Monitoring, PSI Drift Analysis,
Quarterly Retraining Simulation, Enterprise Deployment Path, and SQLite Audit Logs.
Protected: requires role == 'admin'.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.retrain import run_retraining_simulation
from src.auth import get_activity_logs, get_saved_predictions, get_campaign_history, log_activity
from src.utils import require_auth, render_metric_card, render_footer


def render(df_raw: pd.DataFrame, pipeline_bundle: dict) -> None:
    user = require_auth(required_role="admin")

    st.markdown('<div class="main-header">🛡️ Admin: Model Monitoring, Drift & Retraining</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Restricted Data Science Console · Population Stability Index (PSI), quarterly retraining simulation, and audit logs.</div>',
        unsafe_allow_html=True,
    )

    tab_drift, tab_arch, tab_audit = st.tabs([
        "📉 PSI Drift & Retraining",
        "🏗️ Production Architecture",
        "📜 User Activity & Audit Logs",
    ])

    with tab_drift:
        st.markdown(
            """
            <div class="callout-box" style="border-left: 4px solid #0284C7;">
                <b>Population Stability Index (PSI) Concept:</b> Measures how much a feature's distribution has shifted between training (reference)
                and incoming production batches:<br>
                • <code>PSI &lt; 0.10</code>: <b>Stable</b> (No action)<br>
                • <code>0.10 ≤ PSI &lt; 0.25</code>: <b>Moderate Shift (Warning)</b><br>
                • <code>PSI ≥ 0.25</code>: <b>Significant Drift (Alert — Trigger Retrain)</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("🔄 Run Quarterly Drift & Retraining Simulation", type="primary"):
            log_activity(user["email"], user["role"], "RUN_RETRAIN_SIM", "Admin Monitoring", "Executed quarterly drift & retraining simulation")

        with st.spinner("Simulating next-quarter batch with macroeconomic drift..."):
            retrain_res = run_retraining_simulation()

        base_s = retrain_res["baseline_summary"]
        drift_s = retrain_res["drifted_batch_summary"]
        psi_df = retrain_res["feature_psi_df"]

        d1, d2, d3, d4 = st.columns(4)
        with d1:
            render_metric_card("Baseline Churn Rate", f"{base_s['churn_rate_pct']:.1f}%", "Reference training split")
        with d2:
            render_metric_card("Drifted Batch Churn", f"{drift_s['actual_churn_rate_pct']:.1f}%", f"+{drift_s['actual_churn_rate_pct'] - base_s['churn_rate_pct']:.1f}% surge", variant="danger")
        with d3:
            render_metric_card("Threshold Re-Optimized", f"{base_s['threshold']:.2f} → {drift_s['reoptimized_threshold']:.2f}", "Adapted to drifted batch", variant="warning")
        with d4:
            render_metric_card("Profit Lift from Re-Opt", f"+${drift_s['profit_lift_from_reopt']:,.0f}", "Protected retention margin", variant="success")

        fig_psi = px.bar(
            psi_df,
            x="Feature",
            y="PSI",
            color="Status",
            text="PSI",
            color_discrete_map={"Stable": "#10B981", "Moderate Shift": "#F59E0B", "Significant Drift": "#EF4444"},
            title="Feature-Level Population Stability Index (PSI)",
        )
        fig_psi.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_psi.add_hline(y=0.10, line_dash="dash", line_color="#F59E0B", annotation_text="Warning (0.10)")
        fig_psi.add_hline(y=0.25, line_dash="dash", line_color="#EF4444", annotation_text="Alert (0.25)")
        fig_psi.update_layout(height=420, template="plotly_white")
        st.plotly_chart(fig_psi, use_container_width=True)

        st.markdown("### 🔁 Retrained Model Performance on Drifted Cohort")
        st.json(retrain_res["retrained_model_eval"])

    with tab_arch:
        st.markdown("### 🏗️ Enterprise Production Migration Path")
        a1, a2, a3 = st.columns(3)
        with a1:
            st.markdown(
                """
                <div class="studio-card">
                    <h4 style="color:#0284C7; margin-top:0;">1. Data Layer</h4>
                    <b>Current:</b> SQLite (<code>retainpulse.db</code> + in-memory cohorts).<br><br>
                    <b>Production:</b> Managed PostgreSQL / Snowflake with CDC streaming billing and contract updates into a feature store.
                </div>
                """,
                unsafe_allow_html=True,
            )
        with a2:
            st.markdown(
                """
                <div class="studio-card">
                    <h4 style="color:#0D9488; margin-top:0;">2. Serving Layer</h4>
                    <b>Current:</b> Multi-page Streamlit app.<br><br>
                    <b>Production:</b> Containerized FastAPI microservice behind CRM / Contact Center desktop (sub-50ms inference).
                </div>
                """,
                unsafe_allow_html=True,
            )
        with a3:
            st.markdown(
                """
                <div class="studio-card">
                    <h4 style="color:#6366F1; margin-top:0;">3. MLOps &amp; Retraining</h4>
                    <b>Current:</b> On-demand simulation.<br><br>
                    <b>Production:</b> Weekly Airflow PSI drift checks + automated quarterly retraining with MLflow registry &amp; canary rollout.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_audit:
        st.markdown("### 📜 User Activity Logs (SQLite)")
        logs = get_activity_logs(limit=50)
        if logs:
            st.dataframe(pd.DataFrame(logs), use_container_width=True)
        else:
            st.info("No activity logs recorded yet.")

        st.markdown("### 💾 All Saved Predictions & Campaign Exports")
        c_p, c_c = st.columns(2)
        with c_p:
            st.markdown("**Saved Predictions**")
            preds = get_saved_predictions(limit=25)
            st.dataframe(pd.DataFrame(preds) if preds else pd.DataFrame(), use_container_width=True)
        with c_c:
            st.markdown("**Campaign Exports**")
            camps = get_campaign_history(limit=25)
            st.dataframe(pd.DataFrame(camps) if camps else pd.DataFrame(), use_container_width=True)

    render_footer()
