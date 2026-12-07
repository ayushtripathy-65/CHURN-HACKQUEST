"""
views/roi_simulator.py
Polished Business Impact & Campaign ROI Simulator with editable assumptions,
clear Mass Contact vs Model Targeting comparison cards + table + chart,
and 100K batch-scoring benchmark.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.retention_engine import calculate_campaign_roi
from src.utils import (
    require_auth,
    render_page_header,
    render_metric_card,
    render_footer,
    load_metrics,
)


def render(df_raw: pd.DataFrame, pipeline_bundle: dict) -> None:
    require_auth()
    metrics_data = load_metrics()

    fin_defaults = metrics_data["financial_impact"]["assumptions"]
    default_churn_pct = float(metrics_data["metadata"]["baseline_churn_rate_pct"])
    default_capture_pct = float(metrics_data["gains_and_lift"]["top_20_capture_rate_pct"])
    bench = metrics_data["batch_scoring_benchmark"]

    render_page_header(
        "💰 Business Impact & Campaign ROI Simulator",
        "Compare blind Mass Contact (100%) vs Precision Model Targeting (Top 20%) with editable financial assumptions.",
    )

    # Editable Assumptions Section
    with st.expander("📌 Editable Financial & Model Assumptions", expanded=True):
        a_top1, a_top2 = st.columns([4, 1])
        with a_top1:
            st.caption("Adjust any lever below to simulate campaign economics in real time. Defaults are loaded from `artifacts/metrics.json`.")
        with a_top2:
            if st.button("↺ Reset Defaults", use_container_width=True):
                for k in ["roi_cust", "roi_churn", "roi_capture", "roi_cost", "roi_clv", "roi_save"]:
                    if k in st.session_state:
                        del st.session_state[k]
                st.toast("Assumptions reset to metrics.json defaults", icon="↺")
                st.rerun()

        c1, c2, c3 = st.columns(3)
        with c1:
            total_cust = st.number_input("Total Subscriber Base:", min_value=1000, max_value=500000, value=int(metrics_data["metadata"]["dataset_rows"]), step=500, key="roi_cust")
            baseline_churn = st.slider("Baseline Churn Rate (%):", 5.0, 50.0, default_churn_pct, step=0.1, key="roi_churn") / 100.0
        with c2:
            top20_capture = st.slider("Top-20% Churn Capture Rate (%):", 20.0, 90.0, default_capture_pct, step=0.5, key="roi_capture") / 100.0
            contact_cost = st.number_input("Offer / Contact Cost ($ per user):", min_value=5.0, max_value=200.0, value=float(fin_defaults["contact_cost"]), step=5.0, key="roi_cost")
        with c3:
            annual_clv = st.number_input("Annual CLV ($ per saved user):", min_value=100.0, max_value=5000.0, value=float(fin_defaults["annual_clv"]), step=20.0, key="roi_clv")
            save_rate = st.slider("Offer Save Rate (%):", 5, 60, int(fin_defaults["save_rate"] * 100), step=5, key="roi_save") / 100.0

    roi = calculate_campaign_roi(
        total_customers=total_cust,
        baseline_churn_rate=baseline_churn,
        avg_annual_revenue=annual_clv,
        contact_cost=contact_cost,
        save_rate=save_rate,
        top_pct_targeted=0.20,
        top_pct_churn_capture_rate=top20_capture,
    )
    ev, md, cmp = roi["everyone"], roi["model"], roi["comparison"]

    # High-impact Financial Summary Cards
    k1, k2, k3 = st.columns(3)
    with k1:
        render_metric_card(
            "Strategy A: Mass Contact (100%)",
            f"{ev['roi_pct']:.1f}% ROI",
            f"Spend: ${ev['campaign_cost']:,.0f} · Net Gain: +${ev['net_gain']:,.0f}",
            variant="danger",
        )
    with k2:
        render_metric_card(
            "Strategy B: Model Top 20%",
            f"{md['roi_pct']:.1f}% ROI",
            f"Spend: ${md['campaign_cost']:,.0f} · Net Gain: +${md['net_gain']:,.0f}",
            variant="success",
        )
    with k3:
        render_metric_card(
            "Precision Targeting Advantage",
            f"{cmp['roi_multiplier']:.1f}x Higher ROI",
            f"Budget Saved: ${cmp['cost_savings']:,.0f} · Extra Profit: +${cmp['additional_profit']:,.0f}",
            variant="purple",
        )

    # Visual Chart + Side-by-Side Table
    col_chart, col_tbl = st.columns([3, 2], gap="large")
    with col_chart:
        fig = go.Figure(
            data=[
                go.Bar(name="Campaign Cost ($)", x=["Mass Contact (100%)", "Model Top 20%"], y=[ev["campaign_cost"], md["campaign_cost"]], marker_color="#EF4444"),
                go.Bar(name="Revenue Retained ($)", x=["Mass Contact (100%)", "Model Top 20%"], y=[ev["revenue_kept"], md["revenue_kept"]], marker_color="#0284C7"),
                go.Bar(name="Net Financial Gain ($)", x=["Mass Contact (100%)", "Model Top 20%"], y=[ev["net_gain"], md["net_gain"]], marker_color="#10B981"),
            ]
        )
        fig.update_layout(barmode="group", title="Mass Contact vs Model Targeting ($)", height=380, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    with col_tbl:
        st.markdown("### 📊 Side-by-Side Comparison")
        comp_df = pd.DataFrame([
            {
                "Metric": "Accounts Contacted",
                "Mass Contact (100%)": f"{ev['contacted']:,}",
                "Model Top 20%": f"{md['contacted']:,}",
            },
            {
                "Metric": "Campaign Cost",
                "Mass Contact (100%)": f"${ev['campaign_cost']:,.0f}",
                "Model Top 20%": f"${md['campaign_cost']:,.0f}",
            },
            {
                "Metric": "Churners Saved",
                "Mass Contact (100%)": f"{ev['churners_saved']:,}",
                "Model Top 20%": f"{md['churners_saved']:,}",
            },
            {
                "Metric": "Revenue Kept",
                "Mass Contact (100%)": f"${ev['revenue_kept']:,.0f}",
                "Model Top 20%": f"${md['revenue_kept']:,.0f}",
            },
            {
                "Metric": "Net Gain",
                "Mass Contact (100%)": f"+${ev['net_gain']:,.0f}",
                "Model Top 20%": f"+${md['net_gain']:,.0f}",
            },
            {
                "Metric": "Campaign ROI",
                "Mass Contact (100%)": f"{ev['roi_pct']:.1f}%",
                "Model Top 20%": f"{md['roi_pct']:.1f}%",
            },
        ])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown(
        f"""
        <div class="callout-box" style="border-left: 4px solid #0D9488;">
            <b>⚡ Audited Batch Scoring Throughput:</b>
            Model scored <strong>{bench['rows_scored']:,} synthetic subscriber rows</strong> in <strong>{bench['duration_seconds']:.3f} seconds</strong>
            (<strong>{bench['rows_per_second']:,} rows/sec</strong>).
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_footer()
