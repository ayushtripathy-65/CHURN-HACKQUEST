"""
views/roi_simulator.py
Business Impact & Campaign ROI Simulator with explicit Assumptions section,
interactive financial levers, and 100K batch-scoring benchmark.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.retention_engine import calculate_campaign_roi
from src.utils import require_auth, render_metric_card, render_footer, load_metrics


def render(df_raw: pd.DataFrame, pipeline_bundle: dict) -> None:
    require_auth()
    metrics_data = load_metrics()

    fin_defaults = metrics_data["financial_impact"]["assumptions"]
    top20_capture = metrics_data["gains_and_lift"]["top_20_capture_rate_pct"] / 100.0
    bench = metrics_data["batch_scoring_benchmark"]

    st.markdown('<div class="main-header">💰 Business Impact & Campaign ROI Simulator</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Compare mass outreach vs model-driven targeting with transparent financial assumptions.</div>',
        unsafe_allow_html=True,
    )

    # Clear Assumptions Section (Explicitly requested)
    with st.expander("📌 Financial Model Assumptions (Click to Inspect / Adjust)", expanded=True):
        st.markdown(
            f"""
            - **Baseline Churn Rate:** `{metrics_data['metadata']['baseline_churn_rate_pct']}%` (derived from dataset)
            - **Top-20% Churn Capture Rate:** `{top20_capture*100:.2f}%` (computed from held-out test set cumulative gains in `metrics.json`)
            - **Contact / Offer Cost:** `${fin_defaults['contact_cost']:.0f}` per contacted subscriber (retainer + outreach cost)
            - **Annual Customer Lifetime Value (CLV):** `${fin_defaults['annual_clv']:.0f}` (12 months × $65/mo average)
            - **Offer Save Rate:** `{fin_defaults['save_rate']*100:.0f}%` of targeted true churners accept and stay
            """
        )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        total_cust = st.number_input("Total Subscriber Base:", min_value=1000, max_value=500000, value=int(metrics_data["metadata"]["dataset_rows"]), step=500)
    with c2:
        contact_cost = st.number_input("Cost per Contact ($):", min_value=5.0, max_value=200.0, value=float(fin_defaults["contact_cost"]), step=5.0)
    with c3:
        annual_clv = st.number_input("Annual CLV ($):", min_value=100.0, max_value=5000.0, value=float(fin_defaults["annual_clv"]), step=20.0)
    with c4:
        save_rate = st.slider("Campaign Save Rate (%):", 5, 60, int(fin_defaults["save_rate"] * 100), step=5) / 100.0

    roi = calculate_campaign_roi(
        total_customers=total_cust,
        baseline_churn_rate=metrics_data["metadata"]["baseline_churn_rate_pct"] / 100.0,
        avg_annual_revenue=annual_clv,
        contact_cost=contact_cost,
        save_rate=save_rate,
        top_pct_targeted=0.20,
        top_pct_churn_capture_rate=top20_capture,
    )
    ev, md, cmp = roi["everyone"], roi["model"], roi["comparison"]

    k1, k2, k3 = st.columns(3)
    with k1:
        render_metric_card("Mass Blast ROI (100%)", f"{ev['roi_pct']:.1f}%", f"Cost: ${ev['campaign_cost']:,.0f} | Net: ${ev['net_gain']:,.0f}", variant="danger")
    with k2:
        render_metric_card("Model Targeting ROI (Top 20%)", f"{md['roi_pct']:.1f}%", f"Cost: ${md['campaign_cost']:,.0f} | Net: +${md['net_gain']:,.0f}", variant="success")
    with k3:
        render_metric_card("ROI Multiplier", f"{cmp['roi_multiplier']:.1f}x", f"Budget Saved: ${cmp['cost_savings']:,.0f} | Extra Profit: +${cmp['additional_profit']:,.0f}", variant="purple")

    fig = go.Figure(
        data=[
            go.Bar(name="Campaign Cost ($)", x=["Mass Blast (100%)", "Model Top 20%"], y=[ev["campaign_cost"], md["campaign_cost"]], marker_color="#EF4444"),
            go.Bar(name="Revenue Retained ($)", x=["Mass Blast (100%)", "Model Top 20%"], y=[ev["revenue_kept"], md["revenue_kept"]], marker_color="#0284C7"),
            go.Bar(name="Net Profit ($)", x=["Mass Blast (100%)", "Model Top 20%"], y=[ev["net_gain"], md["net_gain"]], marker_color="#10B981"),
        ]
    )
    fig.update_layout(barmode="group", title="Financial Impact Comparison ($)", height=380, template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        f"""
        <div class="callout-box" style="border-left: 4px solid #0D9488;">
            <b>⚡ Batch Scoring Performance Benchmark:</b>
            Scored <strong>{bench['rows_scored']:,} synthetic subscriber rows</strong> in <strong>{bench['duration_seconds']:.3f} seconds</strong>
            (<strong>{bench['rows_per_second']:,} rows/sec</strong>).
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_footer()
