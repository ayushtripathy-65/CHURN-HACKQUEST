"""
views/roi_simulator.py
Minimalistic, executive-ready Business Impact & Campaign ROI Simulator.
Highlights Contact Everyone (100%) vs Model Targeting (Top 20%),
clean editable assumptions, and 100K batch-scoring benchmark.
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
    style_plotly_fig,
)


def render(df_raw: pd.DataFrame, pipeline_bundle: dict) -> None:
    require_auth()
    metrics_data = load_metrics()

    fin_defaults = metrics_data["financial_impact"]["assumptions"]
    default_churn_pct = float(metrics_data["metadata"]["baseline_churn_rate_pct"])
    default_capture_pct = float(metrics_data["gains_and_lift"]["top_20_capture_rate_pct"])
    bench = metrics_data["batch_scoring_benchmark"]

    render_page_header(
        "Business Impact & Campaign ROI",
        "Compare blind outreach against precision ML targeting with transparent, editable financial assumptions.",
    )

    # Editable Assumptions
    with st.expander("📌 Campaign Assumptions (Click to Edit)", expanded=False):
        a_top1, a_top2 = st.columns([4, 1])
        with a_top1:
            st.caption("Defaults are loaded from `artifacts/metrics.json`. Adjust any lever to model custom campaign economics.")
        with a_top2:
            if st.button("↺ Reset", use_container_width=True):
                for k in ["roi_cust", "roi_churn", "roi_capture", "roi_cost", "roi_clv", "roi_save"]:
                    if k in st.session_state:
                        del st.session_state[k]
                st.toast("Assumptions reset to defaults", icon="↺")
                st.rerun()

        c1, c2, c3 = st.columns(3)
        with c1:
            total_cust = st.number_input("Total Subscribers", min_value=1000, max_value=500000, value=int(metrics_data["metadata"]["dataset_rows"]), step=500, key="roi_cust")
            baseline_churn = st.slider("Baseline Churn Rate (%)", 5.0, 50.0, default_churn_pct, step=0.1, key="roi_churn") / 100.0
        with c2:
            top20_capture = st.slider("Top-20% Capture Rate (%)", 20.0, 90.0, default_capture_pct, step=0.5, key="roi_capture") / 100.0
            contact_cost = st.number_input("Cost per Contact ($)", min_value=5.0, max_value=200.0, value=float(fin_defaults["contact_cost"]), step=5.0, key="roi_cost")
        with c3:
            annual_clv = st.number_input("Annual CLV ($)", min_value=100.0, max_value=5000.0, value=float(fin_defaults["annual_clv"]), step=20.0, key="roi_clv")
            save_rate = st.slider("Offer Save Rate (%)", 5, 60, int(fin_defaults["save_rate"] * 100), step=5, key="roi_save") / 100.0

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

    # Headline ROI Cards
    k1, k2, k3 = st.columns(3)
    with k1:
        render_metric_card(
            "Contact Everyone (100%)",
            f"{ev['roi_pct']:.1f}% ROI",
            f"Net Gain: +${ev['net_gain']:,.0f} · Spend: ${ev['campaign_cost']:,.0f}",
            variant="danger",
        )
    with k2:
        render_metric_card(
            "Model Targeting (Top 20%)",
            f"{md['roi_pct']:.1f}% ROI",
            f"Net Gain: +${md['net_gain']:,.0f} · Spend: ${md['campaign_cost']:,.0f}",
            variant="success",
        )
    with k3:
        render_metric_card(
            "Precision Advantage",
            f"{cmp['roi_multiplier']:.1f}x ROI",
            f"${cmp['cost_savings']:,.0f} saved · +${cmp['additional_profit']:,.0f} extra profit",
            variant="teal",
        )

    # Side-by-Side Strategy Cards
    s1, s2 = st.columns(2, gap="large")
    with s1:
        st.markdown(
            f"""
            <div class="studio-card" style="border-top: 3px solid #EF4444;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                    <span class="metric-label">Strategy A</span>
                    <span class="badge-pill-danger">Mass Outreach</span>
                </div>
                <h3 style="margin:0 0 12px 0; font-size:1.2rem; color:#0F172A;">Contact Everyone (100%)</h3>
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; font-size:0.88rem; color:#475569;">
                    <div>Contacted: <strong style="color:#0F172A;">{ev['contacted']:,}</strong></div>
                    <div>Campaign Cost: <strong style="color:#0F172A;">${ev['campaign_cost']:,.0f}</strong></div>
                    <div>Churners Saved: <strong style="color:#0F172A;">{ev['churners_saved']:,}</strong></div>
                    <div>Revenue Kept: <strong style="color:#0F172A;">${ev['revenue_kept']:,.0f}</strong></div>
                    <div>Net Gain: <strong style="color:#0F172A;">+${ev['net_gain']:,.0f}</strong></div>
                    <div>ROI: <strong style="color:#B91C1C;">{ev['roi_pct']:.1f}%</strong></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f"""
            <div class="studio-card" style="border-top: 3px solid #10B981;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                    <span class="metric-label">Strategy B</span>
                    <span class="badge-pill-success">Recommended</span>
                </div>
                <h3 style="margin:0 0 12px 0; font-size:1.2rem; color:#0F172A;">Model Targeting (Top 20%)</h3>
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; font-size:0.88rem; color:#475569;">
                    <div>Contacted: <strong style="color:#0F172A;">{md['contacted']:,}</strong></div>
                    <div>Campaign Cost: <strong style="color:#0F172A;">${md['campaign_cost']:,.0f}</strong></div>
                    <div>Churners Saved: <strong style="color:#0F172A;">{md['churners_saved']:,}</strong></div>
                    <div>Revenue Kept: <strong style="color:#0F172A;">${md['revenue_kept']:,.0f}</strong></div>
                    <div>Net Gain: <strong style="color:#047857;">+${md['net_gain']:,.0f}</strong></div>
                    <div>ROI: <strong style="color:#047857;">{md['roi_pct']:.1f}%</strong></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Visual Comparison Chart
    fig = go.Figure(
        data=[
            go.Bar(name="Campaign Cost", x=["Contact Everyone (100%)", "Model Targeting (Top 20%)"], y=[ev["campaign_cost"], md["campaign_cost"]], marker_color="#EF4444"),
            go.Bar(name="Revenue Retained", x=["Contact Everyone (100%)", "Model Targeting (Top 20%)"], y=[ev["revenue_kept"], md["revenue_kept"]], marker_color="#0284C7"),
            go.Bar(name="Net Gain", x=["Contact Everyone (100%)", "Model Targeting (Top 20%)"], y=[ev["net_gain"], md["net_gain"]], marker_color="#10B981"),
        ]
    )
    fig.update_layout(barmode="group", title="Financial Comparison ($)")
    style_plotly_fig(fig, height=360)
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"⚡ Audited Batch Throughput: Scored {bench['rows_scored']:,} rows in {bench['duration_seconds']:.3f}s ({bench['rows_per_second']:,} rows/sec) · "
        f"Assumptions: {baseline_churn*100:.1f}% baseline churn, {top20_capture*100:.1f}% top-20% capture, ${contact_cost:.0f} contact cost, ${annual_clv:.0f} CLV, {save_rate*100:.0f}% save rate."
    )

    render_footer()
