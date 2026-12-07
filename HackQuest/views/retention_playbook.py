"""
views/retention_playbook.py
2x2 Risk × Value Retention Matrix, Uplift Modeling Teaser,
and Campaign Generator with CSV Export (risk score + recommended action)
and SQLite Campaign History logging.
"""

import io
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.retention_engine import (
    assign_risk_tier,
    assign_value_tier,
    get_matrix_strategy,
    generate_personalized_actions,
)
from src.auth import save_campaign, log_activity
from src.utils import require_auth, render_page_header, render_footer


def render(df_raw: pd.DataFrame, pipeline_bundle: dict) -> None:
    user = require_auth()
    splits = pipeline_bundle["splits"]
    best_probs = pipeline_bundle["eval_details"]["Ensemble (XGB + LR + RF)"]["y_prob"]

    render_page_header(
        "📋 Retention Playbook & Campaign Generator",
        "Operationalize the 2×2 Risk-Value matrix and export CRM-ready campaign lists with risk scores and personalized actions.",
    )

    tab_matrix, tab_export, tab_uplift = st.tabs([
        "🧩 2×2 Risk × Value Matrix",
        "📥 Campaign List Generator (CSV)",
        "🚀 Uplift Modeling Teaser",
    ])

    with tab_matrix:
        q1, q2 = st.columns(2)
        with q1:
            st.markdown(
                """
                <div style="background-color:#FEF2F2; border-left:4px solid #EF4444; border-radius:8px; padding:16px; min-height:165px; margin-bottom:14px;">
                    <h4 style="color:#991B1B; margin:0 0 6px 0;">🔥 Priority Save (High Risk × High Value)</h4>
                    <div style="font-size:0.85rem; color:#7F1D1D; margin-bottom:6px;"><b>Criteria:</b> Monthly Charges ≥ $70 | Churn Risk ≥ 60%</div>
                    <div style="font-size:0.9rem; color:#450A0A;">
                        <b>Action:</b> Dedicated retention specialist call + 20% discount on 12-month contract lock-in + free security bundle.
                    </div>
                </div>
                <div style="background-color:#FEF3C7; border-left:4px solid #F59E0B; border-radius:8px; padding:16px; min-height:165px;">
                    <h4 style="color:#92400E; margin:0 0 6px 0;">⚡ Low-Cost Save (High Risk × Low Value)</h4>
                    <div style="font-size:0.85rem; color:#78350F; margin-bottom:6px;"><b>Criteria:</b> Monthly Charges &lt; $70 | Churn Risk ≥ 60%</div>
                    <div style="font-size:0.9rem; color:#451A03;">
                        <b>Action:</b> Automated SMS/email nudge + $5 autopay statement credit + 3-month TechSupport trial.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with q2:
            st.markdown(
                """
                <div style="background-color:#EFF6FF; border-left:4px solid #0284C7; border-radius:8px; padding:16px; min-height:165px; margin-bottom:14px;">
                    <h4 style="color:#1E40AF; margin:0 0 6px 0;">💎 Nurture &amp; Upsell (Low/Med Risk × High Value)</h4>
                    <div style="font-size:0.85rem; color:#1E3A8A; margin-bottom:6px;"><b>Criteria:</b> Monthly Charges ≥ $70 | Churn Risk &lt; 60%</div>
                    <div style="font-size:0.9rem; color:#172554;">
                        <b>Action:</b> VIP loyalty perks, early access to faster fiber tiers, and quarterly account satisfaction reviews.
                    </div>
                </div>
                <div style="background-color:#F1F5F9; border-left:4px solid #64748B; border-radius:8px; padding:16px; min-height:165px;">
                    <h4 style="color:#334155; margin:0 0 6px 0;">🛡️ Monitor &amp; Retain (Low/Med Risk × Low Value)</h4>
                    <div style="font-size:0.85rem; color:#475569; margin-bottom:6px;"><b>Criteria:</b> Monthly Charges &lt; $70 | Churn Risk &lt; 60%</div>
                    <div style="font-size:0.9rem; color:#0F172A;">
                        <b>Action:</b> Standard self-service portal &amp; periodic NPS survey; zero outbound promotional spend.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_export:
        st.markdown("### 📥 Export Targeted Campaign List with Risk Score & Recommended Action")
        segment = st.selectbox(
            "Select Target Audience:",
            [
                "Top 20% Highest Risk Accounts (Recommended - Maximizes ROI)",
                "All High Risk Accounts (Prob >= 60%)",
                "High & Medium Risk Accounts (Prob >= 35%)",
                "All Scored Test Customers",
            ],
        )

        scored_df = splits["X_test_raw"].copy()
        scored_df.insert(0, "customerID", splits["id_test"])
        scored_df["risk_score_pct"] = (best_probs * 100).round(2)
        scored_df["churn_probability"] = best_probs.round(4)
        scored_df["risk_tier"] = scored_df["churn_probability"].apply(assign_risk_tier)
        scored_df["value_tier"] = scored_df["MonthlyCharges"].apply(assign_value_tier)
        scored_df["playbook_strategy"] = scored_df.apply(
            lambda r: get_matrix_strategy(r["risk_tier"], r["value_tier"])["strategy"], axis=1
        )
        scored_df["recommended_action"] = scored_df.apply(
            lambda r: generate_personalized_actions(r, r["churn_probability"])[0]["action"], axis=1
        )

        if "Top 20%" in segment:
            campaign_df = scored_df.sort_values("churn_probability", ascending=False).head(int(len(scored_df) * 0.20))
        elif "High Risk Accounts" in segment:
            campaign_df = scored_df[scored_df["risk_tier"] == "High Risk"].sort_values("churn_probability", ascending=False)
        elif "Medium Risk" in segment:
            campaign_df = scored_df[scored_df["risk_tier"].isin(["High Risk", "Medium Risk"])].sort_values("churn_probability", ascending=False)
        else:
            campaign_df = scored_df.sort_values("churn_probability", ascending=False)

        st.write(f"Selected **{len(campaign_df):,}** accounts for campaign outreach.")
        st.dataframe(
            campaign_df[["customerID", "Contract", "MonthlyCharges", "tenure", "risk_score_pct", "risk_tier", "playbook_strategy", "recommended_action"]].head(25),
            use_container_width=True,
            hide_index=True,
        )

        csv_buf = io.StringIO()
        campaign_df.to_csv(csv_buf, index=False)

        c_dl, c_save = st.columns(2)
        with c_dl:
            st.download_button(
                label="📥 Download Campaign List (CSV)",
                data=csv_buf.getvalue(),
                file_name="retainpulse_campaign_list.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )
        with c_save:
            if st.button("💾 Log Campaign to History", use_container_width=True):
                est_cost = len(campaign_df) * 40.0
                est_saved = (campaign_df["churn_probability"].sum() * 0.25) * 780.0
                save_campaign(user["email"], segment, len(campaign_df), est_cost, est_saved - est_cost)
                log_activity(user["email"], user["role"], "SAVE_CAMPAIGN", "Retention Playbook", f"{segment} ({len(campaign_df)} rows)")
                st.toast("Campaign logged to SQLite history!", icon="📋")
                st.success("Campaign logged to SQLite history!")

    with tab_uplift:
        st.markdown(
            """
            <div class="callout-box" style="border-left: 4px solid #6366F1;">
                <b>Conceptual Uplift Modeling Teaser:</b> Predicting churn risk alone targets <i>Lost Causes</i> (who leave regardless)
                and <i>Sure Things</i> (who stay regardless). Next-generation causal uplift models target <b>Persuadables</b> where
                <code>Uplift = P(Churn | No Offer) - P(Churn | Offer)</code> is highest.
            </div>
            """,
            unsafe_allow_html=True,
        )
        fig_u = go.Figure()
        fig_u.add_shape(type="rect", x0=0, y0=0.5, x1=0.5, y1=1, fillcolor="#FEE2E2", opacity=0.7, line_width=0)
        fig_u.add_shape(type="rect", x0=0.5, y0=0.5, x1=1, y1=1, fillcolor="#D1FAE5", opacity=0.7, line_width=0)
        fig_u.add_shape(type="rect", x0=0, y0=0, x1=0.5, y1=0.5, fillcolor="#F1F5F9", opacity=0.7, line_width=0)
        fig_u.add_shape(type="rect", x0=0.5, y0=0, x1=1, y1=0.5, fillcolor="#FEF3C7", opacity=0.7, line_width=0)
        fig_u.add_trace(
            go.Scatter(
                x=[0.75, 0.25, 0.25, 0.75],
                y=[0.75, 0.75, 0.25, 0.25],
                mode="text",
                text=[
                    "<b>🎯 PERSUADABLES</b><br>(High Risk × High Uplift)<br><i>Target These</i>",
                    "<b>🪦 LOST CAUSES</b><br>(High Risk × Zero Uplift)<br><i>Do Not Subsidize</i>",
                    "<b>💤 SLEEPING DOGS</b><br>(Low Risk × Negative Uplift)<br><i>Do Not Disturb</i>",
                    "<b>🛡️ SURE THINGS</b><br>(Low Risk × Zero Uplift)<br><i>Stay Anyway</i>",
                ],
                textfont=dict(size=12, color="#0F172A"),
            )
        )
        fig_u.update_layout(
            title="Conceptual 2×2 Persuadability Matrix (Teaser)",
            xaxis=dict(title="Treatment Responsiveness (Uplift)", range=[0, 1], showgrid=False),
            yaxis=dict(title="Predicted Churn Propensity", range=[0, 1], showgrid=False),
            height=360,
            template="plotly_white",
        )
        st.plotly_chart(fig_u, use_container_width=True)

    render_footer()
