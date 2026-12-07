"""
views/eda.py
Exploratory Data Analysis & In-Memory SQLite Cohort Query Engine.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import SQLiteCohortExplorer
from src.utils import require_auth, render_footer


def render(df_raw: pd.DataFrame, pipeline_bundle: dict) -> None:
    require_auth()

    st.markdown('<div class="main-header">🔍 Exploratory Data Analysis & SQLite Cohorts</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Slice customer distributions by contract, tenure, monthly spend, and run live SQL cohort queries.</div>',
        unsafe_allow_html=True,
    )

    tab_viz, tab_sql, tab_raw = st.tabs(["📊 Behavioral Distributions", "⚡ SQLite Cohort Engine", "🗂️ Dataset Preview"])

    with tab_viz:
        c1, c2 = st.columns(2)
        with c1:
            fig_tenure = px.histogram(
                df_raw,
                x="tenure",
                color="Churn",
                barmode="overlay",
                nbins=36,
                color_discrete_map={"No": "#10B981", "Yes": "#EF4444"},
                title="Tenure Distribution (Early-Life Churn Shock)",
            )
            fig_tenure.update_layout(height=360, template="plotly_white", xaxis_title="Tenure (Months)")
            st.plotly_chart(fig_tenure, use_container_width=True)

        with c2:
            fig_box = px.box(
                df_raw,
                x="Churn",
                y="MonthlyCharges",
                color="Churn",
                color_discrete_map={"No": "#10B981", "Yes": "#EF4444"},
                title="Monthly Charges Distribution by Churn Status",
            )
            fig_box.update_layout(height=360, template="plotly_white", yaxis_title="Monthly Charges ($)")
            st.plotly_chart(fig_box, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            pay_churn = (
                df_raw.groupby("PaymentMethod", observed=False)["Churn"]
                .apply(lambda s: (s == "Yes").mean() * 100)
                .reset_index()
            )
            pay_churn.columns = ["PaymentMethod", "Churn Rate (%)"]
            fig_pay = px.bar(
                pay_churn.sort_values("Churn Rate (%)", ascending=True),
                x="Churn Rate (%)",
                y="PaymentMethod",
                orientation="h",
                text="Churn Rate (%)",
                color="Churn Rate (%)",
                color_continuous_scale="Teal",
                title="Churn Rate by Payment Method",
            )
            fig_pay.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_pay.update_layout(height=340, template="plotly_white")
            st.plotly_chart(fig_pay, use_container_width=True)

        with c4:
            tech_churn = (
                df_raw.groupby("TechSupport", observed=False)["Churn"]
                .apply(lambda s: (s == "Yes").mean() * 100)
                .reset_index()
            )
            tech_churn.columns = ["TechSupport", "Churn Rate (%)"]
            fig_tech = px.bar(
                tech_churn,
                x="TechSupport",
                y="Churn Rate (%)",
                text="Churn Rate (%)",
                color="TechSupport",
                color_discrete_map={"No": "#EF4444", "Yes": "#10B981", "No internet service": "#94A3B8"},
                title="Churn Rate by Tech Support Adoption",
            )
            fig_tech.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_tech.update_layout(height=340, yaxis_range=[0, 55], template="plotly_white", showlegend=False)
            st.plotly_chart(fig_tech, use_container_width=True)

    with tab_sql:
        st.markdown("### ⚡ In-Memory SQLite Cohort Query Engine")
        explorer = SQLiteCohortExplorer(df_raw)
        presets = explorer.get_preset_queries()

        preset_choice = st.selectbox("Load a Preset Cohort Query:", ["Custom Query"] + list(presets.keys()))
        if preset_choice == "Custom Query":
            default_sql = """SELECT 
    Contract,
    InternetService,
    COUNT(*) AS total_subscribers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churners,
    ROUND(AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END) * 100, 1) AS churn_rate_pct,
    ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_bill
FROM customers
WHERE Contract = 'Month-to-month' AND MonthlyCharges >= 70.0
GROUP BY InternetService
ORDER BY churn_rate_pct DESC;"""
        else:
            default_sql = presets[preset_choice].strip()

        query_input = st.text_area("SQL Query Editor:", default_sql, height=160)
        if st.button("Run Cohort Query", type="primary"):
            res = explorer.query(query_input)
            if isinstance(res, pd.DataFrame) and "Error" in res.columns:
                st.error(f"SQL Execution Error: {res['Error'].iloc[0]}")
            elif isinstance(res, pd.DataFrame):
                st.success(f"Query returned {len(res)} rows.")
                st.dataframe(res, use_container_width=True)

    with tab_raw:
        st.markdown(f"### 🗂️ Dataset Sample ({len(df_raw):,} total rows, {len(df_raw.columns)} columns)")
        st.dataframe(df_raw.head(100), use_container_width=True)

    render_footer()
