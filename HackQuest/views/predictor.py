"""
views/predictor.py
Real-Time Churn Predictor with 1-Click Demo Personas, Test Customer Lookup,
90-Day Survival Risk, Interactive JavaScript SHAP Force Plot,
Personalized Retention Actions, and SQLite Prediction Persistence.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.explainability import (
    explain_customer_prediction,
    generate_shap_force_html,
    plot_individual_waterfall,
)
from src.retention_engine import (
    assign_risk_tier,
    assign_value_tier,
    get_matrix_strategy,
    generate_personalized_actions,
)
from src.auth import save_prediction, log_activity
from src.utils import require_auth, render_footer

PERSONAS = {
    "Riya (High Risk)": {
        "gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
        "tenure": 4, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.0, "TotalCharges": 380.0,
    },
    "Riya (2-Year Contract)": {
        "gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
        "tenure": 4, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
        "Contract": "Two year", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.0, "TotalCharges": 380.0,
    },
    "Veteran (Low Risk)": {
        "gender": "Male", "SeniorCitizen": "No", "Partner": "Yes", "Dependents": "Yes",
        "tenure": 60, "PhoneService": "Yes", "MultipleLines": "Yes",
        "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
        "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Two year", "PaperlessBilling": "No", "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 65.0, "TotalCharges": 3900.0,
    },
}


def render(df_raw: pd.DataFrame, pipeline_bundle: dict) -> None:
    user = require_auth()

    splits = pipeline_bundle["splits"]
    best_model = pipeline_bundle["best_model"]
    explainer = pipeline_bundle["explainer"]
    survival_model = pipeline_bundle["survival_model"]

    st.markdown('<div class="main-header">🎯 Real-Time Churn Predictor & SHAP Force Plot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Score 1-click personas, test-set subscribers, or custom profiles with 90-day survival risk and saveable results.</div>',
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "Profiling Mode:",
        ["1-Click Demo Personas", "Test Set Customer Lookup", "Custom Customer Profile"],
        horizontal=True,
    )

    if mode == "1-Click Demo Personas":
        if "selected_persona" not in st.session_state:
            st.session_state.selected_persona = "Riya (High Risk)"

        p1, p2, p3 = st.columns(3)
        with p1:
            if st.button("🔥 Riya (High Risk)", use_container_width=True):
                st.session_state.selected_persona = "Riya (High Risk)"
        with p2:
            if st.button("⚡ Riya (2-Year Contract)", use_container_width=True):
                st.session_state.selected_persona = "Riya (2-Year Contract)"
        with p3:
            if st.button("🛡️ Veteran (Low Risk)", use_container_width=True):
                st.session_state.selected_persona = "Veteran (Low Risk)"

        customer_label = st.session_state.selected_persona
        active_dict = PERSONAS[customer_label].copy()
        st.info(f"Active Persona: **{customer_label}**")

    elif mode == "Test Set Customer Lookup":
        test_ids = list(splits["id_test"])
        selected_id = st.selectbox("Select Customer ID from Test Set:", test_ids[:500])
        idx = test_ids.index(selected_id)
        active_dict = splits["X_test_raw"].iloc[idx].to_dict()
        customer_label = f"Test ID: {selected_id}"

    else:
        customer_label = "Custom Subscriber"
        base = PERSONAS["Riya (High Risk)"].copy()
        c1, c2, c3 = st.columns(3)
        with c1:
            base["tenure"] = st.slider("Tenure (Months):", 0, 72, 8)
            base["Contract"] = st.selectbox("Contract:", ["Month-to-month", "One year", "Two year"])
            base["MonthlyCharges"] = st.slider("Monthly Charges ($):", 18.0, 120.0, 85.0)
            base["TechSupport"] = st.selectbox("Tech Support:", ["No", "Yes", "No internet service"])
        with c2:
            base["InternetService"] = st.selectbox("Internet Service:", ["Fiber optic", "DSL", "No"])
            base["OnlineSecurity"] = st.selectbox("Online Security:", ["No", "Yes", "No internet service"])
            base["OnlineBackup"] = st.selectbox("Online Backup:", ["No", "Yes", "No internet service"])
            base["DeviceProtection"] = st.selectbox("Device Protection:", ["No", "Yes", "No internet service"])
        with c3:
            base["PaymentMethod"] = st.selectbox(
                "Payment Method:",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
            base["PaperlessBilling"] = st.selectbox("Paperless Billing:", ["Yes", "No"])
            base["StreamingTV"] = st.selectbox("Streaming TV:", ["Yes", "No", "No internet service"])
            base["StreamingMovies"] = st.selectbox("Streaming Movies:", ["Yes", "No", "No internet service"])
        base["TotalCharges"] = base["MonthlyCharges"] * base["tenure"]
        active_dict = base

    # Predict
    cust_series = pd.Series(active_dict)
    cust_proc = splits["preprocessor"].transform(pd.DataFrame([cust_series]))
    prob_churn = float(best_model.predict_proba(cust_proc)[0][1])
    prob_90d = survival_model.predict_90_day_churn_prob(active_dict, current_tenure=float(cust_series["tenure"]))

    risk_tier = assign_risk_tier(prob_churn)
    value_tier = assign_value_tier(float(cust_series.get("MonthlyCharges", 0)))
    strategy = get_matrix_strategy(risk_tier, value_tier)

    # Save Prediction Button
    save_col1, save_col2 = st.columns([3, 1])
    with save_col2:
        if st.button("💾 Save Prediction Result", type="primary", use_container_width=True):
            save_prediction(
                user["email"],
                customer_label,
                active_dict,
                prob_churn,
                prob_90d,
                risk_tier,
                value_tier,
                strategy["strategy"],
            )
            log_activity(user["email"], user["role"], "SAVE_PREDICTION", "Real-Time Predictor", f"Saved {customer_label} ({prob_churn*100:.1f}%)")
            st.success("Prediction saved to SQLite!")

    # Gauges & Strategy Card
    g1, g2, g3 = st.columns([2, 2, 3])
    with g1:
        st.markdown("#### Churn Risk Score")
        gauge_color = "#EF4444" if prob_churn >= 0.60 else ("#F59E0B" if prob_churn >= 0.35 else "#10B981")
        fig_g = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob_churn * 100,
                number={"suffix": "%"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": gauge_color},
                    "steps": [
                        {"range": [0, 35], "color": "#ECFDF5"},
                        {"range": [35, 60], "color": "#FFFBEB"},
                        {"range": [60, 100], "color": "#FEF2F2"},
                    ],
                },
            )
        )
        fig_g.update_layout(height=230, margin=dict(l=20, r=20, t=25, b=10))
        st.plotly_chart(fig_g, use_container_width=True)

    with g2:
        st.markdown("#### ⏱️ 90-Day Churn Risk")
        c_90 = "#EF4444" if prob_90d >= 0.30 else ("#F59E0B" if prob_90d >= 0.15 else "#10B981")
        fig_90 = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob_90d * 100,
                number={"suffix": "%"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": c_90},
                    "steps": [
                        {"range": [0, 15], "color": "#ECFDF5"},
                        {"range": [15, 30], "color": "#FFFBEB"},
                        {"range": [30, 100], "color": "#FEF2F2"},
                    ],
                },
            )
        )
        fig_90.update_layout(height=230, margin=dict(l=20, r=20, t=25, b=10))
        st.plotly_chart(fig_90, use_container_width=True)

    with g3:
        st.markdown("#### Strategic Playbook Assignment")
        badge_r = "danger" if risk_tier == "High Risk" else ("warning" if risk_tier == "Medium Risk" else "success")
        badge_v = "danger" if value_tier == "High Value" else "warning"
        st.markdown(
            f"""
            <div class="studio-card">
                <div style="margin-bottom:8px;">
                    <span class="badge-pill-{badge_r}">{risk_tier}</span>
                    <span class="badge-pill-{badge_v}" style="margin-left:6px;">{value_tier}</span>
                </div>
                <h4 style="margin:4px 0 6px 0; color:#0F172A;">{strategy['strategy']}</h4>
                <p style="font-size:0.88rem; color:#475569; margin-bottom:8px;">{strategy['summary']}</p>
                <div style="font-size:0.85rem; color:#0F172A;">
                    <b>Channel:</b> {strategy['channel']}<br>
                    <b>Budget:</b> {strategy['budget_tier']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # What-If Comparison for Riya
    if mode == "1-Click Demo Personas" and "Riya" in customer_label:
        st.markdown("---")
        st.markdown("### ⚡ What-If Simulation: Contract Upgrade Impact")
        p_m2m = float(best_model.predict_proba(splits["preprocessor"].transform(pd.DataFrame([PERSONAS["Riya (High Risk)"]])))[0][1])
        p_2yr = float(best_model.predict_proba(splits["preprocessor"].transform(pd.DataFrame([PERSONAS["Riya (2-Year Contract)"]])))[0][1])
        w1, w2, w3 = st.columns(3)
        with w1:
            st.metric("Riya (Month-to-Month)", f"{p_m2m*100:.1f}% Risk", "High Risk")
        with w2:
            st.metric("Riya (2-Year Contract)", f"{p_2yr*100:.1f}% Risk", f"{(p_2yr - p_m2m)*100:.1f}% Drop", delta_color="inverse")
        with w3:
            st.success(f"Risk collapses by {abs(p_2yr - p_m2m)*100:.1f} percentage points with a 2-year lock-in!")

    # Personalized Actions
    st.markdown("### 💡 Recommended Retention Actions")
    actions = generate_personalized_actions(cust_series, prob_churn)
    act_cols = st.columns(len(actions))
    for i, act in enumerate(actions):
        with act_cols[i]:
            st.markdown(
                f"""
                <div class="callout-box" style="border-top: 3px solid #0D9488; min-height: 155px;">
                    <div style="font-size:0.78rem; font-weight:700; color:#0D9488; text-transform:uppercase;">{act['trigger']}</div>
                    <div style="font-size:0.9rem; font-weight:600; color:#0F172A; margin:6px 0;">{act['action']}</div>
                    <div style="font-size:0.8rem; color:#64748B;">{act['expected_impact']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # SHAP Force Plot & Waterfall
    st.markdown("---")
    st.markdown("### 🔍 Interactive JavaScript SHAP Force Plot")
    explanation = explain_customer_prediction(explainer, cust_proc[0], splits["feature_names"])
    force_html = generate_shap_force_html(explanation, splits["feature_names"])
    components.html(force_html, height=160, scrolling=False)

    st.markdown("### 🌊 Local Feature Impact Waterfall")
    st.plotly_chart(plot_individual_waterfall(explanation, max_features=8), use_container_width=True)

    render_footer()
