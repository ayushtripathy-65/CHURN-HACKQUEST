"""
views/predictor.py
Minimalistic, executive-grade Real-Time Churn Predictor.
Clean customer selection, prominent Churn Probability + Risk Level + 2x2 Playbook Recommended Action,
polished SHAP Force Plot presentation, and SQLite prediction persistence.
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
from src.auth import save_prediction, get_saved_predictions, log_activity
from src.utils import (
    require_auth,
    render_page_header,
    render_metric_card,
    render_footer,
    get_survival_model,
    style_plotly_fig,
)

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

    render_page_header(
        "Real-Time Churn Predictor",
        "Select a persona, test-set account, or custom profile to inspect churn risk, 90-day survival, SHAP drivers, and recommended retention actions.",
    )

    with st.spinner("Loading survival model..."):
        survival_model = get_survival_model(df_raw)

    # 1. Clean Customer Selection
    mode = st.radio(
        "Customer Source",
        ["1-Click Demo Personas", "Test Set Customer", "Custom Profile"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if mode == "1-Click Demo Personas":
        if "selected_persona" not in st.session_state:
            st.session_state.selected_persona = "Riya (High Risk)"

        p1, p2, p3 = st.columns(3)
        with p1:
            if st.button("🔥 Riya · High Risk", use_container_width=True, type="primary" if st.session_state.selected_persona == "Riya (High Risk)" else "secondary"):
                st.session_state.selected_persona = "Riya (High Risk)"
                st.rerun()
        with p2:
            if st.button("⚡ Riya · 2-Year Contract", use_container_width=True, type="primary" if st.session_state.selected_persona == "Riya (2-Year Contract)" else "secondary"):
                st.session_state.selected_persona = "Riya (2-Year Contract)"
                st.rerun()
        with p3:
            if st.button("🛡️ Veteran · Low Risk", use_container_width=True, type="primary" if st.session_state.selected_persona == "Veteran (Low Risk)" else "secondary"):
                st.session_state.selected_persona = "Veteran (Low Risk)"
                st.rerun()

        customer_label = st.session_state.selected_persona
        active_dict = PERSONAS[customer_label].copy()

    elif mode == "Test Set Customer":
        test_ids = list(splits["id_test"])
        selected_id = st.selectbox("Select Subscriber ID", test_ids[:500])
        idx = test_ids.index(selected_id)
        active_dict = splits["X_test_raw"].iloc[idx].to_dict()
        customer_label = f"Subscriber {selected_id}"

    else:
        customer_label = "Custom Subscriber"
        base = PERSONAS["Riya (High Risk)"].copy()
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                base["tenure"] = st.slider("Tenure (Months)", 0, 72, 8)
                base["Contract"] = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                base["MonthlyCharges"] = st.slider("Monthly Charges ($)", 18.0, 120.0, 85.0)
                base["TechSupport"] = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            with c2:
                base["InternetService"] = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
                base["OnlineSecurity"] = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
                base["OnlineBackup"] = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
                base["DeviceProtection"] = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            with c3:
                base["PaymentMethod"] = st.selectbox(
                    "Payment Method",
                    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                )
                base["PaperlessBilling"] = st.selectbox("Paperless Billing", ["Yes", "No"])
                base["StreamingTV"] = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
                base["StreamingMovies"] = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        base["TotalCharges"] = base["MonthlyCharges"] * base["tenure"]
        active_dict = base

    # 2. Score Customer
    cust_series = pd.Series(active_dict)
    cust_proc = splits["preprocessor"].transform(pd.DataFrame([cust_series]))
    prob_churn = float(best_model.predict_proba(cust_proc)[0][1])
    prob_90d = survival_model.predict_90_day_churn_prob(active_dict, current_tenure=float(cust_series["tenure"]))

    risk_tier = assign_risk_tier(prob_churn)
    value_tier = assign_value_tier(float(cust_series.get("MonthlyCharges", 0)))
    strategy = get_matrix_strategy(risk_tier, value_tier)
    actions = generate_personalized_actions(cust_series, prob_churn)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    # 3. Profile Summary Strip
    st.markdown(
        f"""
        <div class="studio-card" style="padding: 14px 20px; display: flex; flex-wrap: wrap; gap: 20px; justify-content: space-between; align-items: center;">
            <div><span class="metric-label">Profile</span><div style="font-weight:600; color:#0F172A; margin-top:2px;">{customer_label}</div></div>
            <div><span class="metric-label">Tenure</span><div style="font-weight:600; color:#0F172A; margin-top:2px;">{int(active_dict['tenure'])} months</div></div>
            <div><span class="metric-label">Contract</span><div style="font-weight:600; color:#0F172A; margin-top:2px;">{active_dict['Contract']}</div></div>
            <div><span class="metric-label">Monthly Spend</span><div style="font-weight:600; color:#0F172A; margin-top:2px;">${float(active_dict['MonthlyCharges']):.2f}/mo</div></div>
            <div><span class="metric-label">Est. Annual CLV</span><div style="font-weight:600; color:#0F172A; margin-top:2px;">${float(active_dict['MonthlyCharges'])*12:,.0f}/yr</div></div>
            <div><span class="metric-label">Service · Payment</span><div style="font-weight:600; color:#0F172A; margin-top:2px;">{active_dict['InternetService']} · {active_dict['PaymentMethod']}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4. Primary Decision Row: Risk Gauges + Prominent 2x2 Playbook Action
    col_gauge, col_action = st.columns([5, 6], gap="large")

    with col_gauge:
        g_left, g_right = st.columns(2)
        with g_left:
            risk_variant = "danger" if prob_churn >= 0.60 else ("warning" if prob_churn >= 0.35 else "success")
            render_metric_card("Churn Probability", f"{prob_churn*100:.1f}%", f"Risk Tier: {risk_tier}", variant=risk_variant)
        with g_right:
            s_variant = "danger" if prob_90d >= 0.30 else ("warning" if prob_90d >= 0.15 else "success")
            render_metric_card("90-Day Churn Risk", f"{prob_90d*100:.1f}%", "Cox PH survival forecast", variant=s_variant)

        gauge_color = "#EF4444" if prob_churn >= 0.60 else ("#F59E0B" if prob_churn >= 0.35 else "#10B981")
        fig_g = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob_churn * 100,
                number={"suffix": "%", "font": {"size": 34, "color": "#0F172A"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#CBD5E1"},
                    "bar": {"color": gauge_color},
                    "bgcolor": "#F8FAFC",
                    "steps": [
                        {"range": [0, 35], "color": "#ECFDF5"},
                        {"range": [35, 60], "color": "#FFFBEB"},
                        {"range": [60, 100], "color": "#FEF2F2"},
                    ],
                },
            )
        )
        fig_g.update_layout(height=210, margin=dict(l=20, r=20, t=15, b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_g, use_container_width=True)

    with col_action:
        badge_r = "danger" if risk_tier == "High Risk" else ("warning" if risk_tier == "Medium Risk" else "success")
        badge_v = "danger" if value_tier == "High Value" else "warning"
        accent = "#EF4444" if risk_tier == "High Risk" else ("#F59E0B" if risk_tier == "Medium Risk" else "#0D9488")

        st.markdown(
            f"""
            <div class="studio-card" style="border-top: 3px solid {accent};">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                    <span class="metric-label">2×2 Playbook Recommendation</span>
                    <div>
                        <span class="badge-pill-{badge_r}">{risk_tier}</span>
                        <span class="badge-pill-{badge_v}" style="margin-left:4px;">{value_tier}</span>
                    </div>
                </div>
                <h3 style="margin:0 0 6px 0; font-size:1.3rem; font-weight:700; color:#0F172A;">{strategy['strategy']}</h3>
                <p style="font-size:0.88rem; color:#64748B; margin-bottom:14px; line-height:1.5;">{strategy['summary']}</p>
                <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:12px 14px; margin-bottom:12px;">
                    <div style="font-size:0.72rem; font-weight:700; color:#0D9488; text-transform:uppercase; letter-spacing:0.05em;">Recommended Primary Action</div>
                    <div style="font-size:0.95rem; font-weight:600; color:#0F172A; margin-top:4px;">{actions[0]['action']}</div>
                </div>
                <div style="display:flex; gap:18px; font-size:0.83rem; color:#475569;">
                    <div><strong style="color:#0F172A;">Channel:</strong> {strategy['channel']}</div>
                    <div><strong style="color:#0F172A;">Budget:</strong> {strategy['budget_tier']}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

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
            st.toast(f"Saved prediction for {customer_label}", icon="💾")

    # 5. What-If Simulation for Riya
    if mode == "1-Click Demo Personas" and "Riya" in customer_label:
        st.markdown("#### ⚡ What-If Impact: Switching to a 2-Year Contract")
        p_m2m = float(best_model.predict_proba(splits["preprocessor"].transform(pd.DataFrame([PERSONAS["Riya (High Risk)"]])))[0][1])
        p_2yr = float(best_model.predict_proba(splits["preprocessor"].transform(pd.DataFrame([PERSONAS["Riya (2-Year Contract)"]])))[0][1])
        w1, w2, w3 = st.columns(3)
        with w1:
            render_metric_card("Month-to-Month", f"{p_m2m*100:.1f}%", "Baseline high risk", variant="danger")
        with w2:
            render_metric_card("2-Year Contract", f"{p_2yr*100:.1f}%", f"{(p_2yr - p_m2m)*100:.1f} pp risk reduction", variant="success")
        with w3:
            render_metric_card("24-Month Contract Value", f"${PERSONAS['Riya (High Risk)']['MonthlyCharges']*24:,.0f}", "Secured recurring revenue", variant="teal")

    # 6. Additional Tailored Actions
    if len(actions) > 1:
        st.markdown("#### Supporting Retention Tactics")
        act_cols = st.columns(len(actions))
        for i, act in enumerate(actions):
            with act_cols[i]:
                st.markdown(
                    f"""
                    <div class="callout-box" style="min-height: 140px;">
                        <div style="font-size:0.72rem; font-weight:700; color:#0D9488; text-transform:uppercase; letter-spacing:0.04em;">{act['trigger']}</div>
                        <div style="font-size:0.88rem; font-weight:600; color:#0F172A; margin:6px 0;">{act['action']}</div>
                        <div style="font-size:0.8rem; color:#64748B;">{act['expected_impact']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # 7. Clean SHAP Force Plot & Local Waterfall
    st.markdown("---")
    st.markdown("#### Explainability: Local SHAP Drivers")
    st.caption("Red features push predicted churn risk higher; blue features protect retention and pull risk lower.")
    explanation = explain_customer_prediction(explainer, cust_proc[0], splits["feature_names"])
    force_html = generate_shap_force_html(explanation, splits["feature_names"])
    with st.container(border=True):
        components.html(force_html, height=180, scrolling=True)

    fig_wf = plot_individual_waterfall(explanation, max_features=8)
    style_plotly_fig(fig_wf, height=340)
    st.plotly_chart(fig_wf, use_container_width=True)

    # 8. Saved Predictions History
    with st.expander("💾 Saved Predictions History", expanded=False):
        saved = get_saved_predictions(user_email=None if user["role"] == "admin" else user["email"], limit=15)
        if saved:
            df_s = pd.DataFrame(saved)
            df_s["churn_prob"] = (df_s["churn_prob"] * 100).round(1).astype(str) + "%"
            df_s["prob_90d"] = (df_s["prob_90d"] * 100).round(1).astype(str) + "%"
            st.dataframe(df_s, use_container_width=True, hide_index=True)
        else:
            st.info("No saved predictions yet. Click **Save Prediction Result** above to store one.")

    render_footer()
