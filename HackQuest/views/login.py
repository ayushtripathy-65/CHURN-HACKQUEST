"""
views/login.py
Login / Home page for RetainPulse AI.
Supports email + password login, registration, and 1-click Demo Login
for both Business User and Admin / Data Scientist roles.
"""

import streamlit as st
from src.auth import authenticate_user, get_demo_user, register_user, log_activity
from src.utils import render_footer, load_metrics


def render():
    metrics_data = load_metrics()
    perf = metrics_data["performance"]
    fin = metrics_data["financial_impact"]["strategy_b_model_targeting"]

    st.markdown(
        """
        <div style="background: linear-gradient(135deg, #0F172A 0%, #0D9488 100%);
                    padding: 28px 32px; border-radius: 16px; color: #FFFFFF; margin-bottom: 24px;">
            <div style="font-size: 0.85rem; font-weight: 700; letter-spacing: 1px; color: #99F6E4; text-transform: uppercase;">
                DataNova 2026 · Problem Statement DN-BU-01
            </div>
            <h1 style="margin: 6px 0 8px 0; font-size: 2.3rem; font-weight: 800; color: #FFFFFF;">
                🎯 RetainPulse AI
            </h1>
            <p style="margin: 0; font-size: 1.05rem; color: #E2E8F0; max-width: 780px;">
                Enterprise Customer Churn Prediction, Survival Forecasting &amp; Retention Decision System.
                Find who is likely to leave, why, when, and what personalized intervention maximizes ROI.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        st.markdown("### 🔐 Sign In to RetainPulse AI")
        tab_login, tab_register = st.tabs(["Sign In", "Create Account"])

        with tab_login:
            with st.form("login_form", clear_on_submit=False):
                email = st.text_input("Email Address", placeholder="admin@retainpulse.ai or business@retainpulse.ai")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)

            if submitted:
                user = authenticate_user(email, password)
                if user:
                    st.session_state["user"] = user
                    log_activity(user["email"], user["role"], "LOGIN", "Login", "Authenticated with email/password")
                    st.success(f"Welcome back, **{user['name']}** ({user['role_label']})!")
                    st.rerun()
                else:
                    st.error("Invalid email or password. Try one of the 1-click Demo Login buttons below.")

        with tab_register:
            with st.form("register_form", clear_on_submit=True):
                reg_name = st.text_input("Full Name", placeholder="Alex Rivera")
                reg_email = st.text_input("Work Email", placeholder="alex@company.com")
                reg_pwd = st.text_input("Password (min 4 chars)", type="password")
                reg_role = st.selectbox(
                    "Role",
                    ["business", "admin"],
                    format_func=lambda r: "Business User" if r == "business" else "Admin / Data Scientist",
                )
                reg_submit = st.form_submit_button("Create Account", use_container_width=True)

            if reg_submit:
                ok, msg = register_user(reg_email, reg_name, reg_pwd, reg_role)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

        st.markdown("---")
        st.markdown("### ⚡ Instant Demo Login (For Judges & Recruiters)")
        st.caption("Enter immediately without creating an account using pre-seeded role credentials:")

        d1, d2 = st.columns(2)
        with d1:
            if st.button("💼 Demo: Business User", use_container_width=True, type="primary"):
                user = get_demo_user("business")
                if user:
                    st.session_state["user"] = user
                    log_activity(user["email"], user["role"], "DEMO_LOGIN", "Login", "One-click Business User demo")
                    st.rerun()
            st.caption("`business@retainpulse.ai` / `demo123`\n\nAccess: Dashboards, Predictor, Playbook, ROI, A/B Test")

        with d2:
            if st.button("🔬 Demo: Admin / Data Scientist", use_container_width=True):
                user = get_demo_user("admin")
                if user:
                    st.session_state["user"] = user
                    log_activity(user["email"], user["role"], "DEMO_LOGIN", "Login", "One-click Admin demo")
                    st.rerun()
            st.caption("`admin@retainpulse.ai` / `demo123`\n\nAccess: Full suite + PSI Drift Monitoring, Retraining & Logs")

    with col_right:
        st.markdown("### 📊 Platform Highlights")
        st.markdown(
            f"""
            <div class="studio-card">
                <p style="margin-top:0;"><b>Verified Model &amp; Business Impact</b> (from <code>metrics.json</code>):</p>
                <ul style="padding-left: 18px; color: #334155; line-height: 1.7;">
                    <li><b>ROC-AUC:</b> {perf['roc_auc']:.3f} &nbsp;|&nbsp; <b>PR-AUC:</b> {perf['pr_auc']:.3f}</li>
                    <li><b>Recall @ 0.35 Cutoff:</b> {perf['recall']*100:.1f}% ({perf['caught_churners_test']}/{perf['total_churners_test']} test churners)</li>
                    <li><b>Top 20% Capture:</b> {metrics_data['gains_and_lift']['top_20_capture_rate_pct']:.1f}% ({metrics_data['gains_and_lift']['top_20_lift']:.2f}x Lift)</li>
                    <li><b>Net Campaign Gain:</b> +${fin['net_gain']:,.0f} ({fin['roi_pct']:.1f}% ROI)</li>
                    <li><b>Batch Throughput:</b> {metrics_data['batch_scoring_benchmark']['rows_per_second']:,} rows/sec</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="callout-box" style="border-left: 4px solid #0D9488;">
                <b>Role-Based Access Control (RBAC):</b><br>
                <span style="font-size: 0.9rem; color: #475569;">
                • <b>Business User:</b> Executive KPIs, Real-Time Predictor, Saved Predictions, 2×2 Playbook CSV Export, ROI Simulator, A/B Calculator.<br>
                • <b>Admin / Data Scientist:</b> All Business features plus PSI Feature Drift Monitoring, Quarterly Retraining Simulation, and User Activity Audit Logs.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_footer()
