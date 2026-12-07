"""
views/login.py
Minimalistic Login / Home page for RetainPulse AI.
Supports email + password login, registration, and 1-click Demo Login.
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
        <div style="background: linear-gradient(135deg, #0B1120 0%, #0F172A 60%, #0D9488 100%);
                    padding: 28px 32px; border-radius: 14px; color: #FFFFFF; margin-bottom: 26px;
                    border: 1px solid #1E293B;">
            <div style="font-size: 0.78rem; font-weight: 600; letter-spacing: 0.08em; color: #5EEAD4; text-transform: uppercase;">
                DataNova 2026 · Problem DN-BU-01
            </div>
            <h1 style="margin: 6px 0 8px 0; font-size: 2.15rem; font-weight: 700; letter-spacing: -0.03em; color: #FFFFFF;">
                RetainPulse AI
            </h1>
            <p style="margin: 0; font-size: 0.98rem; color: #CBD5E1; max-width: 720px; line-height: 1.55;">
                Customer Churn Intelligence, Survival Forecasting &amp; Retention Decision System.
                Identify who is leaving, why, when, and which retention action maximizes ROI.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        st.markdown("### Sign In")
        tab_login, tab_register = st.tabs(["Email & Password", "Create Account"])

        with tab_login:
            with st.form("login_form", clear_on_submit=False):
                email = st.text_input("Email Address", placeholder="admin@retainpulse.ai or business@retainpulse.ai")
                password = st.text_input("Password", type="password", placeholder="Enter password")
                submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)

            if submitted:
                user = authenticate_user(email, password)
                if user:
                    st.session_state["user"] = user
                    log_activity(user["email"], user["role"], "LOGIN", "Login", "Authenticated with email/password")
                    st.toast(f"Welcome, {user['name']}!", icon="🎯")
                    st.rerun()
                else:
                    st.error("Invalid email or password. Use a Demo Login button below for instant access.")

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
        st.markdown("#### Instant Demo Access")
        st.caption("One-click sign-in for judges and reviewers:")

        d1, d2 = st.columns(2)
        with d1:
            if st.button("💼 Demo · Business User", use_container_width=True, type="primary"):
                user = get_demo_user("business")
                if user:
                    st.session_state["user"] = user
                    log_activity(user["email"], user["role"], "DEMO_LOGIN", "Login", "One-click Business User demo")
                    st.rerun()
            st.caption("`business@retainpulse.ai` / `demo123`")

        with d2:
            if st.button("🔬 Demo · Admin / DS", use_container_width=True):
                user = get_demo_user("admin")
                if user:
                    st.session_state["user"] = user
                    log_activity(user["email"], user["role"], "DEMO_LOGIN", "Login", "One-click Admin demo")
                    st.rerun()
            st.caption("`admin@retainpulse.ai` / `demo123`")

    with col_right:
        st.markdown("### Platform Snapshot")
        st.markdown(
            f"""
            <div class="studio-card">
                <div class="metric-label" style="margin-bottom:10px;">Verified Benchmarks</div>
                <ul style="padding-left: 18px; color: #334155; line-height: 1.85; font-size: 0.9rem; margin: 0;">
                    <li><strong>ROC-AUC:</strong> {perf['roc_auc']:.3f} &nbsp;|&nbsp; <strong>PR-AUC:</strong> {perf['pr_auc']:.3f}</li>
                    <li><strong>Recall @ 0.35:</strong> {perf['recall']*100:.1f}% ({perf['caught_churners_test']}/{perf['total_churners_test']} churners)</li>
                    <li><strong>Top 20% Capture:</strong> {metrics_data['gains_and_lift']['top_20_capture_rate_pct']:.1f}% ({metrics_data['gains_and_lift']['top_20_lift']:.2f}x Lift)</li>
                    <li><strong>Net Gain:</strong> +${fin['net_gain']:,.0f} ({fin['roi_pct']:.1f}% ROI)</li>
                    <li><strong>Throughput:</strong> {metrics_data['batch_scoring_benchmark']['rows_per_second']:,} rows/sec</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="callout-box">
                <div class="metric-label" style="margin-bottom:6px;">Role Permissions</div>
                <div style="font-size: 0.88rem; color: #475569;">
                • <strong>Business User:</strong> Dashboards, Real-Time Predictor, Playbook CSV Export, ROI Simulator, A/B Test Calculator.<br>
                • <strong>Admin / Data Scientist:</strong> Full suite plus PSI Drift Monitoring, Quarterly Retraining, and Activity Audit Logs.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_footer()
