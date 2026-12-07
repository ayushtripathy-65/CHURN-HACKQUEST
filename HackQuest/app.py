"""
app.py
RetainPulse AI — DataNova 2026 (Problem DN-BU-01)
Multi-page Streamlit application powered by st.navigation,
SQLite role-based authentication, lazy cached ML/SHAP/Survival pipelines,
and validated CSV upload support.
"""

import os
import sys
import importlib
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if not sys.path or sys.path[0] != BASE_DIR:
    if BASE_DIR in sys.path:
        sys.path.remove(BASE_DIR)
    sys.path.insert(0, BASE_DIR)

# Guard against stale module cache during Streamlit Cloud hot-reloads
if "src.utils" in sys.modules and not hasattr(sys.modules["src.utils"], "get_core_pipeline"):
    importlib.reload(sys.modules["src.utils"])

from src.auth import init_db, log_activity
from src.utils import (
    inject_custom_css,
    get_cached_data,
    get_core_pipeline,
    validate_uploaded_csv,
)
from views import (
    login,
    dashboard,
    eda,
    model_performance,
    survival_analysis,
    explainability,
    predictor,
    retention_playbook,
    roi_simulator,
    ab_calculator,
    admin_monitoring,
)

# ---------------------------------------------------------
# Page Config & Theme
# ---------------------------------------------------------
st.set_page_config(
    page_title="RetainPulse AI | DataNova 2026 Churn & Retention",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()
init_db()

if "user" not in st.session_state:
    st.session_state["user"] = None

user = st.session_state["user"]

# ---------------------------------------------------------
# Unauthenticated Gate -> Login Page Only
# ---------------------------------------------------------
if user is None:
    st.sidebar.markdown("## 🎯 **RetainPulse AI**")
    st.sidebar.markdown("**DataNova 2026** · Problem **DN-BU-01**")
    st.sidebar.markdown("---")
    st.sidebar.info("Sign in or use a 1-click Demo Login on the main screen to unlock the platform.")
    st.sidebar.markdown("**Current Page:** `Login / Home`")

    pg = st.navigation([
        st.Page(login.render, title="Login / Home", icon="🔐", url_path="login", default=True)
    ])
    pg.run()
    st.stop()

# ---------------------------------------------------------
# Authenticated Sidebar: User Info, Role, Dataset & Logout
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎯 **RetainPulse AI**")
    st.markdown("**DataNova 2026** · Problem **DN-BU-01**")
    st.markdown("---")

    role_emoji = "🔬" if user["role"] == "admin" else "💼"
    st.markdown(
        f"""
        <div style="background: rgba(255,255,255,0.08); padding: 12px; border-radius: 10px; margin-bottom: 10px;">
            <div style="font-weight: 700; font-size: 0.95rem;">{role_emoji} {user['name']}</div>
            <div style="font-size: 0.78rem; opacity: 0.85;">{user['email']}</div>
            <div style="margin-top: 6px; font-size: 0.75rem; font-weight: 700; color: #93C5FD;">
                Role: {user['role_label']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("🚪 Logout", use_container_width=True):
        log_activity(user["email"], user["role"], "LOGOUT", "Sidebar", "User signed out")
        st.session_state["user"] = None
        st.toast("Signed out successfully.", icon="👋")
        st.rerun()

    st.markdown("---")
    st.subheader("📁 Data Source")
    data_mode = st.radio(
        "Choose Dataset:",
        ["IBM Telco Churn (7,043 rows)", "Upload Custom CSV"],
        index=0,
    )
    uploaded_file = None
    if data_mode == "Upload Custom CSV":
        uploaded_file = st.file_uploader("Upload customer CSV", type=["csv"])
        if uploaded_file is None:
            st.info("Upload a Telco-schema CSV or switch back to the default IBM dataset.")

# Load & Validate Dataset
try:
    df_raw = get_cached_data(uploaded_file)
    if uploaded_file is not None:
        is_valid, missing_cols = validate_uploaded_csv(df_raw)
        if not is_valid:
            st.error(
                f"❌ Uploaded CSV is missing required columns: `{', '.join(missing_cols)}`. "
                "Please upload a Telco-compatible CSV or switch back to the default dataset."
            )
            st.stop()
        st.sidebar.success(f"Loaded {len(df_raw):,} rows × {len(df_raw.columns)} cols")
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

with st.spinner("Loading ML ensemble & TreeSHAP explainer..."):
    pipeline_bundle = get_core_pipeline(df_raw)

# ---------------------------------------------------------
# Multi-Page Navigation (st.navigation)
# ---------------------------------------------------------
nav_sections = {
    "Overview": [
        st.Page(lambda: dashboard.render(df_raw, pipeline_bundle), title="Dashboard", icon="📊", url_path="dashboard", default=True),
        st.Page(lambda: eda.render(df_raw, pipeline_bundle), title="Exploratory Data Analysis", icon="🔍", url_path="eda"),
    ],
    "ML & Survival Intelligence": [
        st.Page(lambda: model_performance.render(df_raw, pipeline_bundle), title="Model Performance & Thresholds", icon="🤖", url_path="model-performance"),
        st.Page(lambda: survival_analysis.render(df_raw, pipeline_bundle), title="Survival Analysis", icon="⏱️", url_path="survival-analysis"),
        st.Page(lambda: explainability.render(df_raw, pipeline_bundle), title="Explainability (SHAP)", icon="🧠", url_path="explainability"),
    ],
    "Retention & Business Impact": [
        st.Page(lambda: predictor.render(df_raw, pipeline_bundle), title="Real-Time Churn Predictor", icon="🎯", url_path="predictor"),
        st.Page(lambda: retention_playbook.render(df_raw, pipeline_bundle), title="Retention Playbook & Campaign", icon="📋", url_path="playbook"),
        st.Page(lambda: roi_simulator.render(df_raw, pipeline_bundle), title="Business Impact & ROI", icon="💰", url_path="roi-simulator"),
        st.Page(lambda: ab_calculator.render(df_raw, pipeline_bundle), title="A/B Test Calculator", icon="🧪", url_path="ab-calculator"),
    ],
}

if user["role"] == "admin":
    nav_sections["Administration"] = [
        st.Page(lambda: admin_monitoring.render(df_raw, pipeline_bundle), title="Admin / Model Monitoring", icon="🛡️", url_path="admin-monitoring"),
    ]

pg = st.navigation(nav_sections)

# Show Current Page & Optional Deck Download in Sidebar
with st.sidebar:
    st.markdown(f"**Current Page:** `{pg.title}`")
    pptx_path = os.path.join(BASE_DIR, "DataNova_2026_Customer_Churn_Retention_Strategy.pptx")
    if os.path.exists(pptx_path):
        st.markdown("---")
        with open(pptx_path, "rb") as f:
            st.download_button(
                label="📥 Download Deck (.pptx)",
                data=f.read(),
                file_name="DataNova_2026_Customer_Churn_Retention_Strategy.pptx",
                mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                use_container_width=True,
            )

pg.run()
