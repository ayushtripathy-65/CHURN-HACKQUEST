"""
utils.py
Shared SaaS design system, minimalistic dark-sidebar / light-canvas CSS theme,
Plotly chart styling helper, lazy cached model & data loaders,
CSV upload validation, role-based access guards, and footer.
"""

import os
import json
from typing import Optional
import pandas as pd
import streamlit as st

from src.data_loader import load_data
from src.preprocessor import prepare_train_test_split
from src.models import train_all_models, compare_models, save_model_bundle
from src.explainability import (
    get_shap_explainer,
    compute_global_shap_importance,
    compute_permutation_importance,
    calculate_shap_permutation_rank_agreement,
)
from src.survival import ChurnSurvivalModel
from src.calibration import compare_calibration_methods

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIRED_TELCO_COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "Contract",
    "InternetService",
    "PaymentMethod",
    "Churn",
]


def inject_custom_css() -> None:
    """Applies a calm, minimalistic SaaS design system (dark sidebar + crisp light canvas)."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

            html, body, [class*="css"] {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            }

            /* Main Canvas & Top Header Clearance */
            .stApp {
                background: linear-gradient(180deg, #EEF2F7 0%, #F4F7FB 50%, #EDF2F7 100%);
                color: #0F172A;
            }
            header[data-testid="stHeader"] {
                background: rgba(238, 242, 247, 0.85);
                backdrop-filter: blur(8px);
            }
            .block-container {
                padding: 4.75rem 2.4rem 2.5rem 2.4rem;
                max-width: 1320px;
            }

            /* Executive Midnight-Slate Sidebar */
            section[data-testid="stSidebar"] {
                background: linear-gradient(180deg, #0F172A 0%, #162033 100%);
                color: #E2E8F0;
                border-right: 1px solid #1E293B;
            }
            section[data-testid="stSidebar"] h1,
            section[data-testid="stSidebar"] h2,
            section[data-testid="stSidebar"] h3,
            section[data-testid="stSidebar"] h4,
            section[data-testid="stSidebar"] p,
            section[data-testid="stSidebar"] span,
            section[data-testid="stSidebar"] label,
            section[data-testid="stSidebar"] a,
            section[data-testid="stSidebar"] li {
                color: #E2E8F0 !important;
            }
            section[data-testid="stSidebar"] code {
                background-color: #1E293B !important;
                color: #93C5FD !important;
                border: 1px solid #334155 !important;
                padding: 2px 7px !important;
                border-radius: 6px !important;
                font-size: 0.8rem !important;
            }
            section[data-testid="stSidebar"] div[data-testid="stAlert"] {
                background-color: #1E293B !important;
                border: 1px solid #334155 !important;
                border-radius: 10px !important;
                color: #E2E8F0 !important;
            }
            section[data-testid="stSidebar"] div[data-testid="stAlert"] * {
                color: #E2E8F0 !important;
            }
            section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
                background-color: #1E293B !important;
                border: 1px dashed #475569 !important;
                color: #E2E8F0 !important;
            }
            section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
                color: #E2E8F0 !important;
            }
            section[data-testid="stSidebar"] .stButton > button {
                background-color: #2563EB !important;
                color: #FFFFFF !important;
                border: 1px solid rgba(255,255,255,0.08) !important;
                border-radius: 8px !important;
                font-weight: 600 !important;
                font-size: 0.85rem !important;
                padding: 0.45rem 0.9rem !important;
                transition: all 0.15s ease;
            }
            section[data-testid="stSidebar"] .stButton > button:hover {
                background-color: #1D4ED8 !important;
            }
            section[data-testid="stSidebar"] hr {
                border-color: #1E293B !important;
                margin: 0.9rem 0 !important;
            }

            /* Refined Page Header */
            .page-header-wrap {
                padding-bottom: 1rem;
                margin-bottom: 1.5rem;
                border-bottom: 1px solid #E2E8F0;
            }
            .main-header {
                font-size: 1.85rem;
                font-weight: 700;
                color: #0F172A;
                margin: 0 0 0.25rem 0;
                letter-spacing: -0.03em;
                line-height: 1.2;
            }
            .sub-header {
                font-size: 0.95rem;
                color: #64748B;
                margin: 0;
                line-height: 1.5;
                font-weight: 400;
            }

            /* Minimalistic Metric Cards */
            .metric-card {
                background: #FFFFFF;
                border-radius: 12px;
                padding: 18px 20px;
                border: 1px solid #E2E8F0;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
                margin-bottom: 14px;
                transition: border-color 0.15s ease, box-shadow 0.15s ease;
            }
            .metric-card:hover {
                border-color: #CBD5E1;
                box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
            }
            .metric-card-top {
                display: flex;
                align-items: center;
                justify-content: space-between;
                margin-bottom: 6px;
            }
            .metric-label {
                font-size: 0.74rem;
                color: #64748B;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
            }
            .metric-dot {
                width: 8px;
                height: 8px;
                border-radius: 50%;
                background-color: #0284C7;
                display: inline-block;
            }
            .metric-card-teal .metric-dot { background-color: #0D9488; }
            .metric-card-danger .metric-dot { background-color: #EF4444; }
            .metric-card-success .metric-dot { background-color: #10B981; }
            .metric-card-warning .metric-dot { background-color: #F59E0B; }
            .metric-card-purple .metric-dot { background-color: #6366F1; }

            .metric-value {
                font-size: 1.7rem;
                font-weight: 700;
                color: #0F172A;
                letter-spacing: -0.02em;
                font-variant-numeric: tabular-nums;
                line-height: 1.2;
            }
            .metric-sub {
                font-size: 0.8rem;
                color: #64748B;
                margin-top: 6px;
                font-weight: 400;
            }

            /* Clean Pills / Badges */
            .badge-pill-danger, .badge-pill-warning, .badge-pill-success, .badge-pill-info {
                padding: 3px 10px;
                border-radius: 9999px;
                font-weight: 600;
                font-size: 0.76rem;
                display: inline-block;
                letter-spacing: 0.01em;
            }
            .badge-pill-danger { background-color: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
            .badge-pill-warning { background-color: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
            .badge-pill-success { background-color: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
            .badge-pill-info { background-color: #F0F9FF; color: #0369A1; border: 1px solid #BAE6FD; }

            /* Clean Content Containers */
            .studio-card {
                background: #FFFFFF;
                border-radius: 12px;
                border: 1px solid #E2E8F0;
                padding: 20px 22px;
                margin-bottom: 16px;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            }
            .callout-box {
                background-color: #FFFFFF;
                border-radius: 10px;
                border: 1px solid #E2E8F0;
                padding: 14px 18px;
                margin-bottom: 14px;
                color: #334155;
                font-size: 0.9rem;
                line-height: 1.55;
            }

            /* Global Button Polish */
            .stButton > button {
                border-radius: 8px !important;
                font-weight: 600 !important;
                font-size: 0.88rem !important;
                padding: 0.45rem 1rem !important;
                transition: all 0.15s ease !important;
            }
            .stButton > button[kind="primary"] {
                background-color: #2563EB !important;
                border-color: #2563EB !important;
                color: #FFFFFF !important;
            }
            .stButton > button[kind="primary"]:hover {
                background-color: #1D4ED8 !important;
                border-color: #1D4ED8 !important;
            }

            /* Cleaner Tabs */
            .stTabs [data-baseweb="tab-list"] {
                gap: 8px;
                border-bottom: 1px solid #E2E8F0;
            }
            .stTabs [data-baseweb="tab"] {
                padding: 8px 14px;
                font-weight: 500;
                font-size: 0.9rem;
                color: #64748B;
            }
            .stTabs [aria-selected="true"] {
                color: #0F172A !important;
                font-weight: 600 !important;
            }

            /* Footer */
            .retainpulse-footer {
                margin-top: 3.5rem;
                padding: 18px 0 8px 0;
                border-top: 1px solid #E2E8F0;
                text-align: center;
                color: #94A3B8;
                font-size: 0.82rem;
            }

            /* Responsive Tablet Adjustments */
            @media (max-width: 1024px) {
                .block-container {
                    padding: 4.25rem 1.25rem 2rem 1.25rem;
                }
                .main-header {
                    font-size: 1.5rem;
                }
                .metric-value {
                    font-size: 1.35rem;
                }
                div[data-testid="stHorizontalBlock"] {
                    flex-wrap: wrap;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig, height: int = 340):
    """Applies a clean, minimalistic SaaS visual style to any Plotly figure."""
    fig.update_layout(
        height=height,
        template="plotly_white",
        font=dict(family="Inter, sans-serif", color="#334155", size=12),
        title_font=dict(size=15, color="#0F172A"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=16, r=16, t=44, b=16),
        xaxis=dict(showgrid=False, linecolor="#E2E8F0"),
        yaxis=dict(gridcolor="#F1F5F9", zerolinecolor="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def render_page_header(title: str, subtitle: str) -> None:
    """Renders a consistent, calm SaaS page title and subtitle with bottom hairline."""
    st.markdown(
        f"""
        <div class="page-header-wrap">
            <div class="main-header">{title}</div>
            <div class="sub-header">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, sub: str = "", variant: str = "") -> None:
    """Renders a minimalistic KPI card with subtle status dot."""
    variant_cls = f"metric-card-{variant}" if variant else ""
    st.markdown(
        f"""
        <div class="metric-card {variant_cls}">
            <div class="metric-card-top">
                <span class="metric-label">{label}</span>
                <span class="metric-dot"></span>
            </div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Renders a clean, understated footer across all pages."""
    st.markdown(
        """
        <div class="retainpulse-footer">
            <strong>RetainPulse AI</strong> · Customer Churn Prediction &amp; Retention Decision System ·
            Built for <strong>DataNova 2026</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_metrics() -> dict:
    """Loads single source of truth metrics from artifacts/metrics.json."""
    metrics_path = os.path.join(BASE_DIR, "artifacts", "metrics.json")
    if not os.path.exists(metrics_path):
        metrics_path = os.path.join(os.path.dirname(BASE_DIR), "artifacts", "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)
    from src.compute_metrics import run_compute_metrics
    return run_compute_metrics()


def validate_uploaded_csv(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Checks that an uploaded CSV contains the core columns needed for churn scoring."""
    missing = [col for col in REQUIRED_TELCO_COLUMNS if col not in df.columns]
    return len(missing) == 0, missing


@st.cache_data
def get_cached_data(uploaded_file=None) -> pd.DataFrame:
    """Loads and caches either default IBM Telco dataset or user-uploaded CSV."""
    if uploaded_file is not None:
        return load_data(uploaded_file)
    return load_data()


@st.cache_resource
def get_core_pipeline(df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42) -> dict:
    """
    Fast core ML pipeline loader (cached across page switches):
    Prepares splits, trains ensemble + base models, and initializes TreeSHAP explainer.
    """
    splits = prepare_train_test_split(df, test_size=test_size, random_state=random_state)
    trained_models = train_all_models(
        splits["X_train_proc"], splits["y_train"], random_state=random_state
    )
    comparison_df, eval_details = compare_models(
        trained_models, splits["X_test_proc"], splits["y_test"]
    )

    xgb_model = trained_models["XGBoost (Tuned)"]
    explainer = get_shap_explainer(xgb_model)

    sample_size = min(350, len(splits["X_test_proc"]))
    imp_df, _ = compute_global_shap_importance(
        explainer, splits["X_test_proc"][:sample_size], splits["feature_names"], top_n=15
    )

    best_model = trained_models["Ensemble (XGB + LR + RF)"]
    save_model_bundle(best_model, splits["preprocessor"])

    return {
        "splits": splits,
        "models": trained_models,
        "comparison_df": comparison_df,
        "eval_details": eval_details,
        "best_model": best_model,
        "xgb_model": xgb_model,
        "explainer": explainer,
        "shap_importance_df": imp_df,
    }


# Backwards-compatible alias
get_trained_pipeline = get_core_pipeline


@st.cache_resource
def get_survival_model(df: pd.DataFrame) -> ChurnSurvivalModel:
    """Lazily fits and caches the Cox PH survival model when needed."""
    survival_model = ChurnSurvivalModel(penalizer=0.1)
    survival_model.fit(df)
    return survival_model


@st.cache_data
def get_permutation_bundle(_best_model, _splits: dict, _shap_imp_df: pd.DataFrame, random_state: int = 42) -> tuple:
    """Lazily computes and caches permutation importance & Spearman rank agreement."""
    perm_df = compute_permutation_importance(
        _best_model,
        _splits["X_test_proc"],
        _splits["y_test"],
        _splits["feature_names"],
        scoring="average_precision",
        n_repeats=10,
        random_state=random_state,
        top_n=15,
    )
    rank_agreement = calculate_shap_permutation_rank_agreement(_shap_imp_df, perm_df)
    return perm_df, rank_agreement


@st.cache_resource
def get_calibration_bundle(_best_model, _splits: dict) -> dict:
    """Lazily fits and caches Isotonic vs Sigmoid calibration comparison."""
    return compare_calibration_methods(
        _best_model,
        _splits["X_train_proc"],
        _splits["y_train"],
        _splits["X_test_proc"],
        _splits["y_test"],
        cv=3,
    )


def require_auth(required_role: Optional[str] = None) -> dict:
    """
    Protects pages from unauthenticated access and enforces role permissions.
    Returns the authenticated user dict if authorized; otherwise halts page rendering.
    """
    user = st.session_state.get("user")
    if not user:
        st.warning("🔒 Please sign in to access this page.")
        st.stop()

    if required_role and user.get("role") != required_role:
        st.error(
            f"⛔ Access Restricted: This page requires **{required_role.title()}** privileges. "
            f"You are currently signed in as **{user.get('role_label')}**."
        )
        render_footer()
        st.stop()

    return user
