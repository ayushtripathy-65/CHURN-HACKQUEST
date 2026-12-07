"""
utils.py
Shared UI components, dark-sidebar / light-canvas CSS theme,
lazy cached model & data loaders for fast page transitions,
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
    """Applies a modern dark-sidebar + light-canvas blue/teal SaaS theme with responsive tablet support."""
    st.markdown(
        """
        <style>
            /* Main Canvas */
            .stApp {
                background-color: #F8FAFC;
            }
            .block-container {
                padding-top: 1.75rem;
                padding-bottom: 2rem;
            }

            /* Dark Sidebar */
            section[data-testid="stSidebar"] {
                background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
                color: #E2E8F0;
                border-right: 1px solid #334155;
            }
            section[data-testid="stSidebar"] * {
                color: #E2E8F0 !important;
            }
            section[data-testid="stSidebar"] .stButton > button {
                background-color: #0D9488 !important;
                color: #FFFFFF !important;
                border: none !important;
                border-radius: 8px !important;
                font-weight: 600 !important;
                transition: background-color 0.2s ease;
            }
            section[data-testid="stSidebar"] .stButton > button:hover {
                background-color: #0F766E !important;
            }
            section[data-testid="stSidebar"] hr {
                border-color: #334155 !important;
            }

            /* Page Headers */
            .main-header {
                font-size: 2.0rem;
                font-weight: 800;
                color: #0F172A;
                margin-bottom: 0.2rem;
                letter-spacing: -0.5px;
                line-height: 1.2;
            }
            .sub-header {
                font-size: 0.98rem;
                color: #475569;
                margin-bottom: 1.35rem;
                line-height: 1.45;
            }

            /* Metric Cards */
            .metric-card {
                background: #FFFFFF;
                border-radius: 12px;
                padding: 16px 18px;
                box-shadow: 0 4px 6px -1px rgba(15, 23, 42, 0.06), 0 2px 4px -1px rgba(15, 23, 42, 0.04);
                border: 1px solid #E2E8F0;
                border-left: 5px solid #0284C7;
                margin-bottom: 14px;
                transition: transform 0.15s ease, box-shadow 0.15s ease;
            }
            .metric-card:hover {
                transform: translateY(-2px);
                box-shadow: 0 8px 14px -3px rgba(15, 23, 42, 0.08);
            }
            .metric-card-teal {
                border-left: 5px solid #0D9488;
                background: linear-gradient(180deg, #FFFFFF 0%, #F0FDFA 100%);
            }
            .metric-card-danger {
                border-left: 5px solid #EF4444;
                background: linear-gradient(180deg, #FFFFFF 0%, #FEF2F2 100%);
            }
            .metric-card-success {
                border-left: 5px solid #10B981;
                background: linear-gradient(180deg, #FFFFFF 0%, #ECFDF5 100%);
            }
            .metric-card-warning {
                border-left: 5px solid #F59E0B;
                background: linear-gradient(180deg, #FFFFFF 0%, #FFFBEB 100%);
            }
            .metric-card-purple {
                border-left: 5px solid #6366F1;
                background: linear-gradient(180deg, #FFFFFF 0%, #EEF2FF 100%);
            }
            .metric-label {
                font-size: 0.76rem;
                color: #64748B;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.5px;
            }
            .metric-value {
                font-size: 1.6rem;
                font-weight: 800;
                color: #0F172A;
                margin-top: 4px;
            }
            .metric-sub {
                font-size: 0.8rem;
                color: #64748B;
                margin-top: 4px;
            }

            /* Badges */
            .badge-pill-danger {
                background-color: #FEE2E2;
                color: #991B1B;
                padding: 4px 10px;
                border-radius: 9999px;
                font-weight: 700;
                font-size: 0.8rem;
                display: inline-block;
                border: 1px solid #FCA5A5;
            }
            .badge-pill-warning {
                background-color: #FEF3C7;
                color: #92400E;
                padding: 4px 10px;
                border-radius: 9999px;
                font-weight: 700;
                font-size: 0.8rem;
                display: inline-block;
                border: 1px solid #FCD34D;
            }
            .badge-pill-success {
                background-color: #D1FAE5;
                color: #065F46;
                padding: 4px 10px;
                border-radius: 9999px;
                font-weight: 700;
                font-size: 0.8rem;
                display: inline-block;
                border: 1px solid #6EE7B7;
            }
            .badge-pill-info {
                background-color: #E0F2FE;
                color: #075985;
                padding: 4px 10px;
                border-radius: 9999px;
                font-weight: 700;
                font-size: 0.8rem;
                display: inline-block;
                border: 1px solid #7DD3FC;
            }

            /* Containers */
            .studio-card {
                background: #FFFFFF;
                border-radius: 12px;
                border: 1px solid #E2E8F0;
                padding: 18px 20px;
                margin-bottom: 16px;
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            }
            .callout-box {
                background-color: #FFFFFF;
                border-radius: 10px;
                border: 1px solid #E2E8F0;
                padding: 15px 18px;
                margin-bottom: 14px;
                color: #1E293B;
            }

            /* Footer */
            .retainpulse-footer {
                margin-top: 3rem;
                padding: 16px 0;
                border-top: 1px solid #E2E8F0;
                text-align: center;
                color: #64748B;
                font-size: 0.85rem;
            }

            /* Responsive Tablet Adjustments */
            @media (max-width: 1024px) {
                .main-header {
                    font-size: 1.65rem;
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


def render_page_header(title: str, subtitle: str) -> None:
    """Renders a consistent page title and subtitle across every module."""
    st.markdown(f'<div class="main-header">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sub-header">{subtitle}</div>', unsafe_allow_html=True)


def render_metric_card(label: str, value: str, sub: str = "", variant: str = "") -> None:
    """Renders a styled KPI metric card."""
    variant_cls = f"metric-card-{variant}" if variant else ""
    st.markdown(
        f"""
        <div class="metric-card {variant_cls}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Renders a consistent professional footer across all pages."""
    st.markdown(
        """
        <div class="retainpulse-footer">
            <strong>RetainPulse AI</strong> · Customer Churn Prediction &amp; Retention Decision System ·
            <span>Built for <strong>DataNova 2026</strong> (Problem DN-BU-01)</span>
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
