"""
views/explainability.py
Global SHAP Explainability & Permutation Feature Importance with Rank Agreement.
"""

import pandas as pd
import streamlit as st

from src.explainability import plot_shap_global_bar, plot_permutation_importance_bar
from src.utils import require_auth, render_footer


def render(df_raw: pd.DataFrame, pipeline_bundle: dict) -> None:
    require_auth()

    shap_importance_df = pipeline_bundle["shap_importance_df"]
    perm_df = pipeline_bundle["perm_df"]
    rank_agreement = pipeline_bundle["rank_agreement"]

    st.markdown('<div class="main-header">🧠 Explainability (SHAP & Permutation Importance)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Cross-validating TreeSHAP feature attributions against model-agnostic permutation importance.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="callout-box" style="border-left: 5px solid #0D9488;">
            <b>Attribution Stability Check:</b> Spearman Rank Correlation between SHAP Mean |Value| and Permutation Importance is
            <strong>r = {rank_agreement['spearman_corr']:.3f}</strong> (p = <strong>{rank_agreement['p_value']:.2e}</strong>) ·
            <span class="badge-pill-success">{rank_agreement['status']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 🌳 Global TreeSHAP Importance")
        st.plotly_chart(plot_shap_global_bar(shap_importance_df), use_container_width=True)

    with c2:
        st.markdown("### 🔀 Permutation Importance (PR-AUC Drop)")
        st.plotly_chart(plot_permutation_importance_bar(perm_df), use_container_width=True)

    st.markdown("### 📋 Side-by-Side Feature Ranking Comparison")
    merged = pd.merge(
        shap_importance_df.head(12)[["Feature", "Mean_Abs_SHAP"]],
        perm_df.head(12)[["Feature", "Importance_Mean"]],
        on="Feature",
        how="outer",
    ).fillna(0.0)
    st.dataframe(merged, use_container_width=True)

    render_footer()
