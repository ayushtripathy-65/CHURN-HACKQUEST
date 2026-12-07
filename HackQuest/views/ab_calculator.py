"""
views/ab_calculator.py
A/B Experimentation & Rollout Calculator using statsmodels two-proportion z-test.
"""

import math
import pandas as pd
import streamlit as st
from statsmodels.stats.proportion import proportion_effectsize
from statsmodels.stats.power import NormalIndPower

from src.utils import require_auth, render_metric_card, render_footer, load_metrics


def render(df_raw: pd.DataFrame, pipeline_bundle: dict) -> None:
    require_auth()
    metrics_data = load_metrics()

    st.markdown('<div class="main-header">🧪 A/B Test Sample Size & Duration Calculator</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Plan statistically powered retention experiments before scaling costly offers across your customer base.</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### ⚙️ Experiment Parameters")
        base_churn = st.slider(
            "Baseline Churn Rate (%):",
            5.0,
            50.0,
            float(metrics_data["metadata"]["baseline_churn_rate_pct"]),
            step=0.1,
        ) / 100.0
        mde = st.slider("Minimum Detectable Effect (Relative % Reduction):", 5.0, 30.0, 10.0, step=1.0) / 100.0
        power = st.slider("Statistical Power (1 - β):", 0.70, 0.95, 0.80, step=0.05)
        alpha = st.slider("Significance Level (α):", 0.01, 0.10, 0.05, step=0.01)
        weekly_vol = st.number_input("Weekly Eligible High-Risk Customers:", min_value=50, max_value=20000, value=500, step=50)

    p1 = base_churn
    p2 = p1 * (1.0 - mde)
    effect_size = proportion_effectsize(p1, p2)
    n_arm = math.ceil(NormalIndPower().solve_power(effect_size=effect_size, alpha=alpha, power=power, alternative="two-sided"))
    n_total = n_arm * 2
    weeks = n_total / weekly_vol

    with c2:
        st.markdown("#### 📊 Required Sample Size & Rollout Timeline")
        render_metric_card("Required Sample Size Per Arm", f"{n_arm:,} customers", f"Total across Control + Treatment: {n_total:,}", variant="purple")
        dur_variant = "danger" if weeks > 12 else ("warning" if weeks > 6 else "success")
        render_metric_card("Estimated Test Duration", f"{weeks:.1f} weeks", f"Based on {weekly_vol:,} eligible customers / week", variant=dur_variant)

        st.markdown(
            f"""
            <div class="callout-box">
                <b>Hypothesis Summary:</b><br>
                • <b>Null ($H_0$):</b> Retention offer has no effect ($p_1 = p_2 = {p1*100:.1f}\\%$).<br>
                • <b>Alternative ($H_1$):</b> Churn drops from <strong>{p1*100:.1f}%</strong> to <strong>{p2*100:.1f}%</strong>
                  (absolute reduction of {(p1 - p2)*100:.2f} percentage points).<br>
                • At {int(power*100)}% power and α = {alpha:.2f}, split {n_total:,} eligible accounts 50/50.
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_footer()
