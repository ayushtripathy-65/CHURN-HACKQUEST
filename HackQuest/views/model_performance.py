"""
views/model_performance.py
Model Performance, Interactive Threshold Studio, Lift/Gains with Bootstrap CIs,
Probability Calibration Reliability Curve, and Cost Matrix Expected Profit Curve.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.models import evaluate_model
from src.calibration import compute_reliability_curve, compute_cost_matrix_profit_curve
from src.utils import (
    require_auth,
    render_page_header,
    render_metric_card,
    render_footer,
    load_metrics,
    get_calibration_bundle,
)


def render(df_raw: pd.DataFrame, pipeline_bundle: dict) -> None:
    require_auth()
    metrics_data = load_metrics()

    splits = pipeline_bundle["splits"]
    best_model = pipeline_bundle["best_model"]
    comparison_df = pipeline_bundle["comparison_df"]

    ci_data = metrics_data["confidence_intervals_95"]
    cal_meta = metrics_data["probability_calibration"]
    cost_meta = metrics_data["cost_matrix_analysis"]
    gains_data = metrics_data["gains_and_lift"]

    st.markdown('<div class="main-header">🤖 Model Performance & Threshold Studio</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Tune decision thresholds, inspect Lift &amp; Gains, verify probability calibration, and optimize expected profit.</div>',
        unsafe_allow_html=True,
    )

    tab_thresh, tab_gains, tab_cal, tab_board = st.tabs([
        "🎯 Threshold Studio",
        "📈 Lift, Gains & 95% CIs",
        "⚖️ Calibration & Cost Matrix",
        "🏆 Model Leaderboard",
    ])

    with tab_thresh:
        if "custom_thresh" not in st.session_state:
            st.session_state.custom_thresh = float(metrics_data["metadata"]["operating_threshold"])

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            if st.button("🎯 High Recall (0.35)", use_container_width=True):
                st.session_state.custom_thresh = 0.35
        with b2:
            if st.button(f"💰 Cost-Optimal ({cost_meta['optimal_threshold']:.2f})", use_container_width=True):
                st.session_state.custom_thresh = float(cost_meta["optimal_threshold"])
        with b3:
            if st.button("⚖️ Balanced F1 (0.45)", use_container_width=True):
                st.session_state.custom_thresh = 0.45
        with b4:
            if st.button("🛡️ Standard (0.50)", use_container_width=True):
                st.session_state.custom_thresh = 0.50

        custom_thresh = st.slider(
            "Operating Decision Threshold:",
            min_value=0.10,
            max_value=0.85,
            value=float(st.session_state.custom_thresh),
            step=0.01,
        )

        live_eval = evaluate_model(best_model, splits["X_test_proc"], splits["y_test"], threshold=custom_thresh)
        cm = live_eval["confusion_matrix"]
        tn, fp, fn, tp = int(cm[0][0]), int(cm[0][1]), int(cm[1][0]), int(cm[1][1])
        total_churners = int(np.sum(splits["y_test"] == 1))

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_metric_card("Recall (Sensitivity)", f"{live_eval['recall']*100:.1f}%", f"{tp} of {total_churners} churners caught", variant="danger")
        with k2:
            render_metric_card("Precision", f"{live_eval['precision']*100:.1f}%", f"{fp} false alarms")
        with k3:
            render_metric_card("ROC-AUC", f"{live_eval['roc_auc']:.3f}", f"95% CI: {ci_data['roc_auc']['display']}", variant="success")
        with k4:
            render_metric_card("PR-AUC", f"{live_eval['pr_auc']:.3f}", f"95% CI: {ci_data['pr_auc']['display']}", variant="purple")

        col_cm, col_pr = st.columns(2)
        with col_cm:
            cm_fig = px.imshow(
                [[tn, fp], [fn, tp]],
                x=["Predicted Stay", "Predicted Churn"],
                y=["Actual Stay", "Actual Churn"],
                text_auto=True,
                color_continuous_scale="Blues",
                title=f"Confusion Matrix @ Cutoff {custom_thresh:.2f}",
            )
            cm_fig.update_layout(height=350, template="plotly_white")
            st.plotly_chart(cm_fig, use_container_width=True)

        with col_pr:
            sweep_df = live_eval["threshold_sweep"]
            fig_pr = go.Figure()
            fig_pr.add_trace(
                go.Scatter(
                    x=sweep_df["Recall"],
                    y=sweep_df["Precision"],
                    mode="lines+markers",
                    name="PR Sweep",
                    line=dict(color="#0284C7", width=2.5),
                )
            )
            fig_pr.add_trace(
                go.Scatter(
                    x=[live_eval["recall"]],
                    y=[live_eval["precision"]],
                    mode="markers",
                    marker=dict(size=14, color="#EF4444", line=dict(width=2, color="#FFFFFF")),
                    name=f"Operating Point ({custom_thresh:.2f})",
                )
            )
            fig_pr.update_layout(
                title="Precision vs Recall Tradeoff",
                xaxis_title="Recall",
                yaxis_title="Precision",
                height=350,
                template="plotly_white",
            )
            st.plotly_chart(fig_pr, use_container_width=True)

    with tab_gains:
        top_20_gain = gains_data["top_20_capture_rate_pct"]
        top_20_lift = gains_data["top_20_lift"]
        top_10_gain = gains_data["top_10_capture_rate_pct"]
        top_10_lift = gains_data["top_10_lift"]

        g1, g2, g3, g4 = st.columns(4)
        with g1:
            render_metric_card("Top 20% Capture", f"{top_20_gain:.1f}%", f"95% CI: {ci_data['top_20_capture']['display']}", variant="danger")
        with g2:
            render_metric_card("Top 20% Lift", f"{top_20_lift:.2f}x", "Over random contacting", variant="success")
        with g3:
            render_metric_card("Top 10% Capture", f"{top_10_gain:.1f}%", "Highest-risk decile")
        with g4:
            render_metric_card("Top 10% Lift", f"{top_10_lift:.2f}x", "Concentrated risk", variant="purple")

        gains_df = pd.DataFrame(gains_data["deciles"])
        cg1, cg2 = st.columns(2)
        with cg1:
            fig_gains = go.Figure()
            fig_gains.add_trace(
                go.Scatter(
                    x=[0] + list(gains_df["pct_customers"]),
                    y=[0] + list(gains_df["cum_gains_pct"]),
                    mode="lines+markers",
                    name="Model Gains",
                    line=dict(color="#0284C7", width=3),
                )
            )
            fig_gains.add_trace(
                go.Scatter(
                    x=[0, 100], y=[0, 100], mode="lines", name="Random Baseline", line=dict(dash="dash", color="#94A3B8")
                )
            )
            fig_gains.add_vline(x=20, line_dash="dash", line_color="#EF4444", annotation_text=f"Top 20%: {top_20_gain:.1f}%")
            fig_gains.update_layout(
                title="Cumulative Gains Curve",
                xaxis_title="% of Customers Contacted",
                yaxis_title="% of Churners Captured",
                height=360,
                template="plotly_white",
            )
            st.plotly_chart(fig_gains, use_container_width=True)

        with cg2:
            fig_lift = px.bar(
                gains_df, x="decile", y="lift", text="lift", color="lift", color_continuous_scale="Teal", title="Lift by Decile"
            )
            fig_lift.update_traces(texttemplate="%{text:.2f}x", textposition="outside")
            fig_lift.update_layout(height=360, template="plotly_white")
            st.plotly_chart(fig_lift, use_container_width=True)

        st.dataframe(gains_df, use_container_width=True)

    with tab_cal:
        st.markdown(
            f"""
            <div class="callout-box" style="border-left: 4px solid #10B981;">
                <b>Probability Calibration (<code>CalibratedClassifierCV</code>):</b> Selected <strong>{cal_meta['best_method'].capitalize()}</strong>.
                Brier score improved from <strong>{cal_meta['brier_uncalibrated']:.4f}</strong> to <strong>{cal_meta['brier_calibrated']:.4f}</strong>
                (<strong>-{cal_meta['brier_reduction_pct']:.1f}%</strong> calibration error).
            </div>
            """,
            unsafe_allow_html=True,
        )

        cal1, cal2 = st.columns(2)
        with st.spinner("Computing Isotonic vs Sigmoid calibration reliability curve..."):
            cal_bundle = get_calibration_bundle(best_model, splits)
        with cal1:
            uncal_rel = compute_reliability_curve(splits["y_test"], cal_bundle["uncalibrated"]["probs"])
            cal_rel = compute_reliability_curve(splits["y_test"], cal_bundle["best_probs"])

            fig_rel = go.Figure()
            fig_rel.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#94A3B8"), name="Perfect"))
            fig_rel.add_trace(go.Scatter(x=uncal_rel["prob_pred"], y=uncal_rel["prob_true"], mode="lines+markers", line=dict(color="#EF4444"), name=f"Raw (Brier {uncal_rel['brier_score']:.4f})"))
            fig_rel.add_trace(go.Scatter(x=cal_rel["prob_pred"], y=cal_rel["prob_true"], mode="lines+markers", line=dict(color="#10B981", width=3), name=f"Calibrated (Brier {cal_rel['brier_score']:.4f})"))
            fig_rel.update_layout(
                title="Reliability Curve",
                xaxis_title="Mean Predicted Probability",
                yaxis_title="Empirical Churn Fraction",
                height=380,
                template="plotly_white",
            )
            st.plotly_chart(fig_rel, use_container_width=True)

        with cal2:
            c_fp, c_fn, c_sr = st.columns(3)
            with c_fp:
                cfg_fp = st.number_input("FP Cost ($):", value=40.0, step=5.0)
            with c_fn:
                cfg_fn = st.number_input("FN Cost ($ CLV):", value=780.0, step=20.0)
            with c_sr:
                cfg_sr = st.number_input("Save Rate (%):", value=25.0, step=5.0) / 100.0

            profit_res = compute_cost_matrix_profit_curve(
                splits["y_test"], cal_bundle["best_probs"], fp_cost=cfg_fp, fn_cost=cfg_fn, save_rate=cfg_sr
            )
            p_df = profit_res["profit_curve_df"]
            opt_th = profit_res["optimal_threshold"]
            max_p = profit_res["max_net_profit"]

            fig_prof = go.Figure()
            fig_prof.add_trace(go.Scatter(x=p_df["threshold"], y=p_df["net_profit"], mode="lines", line=dict(color="#0284C7", width=2.5), name="Net Profit"))
            fig_prof.add_vline(x=opt_th, line_dash="dash", line_color="#10B981", annotation_text=f"Optimum: {opt_th:.2f} (${max_p:,.0f})")
            fig_prof.update_layout(
                title="Expected Net Profit Across Thresholds",
                xaxis_title="Decision Threshold",
                yaxis_title="Net Gain ($)",
                height=300,
                template="plotly_white",
            )
            st.plotly_chart(fig_prof, use_container_width=True)

    with tab_board:
        st.markdown("### 🏆 Held-Out Test Set Model Comparison")
        st.dataframe(
            comparison_df.style.highlight_max(subset=["PR-AUC", "Recall", "ROC-AUC", "F1-Score"], color="#D1FAE5"),
            use_container_width=True,
        )

    render_footer()
