"""Explainable Multi-View Spam Email Detection System — Professional Streamlit Dashboard."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable when running `streamlit run app/dashboard.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_components import (
    CUSTOM_CSS,
    DEMO_EMAIL_PRESETS,
    plot_3d_email_space,
    plot_confusion_matrix_heatmap,
    plot_lime_weights,
    plot_local_shap_chart,
    plot_multiview_radar,
    plot_probability_gauge,
)
from src.config import RESULTS_DIR
from src.evaluation.adversarial import ATTACK_DESCRIPTIONS
from src.models.predictor import AVAILABLE_MODELS, SpamThreatAnalyzer
from src.models.train_pipeline import compute_classification_metrics

st.set_page_config(
    page_title="EmailShield XAI | Multi-View Spam Threat Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_analyzer() -> SpamThreatAnalyzer:
    return SpamThreatAnalyzer()


@st.cache_data
def load_artifacts() -> dict:
    def _read_json(name: str):
        p = RESULTS_DIR / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    return {
        "summary": _read_json("experiment_summary.json"),
        "shap": _read_json("global_shap.json"),
        "threshold": _read_json("threshold_optimization.json"),
        "proj3d": _read_json("projection_3d.json"),
    }


analyzer = load_analyzer()
artifacts = load_artifacts()
summary = artifacts["summary"]

if not summary or not analyzer.mv_models:
    st.error(
        "Trained models or experiment artifacts were not found. "
        "Please run `python -m scripts.run_all` first."
    )
    st.stop()

ds_info = summary["dataset_summary"]
best_model = summary["best_model_name"]
best_m = summary["best_model_metrics"]

# ---------------- SIDEBAR CONTROLS (CONNECTED ACROSS ALL TABS) ----------------
with st.sidebar:
    st.markdown("## 🛡️ EmailShield XAI")
    st.caption("Explainable Multi-View Spam Threat Detection")
    st.divider()

    available_loaded = [m for m in AVAILABLE_MODELS if m in analyzer.mv_models]
    default_idx = available_loaded.index(best_model) if best_model in available_loaded else 0
    selected_model = st.selectbox(
        "Active Classical ML Model",
        available_loaded,
        index=default_idx,
        help="Applies live to the Email Analyzer and Model Inspector.",
    )

    if "threshold" not in st.session_state:
        rec_t = (
            artifacts["threshold"]["recommended_balanced_f1"]["threshold"]
            if artifacts["threshold"]
            else 0.50
        )
        st.session_state["threshold"] = float(rec_t)

    st.markdown("**Operating Mode Presets**")
    c_p1, c_p2, c_p3 = st.columns(3)
    if artifacts["threshold"]:
        if c_p1.button("Balanced", width="stretch"):
            st.session_state["threshold"] = float(
                artifacts["threshold"]["recommended_balanced_f1"]["threshold"]
            )
        if c_p2.button("Low FPR", width="stretch"):
            st.session_state["threshold"] = float(
                artifacts["threshold"]["recommended_low_fpr"]["threshold"]
            )
        if c_p3.button("Strict", width="stretch"):
            st.session_state["threshold"] = float(
                artifacts["threshold"]["recommended_high_recall"]["threshold"]
            )

    active_threshold = st.slider(
        "Decision Threshold (Spam Probability)",
        min_value=0.05,
        max_value=0.95,
        value=float(st.session_state["threshold"]),
        step=0.05,
        help="Synced live with the Email Threat Analyzer and Threshold Optimizer.",
    )
    st.session_state["threshold"] = active_threshold

    st.divider()
    st.markdown("### 📊 System Snapshot")
    st.metric("Primary Corpus", f"{ds_info['total_emails']:,} RFC-822 Emails")
    st.metric("Best Multi-View Model", best_model)
    st.metric("Best F1 / ROC-AUC", f"{best_m['f1']:.4f} / {best_m['roc_auc']:.4f}")
    st.metric("False Positive Rate", f"{best_m['fpr']*100:.2f}%")

    st.divider()
    st.caption(
        "**CSC-227(L) Programming for AI — Group 4 (Fall 2026)**\n\n"
        "Muhammad Umar Siddiqi · Muhammad Huzaifa Sohail · Muhammad Arbaz · "
        "Syed Hassnain Ali Shah · Ali Raza"
    )

# ---------------- HERO HEADER ----------------
st.markdown(
    f"""
    <div class="hero-banner">
        <p class="hero-title">🛡️ Explainable Multi-View Spam Email Threat Detection System</p>
        <p class="hero-sub">
            Advanced NLP (Subject/Body Word + Char N-Grams) &nbsp;•&nbsp;
            4-View Email Forensics (Text, Sender, URL, Structure) &nbsp;•&nbsp;
            SHAP + LIME Explainability &nbsp;•&nbsp;
            Adversarial Robustness &nbsp;•&nbsp;
            3D Intelligence Explorer
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------- NAVIGATION TABS ----------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🔍 Live Email Analyzer (XAI Demo)",
    "📊 Model Benchmark & Ablation",
    "🧠 Global Explainable AI (SHAP)",
    "🛡️ Adversarial Robustness Lab",
    "🌐 3D Email Intelligence Explorer",
    "🎯 Cross-Dataset & Threshold Optimizer",
])

# ==============================================================================
# TAB 1: LIVE MULTI-VIEW EMAIL THREAT ANALYZER (CONNECTED TO ALL 4 VIEWS + XAI)
# ==============================================================================
with tab1:
    st.subheader("Interactive Multi-View Email Scanner & Real-Time XAI")
    st.caption(
        "Test any email using a realistic preset, custom form fields, or a real `.eml` upload. "
        "Every prediction is explained across all 4 email views with live local SHAP and LIME."
    )

    input_mode = st.radio(
        "Input Method",
        ["Preset / Custom Email Form", "Upload Raw .eml File"],
        horizontal=True,
    )

    raw_eml_bytes = None
    sender_val = ""
    reply_to_val = ""
    subject_val = ""
    body_val = ""
    html_val = ""
    has_unsub = 0
    miss_msgid = 0

    if input_mode == "Preset / Custom Email Form":
        preset_choice = st.selectbox(
            "Load Demo Email Preset (Editable below)",
            list(DEMO_EMAIL_PRESETS.keys()),
        )
        preset = DEMO_EMAIL_PRESETS[preset_choice]

        c1, c2 = st.columns(2)
        sender_val = c1.text_input("From (Sender Header)", value=preset["sender_raw"])
        reply_to_val = c2.text_input("Reply-To Header (optional)", value=preset["reply_to_raw"])
        subject_val = st.text_input("Email Subject", value=preset["subject"])

        b1, b2 = st.columns([3, 2])
        body_val = b1.text_area("Email Plain-Text Body", value=preset["body_text"], height=175)
        html_val = b2.text_area(
            "Raw HTML Body (optional — tests Structural & Anchor Forensics)",
            value=preset["body_html"],
            height=175,
        )

        f1, f2, f3, f4 = st.columns(4)
        has_unsub = 1 if f1.checkbox("Has List-Unsubscribe Header", value=bool(preset["has_list_unsubscribe"])) else 0
        miss_msgid = 1 if f2.checkbox("Missing Message-ID Header", value=bool(preset["missing_message_id"])) else 0
        run_shap = f3.checkbox("Compute Local SHAP", value=True)
        run_lime = f4.checkbox("Compute Local LIME Words", value=True)
    else:
        uploaded = st.file_uploader("Upload a raw RFC-822 `.eml` file", type=["eml", "txt"])
        if uploaded is not None:
            raw_eml_bytes = uploaded.read()
        run_shap = st.checkbox("Compute Local SHAP", value=True, key="eml_shap")
        run_lime = st.checkbox("Compute Local LIME Words", value=True, key="eml_lime")

    analyze_btn = st.button("🚀 Analyze Email Threat", type="primary", width="stretch")

    if analyze_btn or "last_analysis" not in st.session_state:
        if input_mode == "Upload Raw .eml File" and raw_eml_bytes is None and "last_analysis" not in st.session_state:
            st.info("Upload an `.eml` file above or switch to the Preset / Custom form.")
        else:
            with st.spinner("Running 4-View Feature Extraction, Classical ML Prediction, SHAP & LIME..."):
                rec = analyzer.parse_input(
                    raw_eml_bytes=raw_eml_bytes,
                    subject=subject_val,
                    body_text=body_val,
                    body_html=html_val,
                    sender_raw=sender_val,
                    reply_to_raw=reply_to_val,
                    has_list_unsubscribe=has_unsub,
                    missing_message_id=miss_msgid,
                )
                st.session_state["last_analysis"] = analyzer.analyze_email(
                    rec,
                    model_name=selected_model,
                    threshold=active_threshold,
                    include_shap=run_shap,
                    include_lime=run_lime,
                )
                st.session_state["last_record"] = rec

    res = st.session_state.get("last_analysis")
    if res:
        verdict = res["verdict"]
        prob = res["spam_probability"]
        css_cls = "verdict-spam" if verdict == "SPAM" else "verdict-ham"
        icon = "🚨" if verdict == "SPAM" else "✅"
        verdict_title = "SPAM THREAT DETECTED" if verdict == "SPAM" else "LEGITIMATE EMAIL (HAM)"

        v_left, v_right = st.columns([2.2, 1.1])
        with v_left:
            st.markdown(
                f"""
                <div class="{css_cls}">
                    <h2 style="margin:0;">{icon} {verdict_title}</h2>
                    <p style="margin:0.4rem 0 0 0;font-size:1.05rem;">
                        Risk Level: <b>{res['risk_level']}</b> &nbsp;|&nbsp;
                        Active Model: <b>{res['model_used']}</b> &nbsp;|&nbsp;
                        Threshold: <b>{res['threshold']:.2f}</b> &nbsp;|&nbsp;
                        Latency: <b>{res['latency_ms']:.2f} ms</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("#### 💡 Why was this decision made? (Plain-English XAI Summary)")
            for reason in res["plain_english_reasons"]:
                st.markdown(f"- {reason}")

            # 5-Model Consensus + Text-Only Comparison strip
            st.markdown("#### 🤝 Multi-View Model Consensus vs Text-Only Baseline")
            cons_cols = st.columns(len(res["all_model_probabilities"]) + (1 if res["text_only_probability"] is not None else 0))
            for idx_m, (mname, mprob) in enumerate(res["all_model_probabilities"].items()):
                short_name = mname.replace("Multinomial ", "").replace("Regression", "Reg")
                cons_cols[idx_m].metric(
                    short_name,
                    f"{mprob*100:.1f}%",
                    "SPAM" if mprob >= active_threshold else "HAM",
                    delta_color="inverse" if mprob >= active_threshold else "normal",
                )
            if res["text_only_probability"] is not None:
                tp = res["text_only_probability"]
                cons_cols[-1].metric(
                    "Text-Only Baseline",
                    f"{tp*100:.1f}%",
                    f"Δ {(prob - tp)*100:+.1f}% vs MV",
                )

        with v_right:
            st.plotly_chart(plot_probability_gauge(prob, res["threshold"]), width="stretch")

        st.divider()
        st.markdown("### 🔎 Dimension 2: Multi-View Evidence Breakdown (4 Email Views)")
        diag = res["diagnostics"]
        mv_left, mv_right = st.columns([1.15, 2.0])
        with mv_left:
            st.plotly_chart(plot_multiview_radar(diag["view_scores"]), width="stretch")
        with mv_right:
            vc1, vc2 = st.columns(2)
            view_items = list(diag["view_scores"].items())
            for i, (vname, vscore) in enumerate(view_items):
                col_box = vc1 if i % 2 == 0 else vc2
                badge_color = "#ef4444" if vscore >= 45 else ("#f59e0b" if vscore >= 20 else "#10b981")
                signals_html = "".join(f"<li style='margin-bottom:4px;'>{s}</li>" for s in diag["view_signals"][vname])
                col_box.markdown(
                    f"""
                    <div class="view-card" style="margin-bottom:0.8rem;">
                        <h4>{vname} <span class="pill-badge" style="background:{badge_color};color:white;float:right;">Risk {vscore:.0f}/100</span></h4>
                        <ul style="padding-left:1.15rem;margin:0.4rem 0 0 0;font-size:0.86rem;color:#cbd5e1;">
                            {signals_html}
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.divider()
        st.markdown("### 🧠 Dimension 3: Local Explainable AI (SHAP + LIME)")
        xai_col1, xai_col2 = st.columns(2)
        with xai_col1:
            if res["local_shap"]:
                st.plotly_chart(
                    plot_local_shap_chart(res["local_shap"]["top_contributions"]),
                    width="stretch",
                )
                with st.expander("View Net SHAP Contribution by Email View"):
                    vn = res["local_shap"]["view_net_shap"]
                    st.dataframe(
                        pd.DataFrame(
                            [{"Email View": k, "Net SHAP Log-Odds": v} for k, v in vn.items()]
                        ),
                        width="stretch",
                        hide_index=True,
                    )
            else:
                st.info("Enable 'Compute Local SHAP' above to view feature-level SHAP attributions.")

        with xai_col2:
            if res["local_lime"]:
                st.plotly_chart(
                    plot_lime_weights(res["local_lime"]["word_weights"]),
                    width="stretch",
                )
                st.markdown("**LIME Color-Coded Email Text** *(Red = Pushes toward Spam · Green = Pushes toward Ham)*")
                st.markdown(
                    f"<div class='lime-box'>{res['local_lime']['highlighted_html']}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.info("Enable 'Compute Local LIME Words' above to view highlighted word attributions.")

# ==============================================================================
# TAB 2: MODEL BENCHMARK & ABLATION (EXPERIMENTS 1 & 2)
# ==============================================================================
with tab2:
    st.subheader("Experiments 1 & 2: Text-Only Baseline vs Multi-View Classical ML Benchmark")
    comp_df = pd.DataFrame(summary["model_comparison"])
    mv_only = comp_df[comp_df["mode"] == "multiview"]
    txt_only = comp_df[comp_df["mode"] == "text_only"]

    avg_f1_gain = (mv_only["f1"].mean() - txt_only["f1"].mean()) * 100
    avg_fpr_drop = (txt_only["fpr"].mean() - mv_only["fpr"].mean()) * 100
    avg_hh_drop = (txt_only["hard_ham_fpr"].mean() - mv_only["hard_ham_fpr"].mean()) * 100

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Multi-View F1", f"{best_m['f1']:.4f}", f"95% CI [{best_m['f1_ci95_low']:.3f}, {best_m['f1_ci95_high']:.3f}]")
    k2.metric("Best Multi-View ROC-AUC", f"{best_m['roc_auc']:.4f}", f"PR-AUC {best_m['pr_auc']:.4f}")
    k3.metric("Avg F1 Gain (Multi-View vs Text)", f"{avg_f1_gain:+.2f} pts", "Across 5 Classical Models")
    k4.metric("Hard-Ham False Alarm Reduction", f"{avg_hh_drop:+.2f} pts", f"Overall FPR drop: {avg_fpr_drop:+.2f} pts")

    metric_pick = st.selectbox(
        "Select Metric to Compare (Text-Only vs Multi-View)",
        ["f1", "roc_auc", "pr_auc", "precision", "recall", "fpr", "hard_ham_fpr"],
        format_func=lambda m: {
            "f1": "F1-Score (Higher is Better)",
            "roc_auc": "ROC-AUC (Higher is Better)",
            "pr_auc": "PR-AUC (Higher is Better)",
            "precision": "Precision (Higher is Better)",
            "recall": "Spam Recall (Higher is Better)",
            "fpr": "False Positive Rate — FPR (Lower is Better)",
            "hard_ham_fpr": "Hard-Ham Newsletter FPR (Lower is Better)",
        }[m],
    )

    fig_ab = px.bar(
        comp_df,
        x="model",
        y=metric_pick,
        color="mode_label",
        barmode="group",
        text_auto=".4f",
        color_discrete_sequence=["#64748b", "#3b82f6"],
        title=f"Ablation Comparison: {metric_pick.upper()} — Text-Only Baseline vs Multi-View Fusion",
    )
    fig_ab.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
        font=dict(color="#e2e8f0"),
        height=410,
    )
    st.plotly_chart(fig_ab, width="stretch")

    # ROC & PR Curves + Confusion Matrix
    c_roc, c_pr, c_cm = st.columns([1.2, 1.2, 1.0])
    mv_curves = summary["curves"]["multiview"]

    fig_roc = go.Figure()
    for mname, cv in mv_curves.items():
        fig_roc.add_trace(go.Scatter(x=cv["roc_fpr"], y=cv["roc_tpr"], mode="lines", name=mname))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#64748b"), name="Random"))
    fig_roc.update_layout(
        title="Multi-View ROC Curves",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=350,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
        font=dict(color="#e2e8f0"),
    )
    c_roc.plotly_chart(fig_roc, width="stretch")

    fig_pr = go.Figure()
    for mname, cv in mv_curves.items():
        fig_pr.add_trace(go.Scatter(x=cv["pr_recall"], y=cv["pr_precision"], mode="lines", name=mname))
    fig_pr.update_layout(
        title="Multi-View Precision-Recall Curves",
        xaxis_title="Recall",
        yaxis_title="Precision",
        height=350,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
        font=dict(color="#e2e8f0"),
    )
    c_pr.plotly_chart(fig_pr, width="stretch")

    sel_row = mv_only[mv_only["model"] == selected_model].iloc[0]
    c_cm.plotly_chart(
        plot_confusion_matrix_heatmap(
            int(sel_row["tn"]),
            int(sel_row["fp"]),
            int(sel_row["fn"]),
            int(sel_row["tp"]),
            title=f"Confusion Matrix: {selected_model}",
        ),
        width="stretch",
    )

    st.markdown("#### 📋 Complete Scientific Evaluation Table (with 5-Fold CV & 95% Bootstrap CI)")
    display_cols = [
        "model", "mode_label", "accuracy", "precision", "recall", "f1",
        "f1_ci95_low", "f1_ci95_high", "roc_auc", "pr_auc", "fpr",
        "hard_ham_fpr", "cv5_f1_mean", "cv5_f1_std", "train_time_s", "infer_ms_per_email",
    ]
    st.dataframe(comp_df[display_cols], width="stretch", hide_index=True)

# ==============================================================================
# TAB 3: GLOBAL EXPLAINABLE AI (SHAP) (EXPERIMENT 3)
# ==============================================================================
with tab3:
    st.subheader("Experiment 3: Global Explainable AI (SHAP) Across All 4 Email Views")
    shap_data = artifacts["shap"]
    if shap_data:
        g1, g2 = st.columns([1.0, 1.4])
        with g1:
            vp = shap_data["view_importance_pct"]
            fig_pie = px.pie(
                names=list(vp.keys()),
                values=list(vp.values()),
                hole=0.45,
                title="Global |SHAP| Attribution Share by Email View",
                color_discrete_sequence=["#3b82f6", "#8b5cf6", "#f97316", "#10b981"],
            )
            fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0"), height=380)
            st.plotly_chart(fig_pie, width="stretch")

            sp = shap_data["sub_source_importance_pct"]
            st.dataframe(
                pd.DataFrame([{"Feature Source": k, "Global SHAP Share (%)": v} for k, v in sp.items()]),
                width="stretch",
                hide_index=True,
            )

        with g2:
            top_eng = pd.DataFrame(shap_data["top_engineered_features"]).iloc[::-1]
            fig_eng = px.bar(
                top_eng,
                x="mean_abs_shap",
                y="feature",
                color="view",
                orientation="h",
                hover_data=["coef_direction", "coef_weight"],
                title="Top 20 Engineered Multi-View Features (Mean |SHAP|)",
                color_discrete_map={
                    "Text / NLP View": "#3b82f6",
                    "Sender View": "#8b5cf6",
                    "URL View": "#f97316",
                    "Structural View": "#10b981",
                },
            )
            fig_eng.update_layout(
                height=540,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.45)",
                font=dict(color="#e2e8f0"),
                xaxis_title="Mean |SHAP| Value",
                yaxis_title="",
            )
            st.plotly_chart(fig_eng, width="stretch")

        st.divider()
        st.markdown("#### 🔤 Top Discriminative NLP Tokens (Subject & Body N-Grams)")
        t1, t2 = st.columns(2)
        with t1:
            st.markdown("**Top Spam-Driving Tokens**")
            st.dataframe(
                pd.DataFrame(shap_data["top_nlp_spam_tokens"])[["feature", "view", "mean_abs_shap", "coef_weight"]],
                width="stretch",
                hide_index=True,
            )
        with t2:
            st.markdown("**Top Legitimate (Ham)-Driving Tokens**")
            st.dataframe(
                pd.DataFrame(shap_data["top_nlp_ham_tokens"])[["feature", "view", "mean_abs_shap", "coef_weight"]],
                width="stretch",
                hide_index=True,
            )

# ==============================================================================
# TAB 4: ADVERSARIAL ROBUSTNESS LAB (EXPERIMENT 4 + LIVE INTERACTIVE SIMULATOR)
# ==============================================================================
with tab4:
    st.subheader("Experiment 4: Defensive Adversarial Robustness Analysis")
    st.caption(
        "Controlled defensive stress testing: Does combining Text + Character N-Grams + Sender + URL + Structural "
        "views keep the detector reliable when spam wording is paraphrased or obfuscated?"
    )

    adv_df = pd.DataFrame(summary["adversarial_results"])
    fig_adv = px.bar(
        adv_df,
        x="attack_name",
        y="attack_recall",
        color="model",
        barmode="group",
        text_auto=".3f",
        title="Spam Detection Recall Under 5 Defensive Perturbation Attacks (Higher is More Robust)",
    )
    fig_adv.update_layout(
        yaxis=dict(range=[0, 1.08], title="Spam Recall Under Attack"),
        xaxis_title="Perturbation Strategy",
        height=420,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
        font=dict(color="#e2e8f0"),
    )
    st.plotly_chart(fig_adv, width="stretch")

    with st.expander("View Detailed Adversarial Benchmark Table (Clean Recall, Under-Attack Recall, Evasion Rate ASR)"):
        st.dataframe(adv_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown("### 🧪 Live Interactive Defensive Stress-Test Simulator")
    st.caption("Pick a spam email and apply any wording perturbation live to watch Text-Only vs Multi-View react!")

    sim_c1, sim_c2 = st.columns([1.4, 1.6])
    sim_preset_name = sim_c1.selectbox(
        "Choose Base Email to Stress-Test",
        [
            "Prize / Lottery Promotional Spam",
            "Phishing Bank Alert (High Multi-View Risk)",
            "Use Last Analyzed Email from Tab 1",
        ],
    )
    attack_choice = sim_c2.selectbox(
        "Select Perturbation Attack",
        list(ATTACK_DESCRIPTIONS.keys()),
        format_func=lambda k: f"{ATTACK_DESCRIPTIONS[k]['name']} — {ATTACK_DESCRIPTIONS[k]['description']}",
    )

    if st.button("⚡ Run Live Adversarial Stress Test", type="primary"):
        if sim_preset_name == "Use Last Analyzed Email from Tab 1" and "last_record" in st.session_state:
            base_rec = st.session_state["last_record"]
        else:
            p = DEMO_EMAIL_PRESETS[sim_preset_name]
            base_rec = analyzer.parse_input(
                subject=p["subject"],
                body_text=p["body_text"],
                body_html=p["body_html"],
                sender_raw=p["sender_raw"],
                reply_to_raw=p["reply_to_raw"],
                has_list_unsubscribe=p["has_list_unsubscribe"],
                missing_message_id=p["missing_message_id"],
            )

        stress = analyzer.run_live_adversarial_stress_test(
            base_rec, attack_choice, threshold=active_threshold
        )
        st.session_state["last_stress"] = stress

    stress = st.session_state.get("last_stress")
    if stress:
        sc1, sc2 = st.columns(2)
        with sc1:
            t_res = stress["text_only"]
            st.markdown("#### 📄 Text-Only Baseline Model")
            st.metric(
                "Spam Probability (Original → Perturbed)",
                f"{t_res['perturbed_prob']*100:.1f}%",
                f"{(t_res['perturbed_prob'] - t_res['original_prob'])*100:+.1f}% shift",
            )
            if t_res["evaded"]:
                st.error("⚠️ EVADED! Wording change fooled the Text-Only model into marking Spam as HAM.")
            else:
                st.info(f"Verdict: {t_res['original_verdict']} → {t_res['perturbed_verdict']}")

        with sc2:
            m_res = stress["multiview"]
            st.markdown("#### 🛡️ Multi-View Model (NLP + Char + Sender + URL + Structure)")
            st.metric(
                "Spam Probability (Original → Perturbed)",
                f"{m_res['perturbed_prob']*100:.1f}%",
                f"{(m_res['perturbed_prob'] - m_res['original_prob'])*100:+.1f}% shift",
            )
            if not m_res["evaded"] and m_res["perturbed_verdict"] == "SPAM":
                st.success("✅ DEFENDED! Multi-view metadata, URL, structural, and character signals still caught the threat!")
            elif m_res["evaded"]:
                st.warning("Multi-View model was also affected by this perturbation.")
            else:
                st.info(f"Verdict: {m_res['original_verdict']} → {m_res['perturbed_verdict']}")

        txt_l, txt_r = st.columns(2)
        txt_l.text_area("Original Email Text", f"Subject: {stress['original_subject']}\n\n{stress['original_body']}", height=160)
        txt_r.text_area("Perturbed Email Text", f"Subject: {stress['perturbed_subject']}\n\n{stress['perturbed_body']}", height=160)

# ==============================================================================
# TAB 5: 3D EMAIL INTELLIGENCE EXPLORER (DIMENSION 5)
# ==============================================================================
with tab5:
    st.subheader("Dimension 5: Interactive 3D Email Feature Space & Error Explorer")
    proj3d = artifacts["proj3d"]
    if proj3d:
        p1, p2 = st.columns(2)
        rep_choice = p1.radio(
            "Feature Representation Space",
            ["multiview", "text_only"],
            format_func=lambda x: "Multi-View Feature Space (4 Views + NLP)" if x == "multiview" else "Text-Only Baseline Space",
            horizontal=True,
        )
        color_choice = p2.selectbox(
            "Color 3D Clusters By",
            ["outcome", "subset", "spam_probability"],
            format_func=lambda x: {
                "outcome": "Classification Outcome (TP / TN / FP / FN)",
                "subset": "Corpus Subset (Easy Ham / Hard Ham / Spam)",
                "spam_probability": "Predicted Spam Probability",
            }[x],
        )

        pdata = proj3d[rep_choice]
        var = pdata["explained_variance_ratio"]
        st.caption(
            f"3D TruncatedSVD + PCA projection of {len(pdata['points'])} held-out test emails "
            f"(3D PCA Variance Captured: PC1={var[0]*100:.1f}%, PC2={var[1]*100:.1f}%, PC3={var[2]*100:.1f}%). "
            "Drag to rotate, scroll to zoom, and hover over any email dot to inspect its metadata!"
        )
        st.plotly_chart(
            plot_3d_email_space(
                pdata["points"],
                color_by=color_choice,
                title=f"3D Email Intelligence Map ({'Multi-View' if rep_choice == 'multiview' else 'Text-Only'})",
            ),
            width="stretch",
        )

        # Inspect misclassified edge cases
        pts_df = pd.DataFrame(pdata["points"])
        errors_df = pts_df[pts_df["outcome"].str.startswith("False")][
            ["outcome", "subset", "subject", "sender_domain", "url_count", "has_html", "spam_probability"]
        ]
        st.markdown(f"#### 🔎 Error Analysis: Overlapping / Misclassified Emails ({len(errors_df)} cases)")
        if len(errors_df) > 0:
            st.dataframe(errors_df, width="stretch", hide_index=True)
        else:
            st.success("Zero misclassifications on this test split!")

# ==============================================================================
# TAB 6: CROSS-DATASET GENERALIZATION & THRESHOLD OPTIMIZER (EXP 5 & 6)
# ==============================================================================
with tab6:
    st.subheader("Experiment 5: Cross-Dataset Generalization (SpamAssassin → Enron-Spam Zero-Shot)")
    cross_res = summary.get("cross_dataset_results", [])
    if cross_res:
        cdf = pd.DataFrame(cross_res)
        fig_cross = px.bar(
            cdf,
            x="model",
            y="roc_auc",
            color="mode_label",
            barmode="group",
            text_auto=".3f",
            color_discrete_sequence=["#64748b", "#10b981"],
            title="Zero-Shot Generalization ROC-AUC on Unseen Enron-Spam Corporate Emails",
        )
        fig_cross.update_layout(
            height=380,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.45)",
            font=dict(color="#e2e8f0"),
            yaxis=dict(range=[0.5, 1.02]),
        )
        st.plotly_chart(fig_cross, width="stretch")
        with st.expander("View Complete Cross-Dataset Generalization Metrics Table"):
            st.dataframe(
                cdf[["model", "mode_label", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "fpr"]],
                width="stretch",
                hide_index=True,
            )
    else:
        st.info("Cross-dataset results not available.")

    st.divider()
    st.subheader("Experiment 6: Interactive Decision Threshold Optimizer")
    th_data = artifacts["threshold"]
    if th_data:
        sw_df = pd.DataFrame(th_data["sweep"])
        y_true_arr = np.array(th_data["y_true"])
        y_prob_arr = np.array(th_data["y_prob"])
        live_m = compute_classification_metrics(y_true_arr, y_prob_arr, threshold=active_threshold)

        st.caption(
            f"Adjust the **Decision Threshold** slider in the left sidebar (currently **{active_threshold:.2f}**) "
            f"to optimize the trade-off between **Missed Spam** and **False Alarms** for **{th_data['model']}**."
        )

        tm1, tm2, tm3, tm4, tm5 = st.columns(5)
        tm1.metric("Active Threshold", f"{active_threshold:.2f}")
        tm2.metric("Precision", f"{live_m['precision']:.4f}")
        tm3.metric("Spam Recall", f"{live_m['recall']:.4f}")
        tm4.metric("F1-Score", f"{live_m['f1']:.4f}")
        tm5.metric("False Positive Rate", f"{live_m['fpr']*100:.2f}%", f"{live_m['fp']} false alarms")

        tl, tr = st.columns([1.6, 1.0])
        with tl:
            fig_th = go.Figure()
            fig_th.add_trace(go.Scatter(x=sw_df["threshold"], y=sw_df["precision"], mode="lines+markers", name="Precision", line=dict(color="#3b82f6")))
            fig_th.add_trace(go.Scatter(x=sw_df["threshold"], y=sw_df["recall"], mode="lines+markers", name="Spam Recall", line=dict(color="#10b981")))
            fig_th.add_trace(go.Scatter(x=sw_df["threshold"], y=sw_df["f1"], mode="lines+markers", name="F1-Score", line=dict(color="#a855f7")))
            fig_th.add_trace(go.Scatter(x=sw_df["threshold"], y=sw_df["fpr"], mode="lines+markers", name="False Positive Rate", line=dict(color="#ef4444", dash="dash")))
            fig_th.add_vline(x=active_threshold, line_color="#f59e0b", line_width=2.5, annotation_text=f"Active ({active_threshold:.2f})")
            fig_th.update_layout(
                title=f"Threshold Trade-Off Curve ({th_data['model']})",
                xaxis_title="Decision Threshold",
                yaxis_title="Score",
                height=360,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.45)",
                font=dict(color="#e2e8f0"),
            )
            st.plotly_chart(fig_th, width="stretch")

        with tr:
            st.plotly_chart(
                plot_confusion_matrix_heatmap(
                    live_m["tn"], live_m["fp"], live_m["fn"], live_m["tp"],
                    title=f"Live Confusion Matrix @ t={active_threshold:.2f}",
                ),
                width="stretch",
            )

        r1, r2, r3 = st.columns(3)
        b_f1 = th_data["recommended_balanced_f1"]
        b_fpr = th_data["recommended_low_fpr"]
        b_rec = th_data["recommended_high_recall"]
        r1.success(f"**Balanced F1 Mode**: t = {b_f1['threshold']:.2f} | F1={b_f1['f1']:.4f} | FPR={b_f1['fpr']*100:.2f}%")
        r2.info(f"**Enterprise Low-FPR Mode**: t = {b_fpr['threshold']:.2f} | Recall={b_fpr['recall']:.4f} | FPR={b_fpr['fpr']*100:.2f}%")
        r3.warning(f"**Strict High-Recall Mode**: t = {b_rec['threshold']:.2f} | Recall={b_rec['recall']:.4f} | FPR={b_rec['fpr']*100:.2f}%")
