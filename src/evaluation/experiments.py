"""Master Research Experiment Runner (All 6 Experiments + 3D Projections + Figures)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

from src.config import FIGURES_DIR, MODELS_DIR, RANDOM_STATE, RESULTS_DIR, TEST_SIZE
from src.data.email_parser import build_enron_dataset, build_spamassassin_dataset
from src.evaluation.adversarial import evaluate_adversarial_robustness
from src.evaluation.projection_3d import compute_3d_projection
from src.explainability.xai_engine import compute_global_shap_summary
from src.features.feature_fusion import precompute_stateless_columns
from src.models.train_pipeline import (
    compute_classification_metrics,
    run_threshold_sweep,
    train_and_evaluate_suite,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _save_json(obj: Any, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _generate_publication_figures(
    comp_df: pd.DataFrame,
    adv_df: pd.DataFrame,
    shap_summary: dict[str, Any],
    threshold_data: dict[str, Any],
) -> None:
    """Save crisp, publication-ready charts into artifacts/figures/ for reports & slides."""
    sns.set_theme(style="whitegrid")

    # 1. Text-Only vs Multi-View F1 Comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=comp_df,
        x="model",
        y="f1",
        hue="mode_label",
        palette=["#64748b", "#2563eb"],
        ax=ax,
    )
    ax.set_title("Experiment 1 & 2: Text-Only Baseline vs Multi-View Fusion (F1-Score)", fontsize=13, weight="bold")
    ax.set_ylabel("F1-Score")
    ax.set_xlabel("Classical ML Model")
    ax.set_ylim(max(0.80, float(comp_df["f1"].min()) - 0.05), 1.005)
    ax.tick_params(axis="x", rotation=15)
    ax.legend(title="Feature Representation", loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ablation_text_vs_multiview.png", dpi=180)
    plt.close(fig)

    # 2. Global SHAP View-Level Contribution
    view_pct = shap_summary["view_importance_pct"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    views = list(view_pct.keys())
    vals = list(view_pct.values())
    colors = ["#2563eb", "#7c3aed", "#ea580c", "#059669"]
    bars = ax.barh(views, vals, color=colors[: len(views)])
    ax.invert_yaxis()
    ax.set_title("Experiment 3: Global SHAP Attribution by Email View (%)", fontsize=13, weight="bold")
    ax.set_xlabel("Share of Global |SHAP| Importance (%)")
    for b, v in zip(bars, vals):
        ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", weight="bold")
    ax.set_xlim(0, max(vals) + 12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "global_shap_view_importance.png", dpi=180)
    plt.close(fig)

    # 3. Adversarial Robustness Comparison
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(
        data=adv_df,
        x="attack_name",
        y="attack_recall",
        hue="model",
        palette="viridis",
        ax=ax,
    )
    ax.set_title("Experiment 4: Defensive Adversarial Robustness (Spam Recall Under Attack)", fontsize=13, weight="bold")
    ax.set_ylabel("Spam Recall Under Perturbation")
    ax.set_xlabel("Perturbation Type")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=18)
    ax.legend(title="Model", loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "adversarial_robustness.png", dpi=180)
    plt.close(fig)

    # 4. Threshold Optimization Trade-off
    sw = pd.DataFrame(threshold_data["sweep"])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(sw["threshold"], sw["precision"], marker="o", label="Precision", color="#2563eb")
    ax.plot(sw["threshold"], sw["recall"], marker="s", label="Spam Recall", color="#059669")
    ax.plot(sw["threshold"], sw["f1"], marker="^", label="F1-Score", color="#7c3aed")
    ax.plot(sw["threshold"], sw["fpr"], marker="x", linestyle="--", label="False Positive Rate (FPR)", color="#dc2626")
    ax.set_title("Experiment 6: Decision Threshold Optimization Trade-Off", fontsize=13, weight="bold")
    ax.set_xlabel("Decision Threshold (Spam Probability)")
    ax.set_ylabel("Metric Value")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "threshold_optimization.png", dpi=180)
    plt.close(fig)


def run_all_experiments(force_rebuild_data: bool = False) -> dict[str, Any]:
    """Execute the full end-to-end training, XAI, robustness, generalization, and 3D pipeline."""
    logger.info("=== STEP 1: Building Primary Multi-View Dataset (SpamAssassin) ===")
    df = build_spamassassin_dataset(force_rebuild=force_rebuild_data)
    y = df["label"].astype(int).values

    # Dataset exploratory summary (for dashboard & report)
    dataset_summary = {
        "primary_dataset": "Apache SpamAssassin Public Corpus (Full RFC-822 Emails)",
        "total_emails": int(len(df)),
        "spam_count": int((y == 1).sum()),
        "ham_count": int((y == 0).sum()),
        "spam_ratio": round(float(np.mean(y == 1)), 4),
        "subsets": {k: int(v) for k, v in df["subset"].value_counts().to_dict().items()},
        "html_email_pct": round(float(np.mean(df["html_tag_count"] > 0)) * 100, 2),
        "emails_with_urls_pct": round(float(np.mean(df["url_count_raw"] > 0)) * 100, 2),
        "emails_with_sender_pct": round(float(np.mean(df["sender_email"].str.len() > 0)) * 100, 2),
        "missing_subject_count": int((df["subject"].str.len() == 0).sum()),
    }

    # STRICT FEATURIZATION ORDERING: Stratified split BEFORE any vectorizer/scaler fitting!
    X_train, X_test, y_train, y_test = train_test_split(
        df,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    X_train = precompute_stateless_columns(X_train.reset_index(drop=True))
    X_test = precompute_stateless_columns(X_test.reset_index(drop=True))
    dataset_summary["train_size"] = int(len(X_train))
    dataset_summary["test_size"] = int(len(X_test))

    # Naive Majority Baseline (per ml-best-practices)
    majority_class = int(np.bincount(y_train).argmax())
    naive_prob = np.full(len(y_test), float(majority_class))
    dataset_summary["naive_majority_baseline"] = compute_classification_metrics(y_test, naive_prob)

    logger.info("=== STEP 2: Experiment 1 & 2 — Text-Only Baseline vs Full Multi-View (5 Models + 5-Fold CV) ===")
    text_models, text_records, text_curves, text_probs = train_and_evaluate_suite(
        X_train, y_train, X_test, y_test, mode="text_only", run_cv=True
    )
    mv_models, mv_records, mv_curves, mv_probs = train_and_evaluate_suite(
        X_train, y_train, X_test, y_test, mode="multiview", run_cv=True
    )

    all_records = text_records + mv_records
    comp_df = pd.DataFrame(all_records)
    comp_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    # Identify best multi-view model by F1-score
    best_mv_row = max(mv_records, key=lambda r: (r["f1"], r["roc_auc"]))
    best_model_name = best_mv_row["model"]
    logger.info("Best Multi-View Model: %s (F1=%.4f, ROC-AUC=%.4f, FPR=%.4f)",
                best_model_name, best_mv_row["f1"], best_mv_row["roc_auc"], best_mv_row["fpr"])

    # Save all 5 Multi-View models + Text-Only Logistic Regression & XGBoost (for live UI & robustness demo)
    for name, pipe in mv_models.items():
        safe = name.lower().replace(" ", "_")
        joblib.dump(pipe, MODELS_DIR / f"multiview_{safe}.joblib")
    for name in ["Logistic Regression", "Linear SVM", "XGBoost"]:
        safe = name.lower().replace(" ", "_")
        joblib.dump(text_models[name], MODELS_DIR / f"text_only_{safe}.joblib")

    logger.info("=== STEP 3: Experiment 3 — Global Explainable AI (SHAP) ===")
    shap_summary = compute_global_shap_summary(
        mv_models["Logistic Regression"],
        X_train,
        X_test,
    )
    _save_json(shap_summary, RESULTS_DIR / "global_shap.json")

    logger.info("=== STEP 4: Experiment 4 — Defensive Adversarial Robustness Testing ===")
    spam_test_df = X_test[y_test == 1].reset_index(drop=True)
    adv_models = {
        "Text-Only Logistic Regression": text_models["Logistic Regression"],
        "Multi-View Logistic Regression": mv_models["Logistic Regression"],
        "Text-Only XGBoost": text_models["XGBoost"],
        "Multi-View XGBoost": mv_models["XGBoost"],
        "Multi-View Linear SVM": mv_models["Linear SVM"],
    }
    adv_results = evaluate_adversarial_robustness(spam_test_df, adv_models, max_samples=250)
    adv_df = pd.DataFrame(adv_results)
    adv_df.to_csv(RESULTS_DIR / "adversarial_robustness.csv", index=False)

    logger.info("=== STEP 5: Experiment 5 — Cross-Dataset Generalization (SpamAssassin -> Enron-Spam) ===")
    enron_df = build_enron_dataset(max_samples=2500, force_rebuild=force_rebuild_data)
    cross_dataset_results = []
    if enron_df is not None and len(enron_df) > 0:
        enron_df = precompute_stateless_columns(enron_df)
        y_enron = enron_df["label"].astype(int).values
        dataset_summary["secondary_dataset"] = "Enron-Spam Public Benchmark"
        dataset_summary["secondary_size"] = int(len(enron_df))

        for mode_label, model_dict in [("Text-Only Baseline", text_models), ("Multi-View", mv_models)]:
            for mname, pipe in model_dict.items():
                probs_e = pipe.predict_proba(enron_df)[:, 1]
                m_e = compute_classification_metrics(y_enron, probs_e, threshold=0.5)
                cross_dataset_results.append({
                    "model": mname,
                    "mode_label": mode_label,
                    "train_dataset": "SpamAssassin",
                    "test_dataset": "Enron-Spam (Zero-Shot)",
                    **m_e,
                })
        pd.DataFrame(cross_dataset_results).to_csv(RESULTS_DIR / "cross_dataset.csv", index=False)

    logger.info("=== STEP 6: Experiment 6 — Threshold Optimization ===")
    best_probs = mv_probs[best_model_name]
    threshold_data = run_threshold_sweep(y_test, best_probs)
    threshold_data["model"] = best_model_name
    threshold_data["y_true"] = y_test.tolist()
    threshold_data["y_prob"] = [round(float(p), 5) for p in best_probs]
    _save_json(threshold_data, RESULTS_DIR / "threshold_optimization.json")

    logger.info("=== STEP 7: Dimension 5 — 3D Feature Space Projections (Text-Only vs Multi-View) ===")
    mv_X_test_mat = mv_models["Logistic Regression"].named_steps["features"].transform(X_test)
    txt_X_test_mat = text_models["Logistic Regression"].named_steps["features"].transform(X_test)

    proj_mv = compute_3d_projection(mv_X_test_mat, X_test, y_test, mv_probs["Logistic Regression"])
    proj_txt = compute_3d_projection(txt_X_test_mat, X_test, y_test, text_probs["Logistic Regression"])
    _save_json({"multiview": proj_mv, "text_only": proj_txt}, RESULTS_DIR / "projection_3d.json")

    # Save curves & overall summary
    summary_payload = {
        "dataset_summary": dataset_summary,
        "best_model_name": best_model_name,
        "best_model_metrics": best_mv_row,
        "model_comparison": all_records,
        "curves": {"text_only": text_curves, "multiview": mv_curves},
        "adversarial_results": adv_results,
        "cross_dataset_results": cross_dataset_results,
    }
    _save_json(summary_payload, RESULTS_DIR / "experiment_summary.json")

    logger.info("=== STEP 8: Generating Publication-Ready Figures ===")
    _generate_publication_figures(comp_df, adv_df, shap_summary, threshold_data)
    logger.info("All experiments, models, XAI summaries, and figures saved successfully!")
    return summary_payload


if __name__ == "__main__":
    run_all_experiments()
