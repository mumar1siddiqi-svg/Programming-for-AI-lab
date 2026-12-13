"""Classical ML Model Definitions, Evaluation Metrics, CV, and Bootstrap Confidence Intervals."""
from __future__ import annotations

import logging
import time
from typing import Any, Literal

logger = logging.getLogger(__name__)

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from src.config import RANDOM_STATE
from src.features.feature_fusion import MultiViewFeatureFusion


def build_model_registry(mode: Literal["text_only", "multiview"] = "multiview") -> dict[str, Pipeline]:
    """Construct all 5 Classical ML pipelines with strict inside-pipeline feature fitting."""
    return {
        "Multinomial Naive Bayes": Pipeline([
            ("features", MultiViewFeatureFusion(mode=mode, non_negative=True)),
            ("clf", MultinomialNB(alpha=0.2)),
        ]),
        "Logistic Regression": Pipeline([
            ("features", MultiViewFeatureFusion(mode=mode, non_negative=False)),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]),
        "Linear SVM": Pipeline([
            ("features", MultiViewFeatureFusion(mode=mode, non_negative=False)),
            (
                "clf",
                CalibratedClassifierCV(
                    LinearSVC(
                        C=0.5,
                        class_weight="balanced",
                        max_iter=3000,
                        random_state=RANDOM_STATE,
                    ),
                    cv=3,
                ),
            ),
        ]),
        "Random Forest": Pipeline([
            ("features", MultiViewFeatureFusion(mode=mode, non_negative=False)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=35,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]),
        "XGBoost": Pipeline([
            ("features", MultiViewFeatureFusion(mode=mode, non_negative=False)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=160,
                    max_depth=6,
                    learning_rate=0.10,
                    subsample=0.85,
                    colsample_bytree=0.5,
                    tree_method="hist",
                    eval_metric="logloss",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute comprehensive research metrics including PR-AUC, ROC-AUC, and FPR."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        roc_auc = 0.0
    try:
        pr_auc = float(average_precision_score(y_true, y_prob))
    except ValueError:
        pr_auc = 0.0

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "fpr": round(float(fpr), 4),
        "fnr": round(float(fnr), 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 400,
    threshold: float = 0.5,
    random_state: int = RANDOM_STATE,
) -> dict[str, tuple[float, float]]:
    """Calculate 95% bootstrapped confidence intervals for F1-score and ROC-AUC."""
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    f1_scores = []
    roc_scores = []
    y_pred = (y_prob >= threshold).astype(int)

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        f1_scores.append(f1_score(yt, y_pred[idx], zero_division=0))
        roc_scores.append(roc_auc_score(yt, y_prob[idx]))

    return {
        "f1_ci95": (
            round(float(np.percentile(f1_scores, 2.5)), 4),
            round(float(np.percentile(f1_scores, 97.5)), 4),
        ),
        "roc_auc_ci95": (
            round(float(np.percentile(roc_scores, 2.5)), 4),
            round(float(np.percentile(roc_scores, 97.5)), 4),
        ),
    }


def compute_curves(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, list[float]]:
    """Compute downsampled ROC and Precision-Recall curve coordinates for interactive plotting."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)

    def _downsample(arr_x: np.ndarray, arr_y: np.ndarray, max_pts: int = 120):
        if len(arr_x) <= max_pts:
            return [round(float(v), 4) for v in arr_x], [round(float(v), 4) for v in arr_y]
        idx = np.linspace(0, len(arr_x) - 1, max_pts, dtype=int)
        return [round(float(arr_x[i]), 4) for i in idx], [round(float(arr_y[i]), 4) for i in idx]

    roc_x, roc_y = _downsample(fpr, tpr)
    pr_x, pr_y = _downsample(rec, prec)
    return {
        "roc_fpr": roc_x,
        "roc_tpr": roc_y,
        "pr_recall": pr_x,
        "pr_precision": pr_y,
    }


def run_threshold_sweep(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    """Evaluate operating thresholds from 0.05 to 0.95 to optimize missed spam vs false alarms."""
    sweep = []
    for t in np.round(np.arange(0.05, 0.96, 0.05), 2):
        m = compute_classification_metrics(y_true, y_prob, threshold=float(t))
        m["threshold"] = float(t)
        sweep.append(m)

    best_f1 = max(sweep, key=lambda r: r["f1"])
    low_fpr_candidates = [r for r in sweep if r["fpr"] <= 0.01]
    best_low_fpr = (
        max(low_fpr_candidates, key=lambda r: r["recall"])
        if low_fpr_candidates
        else min(sweep, key=lambda r: r["fpr"])
    )
    high_recall_candidates = [r for r in sweep if r["recall"] >= 0.98]
    best_high_recall = (
        min(high_recall_candidates, key=lambda r: r["fpr"])
        if high_recall_candidates
        else max(sweep, key=lambda r: r["recall"])
    )

    return {
        "sweep": sweep,
        "recommended_balanced_f1": best_f1,
        "recommended_low_fpr": best_low_fpr,
        "recommended_high_recall": best_high_recall,
    }


def train_and_evaluate_suite(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    mode: Literal["text_only", "multiview"] = "multiview",
    run_cv: bool = True,
) -> tuple[dict[str, Pipeline], list[dict[str, Any]], dict[str, dict], dict[str, np.ndarray]]:
    """Train all 5 models for a given feature mode with optional 5-fold CV and slice analysis."""
    registry = build_model_registry(mode=mode)
    trained: dict[str, Pipeline] = {}
    records: list[dict[str, Any]] = []
    curves: dict[str, dict] = {}
    test_probs: dict[str, np.ndarray] = {}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    hard_ham_mask = (X_test["subset"].values == "hard_ham") if "subset" in X_test.columns else None

    for name, pipe in registry.items():
        logger.info("[%s] Evaluating %s ...", mode, name)
        cv_f1_mean = None
        cv_f1_std = None
        cv_roc_mean = None
        if run_cv:
            cv_res = cross_validate(
                pipe,
                X_train,
                y_train,
                cv=cv,
                scoring=["f1", "roc_auc"],
                n_jobs=1,
            )
            cv_f1_mean = round(float(np.mean(cv_res["test_f1"])), 4)
            cv_f1_std = round(float(np.std(cv_res["test_f1"])), 4)
            cv_roc_mean = round(float(np.mean(cv_res["test_roc_auc"])), 4)

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_time_s = round(time.perf_counter() - t0, 3)

        t1 = time.perf_counter()
        y_prob = pipe.predict_proba(X_test)[:, 1]
        infer_ms = round(((time.perf_counter() - t1) / len(X_test)) * 1000.0, 4)

        metrics = compute_classification_metrics(y_test, y_prob, threshold=0.5)
        ci = bootstrap_confidence_intervals(y_test, y_prob)

        # Slice analysis: False Positive Rate specifically on Hard Ham (HTML newsletters / tricky legitimate emails)
        hard_ham_fpr = None
        if hard_ham_mask is not None and np.sum(hard_ham_mask) > 0:
            hh_preds = (y_prob[hard_ham_mask] >= 0.5).astype(int)
            hard_ham_fpr = round(float(np.mean(hh_preds == 1)), 4)

        row = {
            "model": name,
            "mode": mode,
            "mode_label": "Multi-View (4 Views + Char/Word NLP)" if mode == "multiview" else "Text-Only Baseline",
            **metrics,
            "f1_ci95_low": ci["f1_ci95"][0],
            "f1_ci95_high": ci["f1_ci95"][1],
            "roc_auc_ci95_low": ci["roc_auc_ci95"][0],
            "roc_auc_ci95_high": ci["roc_auc_ci95"][1],
            "cv5_f1_mean": cv_f1_mean,
            "cv5_f1_std": cv_f1_std,
            "cv5_roc_auc_mean": cv_roc_mean,
            "hard_ham_fpr": hard_ham_fpr,
            "train_time_s": train_time_s,
            "infer_ms_per_email": infer_ms,
        }
        records.append(row)
        trained[name] = pipe
        curves[name] = compute_curves(y_test, y_prob)
        test_probs[name] = y_prob

    return trained, records, curves, test_probs
