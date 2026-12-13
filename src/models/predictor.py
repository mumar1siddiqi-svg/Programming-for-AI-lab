"""Unified Inference & Explainability Engine for the Live Streamlit Dashboard and Tests."""
from __future__ import annotations

import json
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR, RESULTS_DIR
from src.data.email_parser import build_email_record, parse_raw_email_bytes
from src.evaluation.adversarial import perturb_email_record
from src.explainability.xai_engine import (
    compute_local_lime_for_email,
    compute_local_shap_for_email,
    generate_plain_english_explanation,
)
from src.features.multiview_extractor import inspect_multiview_diagnostics

AVAILABLE_MODELS = [
    "Logistic Regression",
    "Linear SVM",
    "XGBoost",
    "Random Forest",
    "Multinomial Naive Bayes",
]


class SpamThreatAnalyzer:
    """Loads trained multi-view models and provides real-time prediction + SHAP + LIME."""

    def __init__(self) -> None:
        self.mv_models: dict[str, Any] = {}
        self.text_models: dict[str, Any] = {}
        self.bg_mean_vector: np.ndarray | None = None
        self.best_model_name: str = "Logistic Regression"
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        for name in AVAILABLE_MODELS:
            safe = name.lower().replace(" ", "_")
            mv_path = MODELS_DIR / f"multiview_{safe}.joblib"
            if mv_path.exists():
                self.mv_models[name] = joblib.load(mv_path)
            txt_path = MODELS_DIR / f"text_only_{safe}.joblib"
            if txt_path.exists():
                self.text_models[name] = joblib.load(txt_path)

        shap_path = RESULTS_DIR / "global_shap.json"
        if shap_path.exists():
            data = json.loads(shap_path.read_text(encoding="utf-8"))
            if "bg_mean_vector" in data:
                self.bg_mean_vector = np.array(data["bg_mean_vector"], dtype=float)

        exp_path = RESULTS_DIR / "experiment_summary.json"
        if exp_path.exists():
            exp = json.loads(exp_path.read_text(encoding="utf-8"))
            self.best_model_name = exp.get("best_model_name", "Logistic Regression")

    def parse_input(
        self,
        raw_eml_bytes: bytes | None = None,
        subject: str = "",
        body_text: str = "",
        body_html: str = "",
        sender_raw: str = "",
        reply_to_raw: str = "",
        has_list_unsubscribe: int = 0,
        missing_message_id: int = 0,
    ) -> dict[str, Any]:
        if raw_eml_bytes:
            return parse_raw_email_bytes(raw_eml_bytes)
        return build_email_record(
            subject=subject,
            body_text=body_text,
            body_html=body_html,
            sender_raw=sender_raw,
            reply_to_raw=reply_to_raw,
            has_list_unsubscribe=has_list_unsubscribe,
            missing_message_id=missing_message_id,
        )

    def analyze_email(
        self,
        record: dict[str, Any],
        model_name: str | None = None,
        threshold: float = 0.50,
        include_shap: bool = True,
        include_lime: bool = True,
    ) -> dict[str, Any]:
        chosen = model_name or self.best_model_name
        if chosen not in self.mv_models:
            chosen = next(iter(self.mv_models.keys()))

        pipe = self.mv_models[chosen]
        df_one = pd.DataFrame([record])

        t0 = time.perf_counter()
        spam_prob = float(pipe.predict_proba(df_one)[0, 1])
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        verdict = "SPAM" if spam_prob >= threshold else "HAM"

        # Compare across all loaded multi-view models for consensus visibility
        all_model_probs = {}
        for mname, mpipe in self.mv_models.items():
            all_model_probs[mname] = round(float(mpipe.predict_proba(df_one)[0, 1]), 4)

        # Text-only comparison probability (if available)
        text_only_prob = None
        if chosen in self.text_models:
            text_only_prob = round(float(self.text_models[chosen].predict_proba(df_one)[0, 1]), 4)
        elif "Logistic Regression" in self.text_models:
            text_only_prob = round(float(self.text_models["Logistic Regression"].predict_proba(df_one)[0, 1]), 4)

        diagnostics = inspect_multiview_diagnostics(record)

        local_shap = None
        if include_shap and "Logistic Regression" in self.mv_models and self.bg_mean_vector is not None:
            local_shap = compute_local_shap_for_email(
                self.mv_models["Logistic Regression"],
                record,
                self.bg_mean_vector,
            )

        local_lime = None
        if include_lime:
            local_lime = compute_local_lime_for_email(pipe, record, num_features=12, num_samples=100)

        plain_reasons = generate_plain_english_explanation(verdict, spam_prob, diagnostics, local_shap)

        if spam_prob >= 0.85:
            risk_level = "CRITICAL THREAT"
        elif spam_prob >= threshold:
            risk_level = "HIGH RISK SPAM"
        elif spam_prob >= 0.30:
            risk_level = "SUSPICIOUS / BORDERLINE"
        else:
            risk_level = "SAFE / LEGITIMATE"

        return {
            "model_used": chosen,
            "threshold": threshold,
            "verdict": verdict,
            "spam_probability": round(spam_prob, 4),
            "ham_probability": round(1.0 - spam_prob, 4),
            "risk_level": risk_level,
            "latency_ms": latency_ms,
            "text_only_probability": text_only_prob,
            "all_model_probabilities": all_model_probs,
            "diagnostics": diagnostics,
            "local_shap": local_shap,
            "local_lime": local_lime,
            "plain_english_reasons": plain_reasons,
            "parsed_record": record,
        }

    def run_live_adversarial_stress_test(
        self,
        record: dict[str, Any],
        attack_type: str,
        threshold: float = 0.50,
    ) -> dict[str, Any]:
        """Compare Text-Only vs Multi-View live before and after a defensive perturbation."""
        perturbed = perturb_email_record(record, attack_type)
        df_orig = pd.DataFrame([record])
        df_pert = pd.DataFrame([perturbed])

        txt_pipe = self.text_models.get("Logistic Regression")
        mv_pipe = self.mv_models.get("Logistic Regression")

        orig_txt_p = float(txt_pipe.predict_proba(df_orig)[0, 1]) if txt_pipe else 0.0
        pert_txt_p = float(txt_pipe.predict_proba(df_pert)[0, 1]) if txt_pipe else 0.0
        orig_mv_p = float(mv_pipe.predict_proba(df_orig)[0, 1]) if mv_pipe else 0.0
        pert_mv_p = float(mv_pipe.predict_proba(df_pert)[0, 1]) if mv_pipe else 0.0

        return {
            "attack_type": attack_type,
            "original_subject": record.get("subject", ""),
            "original_body": record.get("body_text", ""),
            "perturbed_subject": perturbed.get("subject", ""),
            "perturbed_body": perturbed.get("body_text", ""),
            "text_only": {
                "original_prob": round(orig_txt_p, 4),
                "perturbed_prob": round(pert_txt_p, 4),
                "original_verdict": "SPAM" if orig_txt_p >= threshold else "HAM",
                "perturbed_verdict": "SPAM" if pert_txt_p >= threshold else "HAM",
                "evaded": (orig_txt_p >= threshold) and (pert_txt_p < threshold),
            },
            "multiview": {
                "original_prob": round(orig_mv_p, 4),
                "perturbed_prob": round(pert_mv_p, 4),
                "original_verdict": "SPAM" if orig_mv_p >= threshold else "HAM",
                "perturbed_verdict": "SPAM" if pert_mv_p >= threshold else "HAM",
                "evaded": (orig_mv_p >= threshold) and (pert_mv_p < threshold),
            },
        }
