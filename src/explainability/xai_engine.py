"""Explainable AI (XAI) Engine: Global & Local SHAP + Local LIME + Plain-English Rationale."""
from __future__ import annotations

import copy
import re
from typing import Any

import numpy as np
import pandas as pd
import shap
from lime.lime_text import LimeTextExplainer

from src.config import VIEW_FEATURE_GROUPS

# Reverse map from engineered feature name -> View name
FEATURE_TO_VIEW = {
    feat: view
    for view, feats in VIEW_FEATURE_GROUPS.items()
    for feat in feats
}

READABLE_FEATURE_LABELS = {
    "urgency_score": "Urgency language density",
    "promo_score": "Promotional / reward wording",
    "deception_score": "Deceptive / credential-bait wording",
    "upper_ratio_subject": "Uppercase ratio in Subject",
    "upper_ratio_body": "Uppercase ratio in Body",
    "excl_count_subject": "Exclamation marks in Subject",
    "excl_count_body": "Exclamation marks in Body",
    "currency_symbol_count": "Currency symbols ($, €, £)",
    "all_caps_words_count": "ALL-CAPS shout words",
    "subject_re_fwd": "Reply/Forward thread indicator (Re:/Fwd:)",
    "subject_missing": "Missing Subject header",
    "sender_missing": "Missing Sender address",
    "sender_local_digit_ratio": "Digits inside Sender username",
    "sender_is_free_mail": "Free webmail provider",
    "sender_suspicious_tld": "High-risk Sender domain TLD",
    "reply_to_domain_mismatch": "Reply-To vs Sender domain mismatch",
    "return_path_mismatch": "Return-Path vs Sender domain mismatch",
    "url_count": "Total hyperlinks in email",
    "unique_url_domains": "Unique external link domains",
    "has_ip_url": "Raw IP-address URL present",
    "has_shortener_url": "Shortened URL present",
    "suspicious_tld_url_count": "Links to high-risk TLDs",
    "anchor_mismatch_count": "Misleading link anchor text mismatch",
    "https_ratio": "Fraction of HTTPS links",
    "url_to_word_ratio": "Link-to-word density ratio",
    "has_html": "Contains HTML formatting",
    "html_to_text_ratio": "HTML markup-to-text ratio",
    "html_tag_count": "Total HTML tags",
    "img_tag_count": "Embedded <img> count",
    "form_tag_count": "Embedded HTML <form> count",
    "script_tag_count": "Embedded <script> count",
    "hidden_text_signals": "Hidden CSS/HTML text tricks",
    "received_hops": "SMTP Received server hops",
    "header_count": "Total RFC-822 email headers",
    "missing_message_id": "Missing Message-ID header",
    "has_x_mailer": "X-Mailer / User-Agent header present",
    "has_list_unsubscribe": "Legitimate List-Unsubscribe header",
}


def classify_feature_group(raw_name: str) -> tuple[str, str]:
    """Return (view_group, human_readable_name) for any fused pipeline feature name."""
    if raw_name.startswith("VIEW::"):
        fname = raw_name.replace("VIEW::", "")
        view = FEATURE_TO_VIEW.get(fname, "Structural View")
        label = READABLE_FEATURE_LABELS.get(fname, fname.replace("_", " ").title())
        return view, label
    if raw_name.startswith("SUBJ::"):
        tok = raw_name.replace("SUBJ::", "")
        return "Text / NLP View", f"Subject token: '{tok}'"
    if raw_name.startswith("WORD::"):
        tok = raw_name.replace("WORD::", "")
        return "Text / NLP View", f"Body word/n-gram: '{tok}'"
    if raw_name.startswith("CHAR::"):
        tok = raw_name.replace("CHAR::", "")
        return "Text / NLP View", f"Char n-gram: '{tok}'"
    return "Other", raw_name


def compute_global_shap_summary(
    lr_pipeline,
    X_train_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
    max_bg: int = 300,
    max_eval: int = 400,
) -> dict[str, Any]:
    """Compute exact global SHAP importance for Multi-View Logistic Regression."""
    fusion = lr_pipeline.named_steps["features"]
    clf = lr_pipeline.named_steps["clf"]
    feature_names = fusion.get_feature_names_out()

    bg_df = X_train_df.sample(n=min(max_bg, len(X_train_df)), random_state=42)
    ev_df = X_test_df.sample(n=min(max_eval, len(X_test_df)), random_state=42)

    X_bg = fusion.transform(bg_df)
    X_ev = fusion.transform(ev_df)

    # Exact linear SHAP formula: shap_i = coef * (x_i - mean(x_bg))
    # Using shap.LinearExplainer directly for full fidelity
    explainer = shap.LinearExplainer(clf, X_bg)
    shap_vals = explainer.shap_values(X_ev)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[-1]
    shap_arr = np.asarray(shap_vals)

    mean_abs = np.mean(np.abs(shap_arr), axis=0)
    mean_signed = np.mean(shap_arr, axis=0)

    # Aggregate view-level importance
    view_totals: dict[str, float] = {
        "Text / NLP View": 0.0,
        "Sender View": 0.0,
        "URL View": 0.0,
        "Structural View": 0.0,
    }
    sub_source_totals: dict[str, float] = {
        "Subject TF-IDF (NLP)": 0.0,
        "Body Word TF-IDF (NLP)": 0.0,
        "Body Char N-gram (NLP)": 0.0,
        "Engineered Text/NLP": 0.0,
        "Sender Metadata View": 0.0,
        "URL Forensics View": 0.0,
        "Structural / HTML View": 0.0,
    }

    engineered_items = []
    nlp_items = []

    for idx, fname in enumerate(feature_names):
        val = float(mean_abs[idx])
        signed = float(mean_signed[idx])
        view, readable = classify_feature_group(fname)
        view_totals[view] = view_totals.get(view, 0.0) + val

        if fname.startswith("SUBJ::"):
            sub_source_totals["Subject TF-IDF (NLP)"] += val
            nlp_items.append({
                "raw_feature": fname,
                "feature": readable,
                "view": "Subject NLP",
                "mean_abs_shap": round(val, 5),
                "coef_direction": "Spam" if clf.coef_[0][idx] > 0 else "Ham",
                "coef_weight": round(float(clf.coef_[0][idx]), 4),
            })
        elif fname.startswith("WORD::"):
            sub_source_totals["Body Word TF-IDF (NLP)"] += val
            nlp_items.append({
                "raw_feature": fname,
                "feature": readable,
                "view": "Body Word NLP",
                "mean_abs_shap": round(val, 5),
                "coef_direction": "Spam" if clf.coef_[0][idx] > 0 else "Ham",
                "coef_weight": round(float(clf.coef_[0][idx]), 4),
            })
        elif fname.startswith("CHAR::"):
            sub_source_totals["Body Char N-gram (NLP)"] += val
        elif fname.startswith("VIEW::"):
            if view == "Text / NLP View":
                sub_source_totals["Engineered Text/NLP"] += val
            elif view == "Sender View":
                sub_source_totals["Sender Metadata View"] += val
            elif view == "URL View":
                sub_source_totals["URL Forensics View"] += val
            else:
                sub_source_totals["Structural / HTML View"] += val

            engineered_items.append({
                "raw_feature": fname.replace("VIEW::", ""),
                "feature": readable,
                "view": view,
                "mean_abs_shap": round(val, 5),
                "mean_signed_shap": round(signed, 5),
                "coef_direction": "Spam" if clf.coef_[0][idx] > 0 else "Ham",
                "coef_weight": round(float(clf.coef_[0][idx]), 4),
            })

    total_view_sum = sum(view_totals.values()) or 1.0
    view_share_pct = {k: round(100.0 * v / total_view_sum, 2) for k, v in view_totals.items()}

    sub_sum = sum(sub_source_totals.values()) or 1.0
    sub_source_pct = {k: round(100.0 * v / sub_sum, 2) for k, v in sub_source_totals.items()}

    top_engineered = sorted(engineered_items, key=lambda d: d["mean_abs_shap"], reverse=True)[:20]
    top_nlp_spam = sorted(
        [x for x in nlp_items if x["coef_direction"] == "Spam"],
        key=lambda d: d["mean_abs_shap"],
        reverse=True,
    )[:15]
    top_nlp_ham = sorted(
        [x for x in nlp_items if x["coef_direction"] == "Ham"],
        key=lambda d: d["mean_abs_shap"],
        reverse=True,
    )[:15]

    # Save background mean vector for instant real-time local SHAP in the Streamlit UI
    bg_mean = np.asarray(X_bg.mean(axis=0)).ravel()

    return {
        "view_importance_pct": view_share_pct,
        "sub_source_importance_pct": sub_source_pct,
        "top_engineered_features": top_engineered,
        "top_nlp_spam_tokens": top_nlp_spam,
        "top_nlp_ham_tokens": top_nlp_ham,
        "bg_mean_vector": bg_mean.tolist(),
        "base_log_odds": float(clf.intercept_[0] + np.dot(clf.coef_[0], bg_mean)),
    }


def compute_local_shap_for_email(
    lr_pipeline,
    record: dict[str, Any],
    bg_mean_vector: np.ndarray,
    top_k: int = 12,
) -> dict[str, Any]:
    """Compute exact local SHAP contributions for one email across all fused multi-view features."""
    fusion = lr_pipeline.named_steps["features"]
    clf = lr_pipeline.named_steps["clf"]
    feature_names = fusion.get_feature_names_out()

    df_one = pd.DataFrame([record])
    x_vec = fusion.transform(df_one).toarray().ravel()
    coef = clf.coef_[0]
    shap_vals = coef * (x_vec - bg_mean_vector)

    # Aggregate per-view net SHAP shift
    view_net_shap: dict[str, float] = {
        "Text / NLP View": 0.0,
        "Sender View": 0.0,
        "URL View": 0.0,
        "Structural View": 0.0,
    }
    contributions = []
    for idx, val in enumerate(shap_vals):
        v = float(val)
        view, readable = classify_feature_group(feature_names[idx])
        view_net_shap[view] = view_net_shap.get(view, 0.0) + v
        # Keep engineered features and active text tokens for clear waterfall display
        if abs(v) > 1e-4 and (feature_names[idx].startswith("VIEW::") or x_vec[idx] > 0):
            contributions.append({
                "raw_feature": feature_names[idx],
                "feature": readable,
                "view": view,
                "shap_value": round(v, 4),
                "direction": "Pushes toward SPAM" if v > 0 else "Pushes toward HAM",
            })

    contributions.sort(key=lambda d: abs(d["shap_value"]), reverse=True)
    top_all = contributions[:top_k]
    top_engineered = [c for c in contributions if c["raw_feature"].startswith("VIEW::")][:10]

    return {
        "base_value": round(float(clf.intercept_[0] + np.dot(coef, bg_mean_vector)), 4),
        "total_log_odds": round(float(clf.intercept_[0] + np.dot(coef, x_vec)), 4),
        "view_net_shap": {k: round(v, 4) for k, v in view_net_shap.items()},
        "top_contributions": top_all,
        "top_engineered_contributions": top_engineered,
    }


def compute_local_lime_for_email(
    model_pipeline,
    record: dict[str, Any],
    num_features: int = 12,
    num_samples: int = 250,
) -> dict[str, Any]:
    """Run LIME Text Explainer to identify exact words in Subject + Body driving the prediction."""
    combined_text = f"{record.get('subject', '')}\n\n{record.get('body_text', '')}".strip()
    if len(combined_text) < 4:
        return {"word_weights": [], "highlighted_html": "<p>No text content to explain.</p>"}

    # Truncate very long bodies so LIME responds in ~0.5–1.5s inside the live UI
    truncated_text = combined_text[:2500]
    explainer = LimeTextExplainer(class_names=["Ham", "Spam"], random_state=42)

    def _predict_fn(texts: list[str]) -> np.ndarray:
        rows = []
        for t in texts:
            rec = copy.copy(record)
            parts = t.split("\n\n", 1)
            rec["subject"] = parts[0] if len(parts) > 1 else ""
            rec["body_text"] = parts[1] if len(parts) > 1 else t
            rows.append(rec)
        return model_pipeline.predict_proba(pd.DataFrame(rows))

    exp = explainer.explain_instance(
        truncated_text,
        _predict_fn,
        num_features=num_features,
        num_samples=num_samples,
    )
    weights = exp.as_list()
    word_weights = [
        {
            "word": w,
            "weight": round(float(score), 4),
            "direction": "Spam" if score > 0 else "Ham",
        }
        for w, score in weights
    ]

    # Build clean color-coded HTML highlight of the email text
    weight_lookup = {w.lower(): score for w, score in weights}
    max_abs = max((abs(s) for _, s in weights), default=1.0) or 1.0

    def _color_token(match: re.Match) -> str:
        tok = match.group(0)
        score = weight_lookup.get(tok.lower())
        if score is None or abs(score) < 0.005:
            return tok
        alpha = min(0.18 + 0.55 * (abs(score) / max_abs), 0.72)
        if score > 0:
            bg = f"rgba(239, 68, 68, {alpha:.2f})"
            border = "#ef4444"
        else:
            bg = f"rgba(34, 197, 94, {alpha:.2f})"
            border = "#22c55e"
        return (
            f"<span style='background:{bg};border-bottom:2px solid {border};"
            f"padding:1px 4px;border-radius:4px;font-weight:600;' "
            f"title='LIME weight: {score:+.4f}'>{tok}</span>"
        )

    safe_text = (
        truncated_text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    highlighted = re.sub(r"[A-Za-z0-9']+", _color_token, safe_text)
    highlighted = highlighted.replace("\n", "<br>")

    return {
        "word_weights": word_weights,
        "highlighted_html": highlighted,
    }


def generate_plain_english_explanation(
    prediction: str,
    probability: float,
    diagnostics: dict[str, Any],
    local_shap: dict[str, Any] | None = None,
) -> list[str]:
    """Generate clear, teacher-friendly plain-English bullet reasons for the prediction."""
    reasons: list[str] = []
    view_scores = diagnostics["view_scores"]

    if prediction == "SPAM":
        reasons.append(
            f"Overall verdict: Flagged as **SPAM** with **{probability:.1%}** confidence by combining text, sender, link, and structural evidence."
        )
        for view, score in sorted(view_scores.items(), key=lambda x: x[1], reverse=True):
            if score >= 20:
                reasons.append(f"**{view}** (Risk {score:.0f}/100): {diagnostics['view_signals'][view][0]}")
        if local_shap:
            spam_drivers = [c for c in local_shap["top_contributions"] if c["shap_value"] > 0][:3]
            if spam_drivers:
                names = ", ".join(d["feature"] for d in spam_drivers)
                reasons.append(f"**Top SHAP Spam Drivers**: {names}.")
    else:
        reasons.append(
            f"Overall verdict: Classified as **LEGITIMATE (HAM)** with **{(1.0 - probability):.1%}** safety confidence."
        )
        if local_shap:
            ham_drivers = [c for c in local_shap["top_contributions"] if c["shap_value"] < 0][:3]
            if ham_drivers:
                names = ", ".join(d["feature"] for d in ham_drivers)
                reasons.append(f"**Key Legitimate Indicators (SHAP)**: {names}.")
        low_risk_views = [v for v, s in view_scores.items() if s < 20]
        if low_risk_views:
            reasons.append(f"**Low-Risk Views**: {', '.join(low_risk_views)} showed no major threat anomalies.")

    return reasons
