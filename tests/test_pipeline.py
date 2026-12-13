"""Automated Unit and Integration Tests for Explainable Multi-View Spam Detection."""
from __future__ import annotations

import json

import pandas as pd

from src.config import MODELS_DIR, RESULTS_DIR
from src.data.email_parser import build_email_record, parse_raw_email_bytes
from src.evaluation.adversarial import ATTACK_DESCRIPTIONS, perturb_email_record
from src.features.multiview_extractor import (
    extract_single_email_features,
    inspect_multiview_diagnostics,
)
from src.features.nlp_preprocessing import analyze_linguistic_patterns, normalize_for_tfidf
from src.models.predictor import SpamThreatAnalyzer


def test_nlp_deobfuscation_and_lexicon():
    clean = normalize_for_tfidf("U R G E N T: Claim your FR33 C@SH pr1z3 at http://evil.xyz!")
    assert "urgent" in clean
    assert "free" in clean
    assert "cash" in clean
    assert "__url__" in clean

    ling = analyze_linguistic_patterns(
        "URGENT: Verify Account Immediately!",
        "You won a free $5000 cash prize! Click here to confirm password.",
    )
    assert ling["urgency_score"] > 0
    assert ling["promo_score"] > 0
    assert ling["deception_score"] > 0


def test_rfc822_email_parser_and_4_views():
    raw_eml = (
        b"From: Alert <sec991@phish-bank.xyz>\r\n"
        b"Reply-To: drop@evil.top\r\n"
        b"Subject: URGENT VERIFY NOW!\r\n"
        b"Content-Type: text/html; charset=utf-8\r\n"
        b"\r\n"
        b"<html><body><a href='http://192.168.1.5/login'>https://mybank.com</a>"
        b"<form><input type='password'></form>"
        b"<span style='display:none'>hidden</span></body></html>"
    )
    rec = parse_raw_email_bytes(raw_eml)
    feats = extract_single_email_features(rec)

    assert feats["reply_to_domain_mismatch"] == 1.0
    assert feats["sender_suspicious_tld"] == 1.0
    assert feats["has_ip_url"] == 1.0
    assert feats["anchor_mismatch_count"] == 1.0
    assert feats["form_tag_count"] == 1.0
    assert feats["hidden_text_signals"] == 1.0

    diag = inspect_multiview_diagnostics(rec)
    assert all(k in diag["view_scores"] for k in ["Text / NLP View", "Sender View", "URL View", "Structural View"])
    assert diag["view_scores"]["URL View"] >= 45.0
    assert diag["view_scores"]["Sender View"] >= 30.0


def test_adversarial_perturbations():
    rec = build_email_record(
        subject="Congratulations! You won a free cash prize!",
        body_text="Click here immediately to claim your guaranteed bonus reward!",
        sender_raw="promo@win.xyz",
    )
    for attack_key in ATTACK_DESCRIPTIONS:
        pert = perturb_email_record(rec, attack_key)
        assert pert["sender_domain"] == rec["sender_domain"]
        assert pert["body_text"] != rec["body_text"] or pert["subject"] != rec["subject"]


def test_trained_artifacts_and_live_xai_prediction():
    assert (RESULTS_DIR / "experiment_summary.json").exists()
    assert (RESULTS_DIR / "global_shap.json").exists()
    assert (RESULTS_DIR / "threshold_optimization.json").exists()
    assert (RESULTS_DIR / "projection_3d.json").exists()
    assert (MODELS_DIR / "multiview_logistic_regression.joblib").exists()

    summary = json.loads((RESULTS_DIR / "experiment_summary.json").read_text(encoding="utf-8"))
    assert summary["best_model_metrics"]["f1"] >= 0.90
    assert summary["best_model_metrics"]["roc_auc"] >= 0.95

    analyzer = SpamThreatAnalyzer()
    spam_rec = analyzer.parse_input(
        subject="URGENT: You WON $500,000 FREE CASH PRIZE!!",
        body_text="Click http://bit.ly/claim-now immediately to verify your bank password and collect your prize!",
        sender_raw="Rewards <win9981@mega-bonus.xyz>",
        reply_to_raw="collect@drop.top",
        missing_message_id=1,
    )
    ham_rec = analyzer.parse_input(
        subject="Re: Friday lab meeting agenda",
        body_text="Hi team, please review the updated slides and commit your changes before Friday's class.",
        sender_raw="Dr. Khan <khan@university.edu>",
        reply_to_raw="khan@university.edu",
    )

    spam_res = analyzer.analyze_email(spam_rec, include_shap=True, include_lime=True)
    ham_res = analyzer.analyze_email(ham_rec, include_shap=True, include_lime=False)

    assert spam_res["verdict"] == "SPAM"
    assert spam_res["spam_probability"] > ham_res["spam_probability"]
    assert spam_res["local_shap"] is not None
    assert len(spam_res["local_shap"]["top_contributions"]) > 0
    assert spam_res["local_lime"] is not None
    assert len(spam_res["local_lime"]["word_weights"]) > 0
    assert len(spam_res["plain_english_reasons"]) >= 2
