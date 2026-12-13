"""Controlled Defensive Adversarial Robustness Evaluation Suite."""
from __future__ import annotations

import copy
import re
from typing import Any

import numpy as np
import pandas as pd

SYNONYM_MAP = {
    "congratulations": "warm regards",
    "prize": "reward",
    "won": "received",
    "winner": "recipient",
    "free": "complimentary",
    "cash": "funds",
    "money": "capital",
    "urgent": "time-sensitive",
    "immediately": "promptly",
    "click": "visit",
    "offer": "proposal",
    "discount": "reduction",
    "deal": "arrangement",
    "guaranteed": "assured",
    "guarantee": "assurance",
    "verify": "confirm",
    "suspended": "paused",
    "account": "profile",
    "password": "passphrase",
    "buy": "acquire",
    "cheap": "affordable",
    "loan": "financing",
    "credit": "balance",
    "million": "substantial sum",
    "claim": "collect",
    "bonus": "perk",
    "limited": "brief",
    "act now": "respond soon",
    "click here": "see details",
    "order now": "request today",
}

LEET_TARGETS = {
    "free": "fr33",
    "cash": "c@sh",
    "prize": "pr1z3",
    "winner": "w1nn3r",
    "urgent": "urg3nt",
    "offer": "0ff3r",
    "click": "cl1ck",
    "verify": "v3r1fy",
    "account": "@cc0unt",
    "money": "m0n3y",
    "discount": "d1sc0unt",
    "credit": "cr3d1t",
    "loan": "l0@n",
    "bonus": "b0nus",
    "claim": "cl@1m",
    "password": "p@ssw0rd",
    "suspended": "susp3nd3d",
    "guaranteed": "gu@r@nt33d",
}

BENIGN_PADDING = (
    "\n\n---\nNote from project meeting: Thanks for sharing the quarterly schedule "
    "and documentation notes. Let's review the agenda during Tuesday's standup "
    "meeting and update the repository branch before Friday afternoon."
)

ATTACK_DESCRIPTIONS = {
    "synonym_paraphrase": {
        "name": "Synonym / Paraphrase Substitution",
        "description": "Replaces classic spam triggers with softer synonyms (e.g., 'won a prize' -> 'received a reward').",
    },
    "leetspeak_obfuscation": {
        "name": "Character Obfuscation (Leetspeak)",
        "description": "Replaces letters with numbers/symbols in trigger terms (e.g., 'FREE CASH' -> 'FR33 C@SH').",
    },
    "spacing_injection": {
        "name": "Spacing & Zero-Width Evasion",
        "description": "Breaks trigger words with spaces or invisible characters (e.g., 'u r g e n t').",
    },
    "benign_ham_padding": {
        "name": "Benign Word Padding (Bayesian Poisoning)",
        "description": "Appends legitimate-sounding office conversation text to dilute spam word ratios.",
    },
    "combined_evasion": {
        "name": "Combined Multi-Technique Evasion",
        "description": "Combines synonym substitution, character obfuscation, and benign word padding simultaneously.",
    },
}


def _replace_case_insensitive(text: str, mapping: dict[str, str]) -> str:
    out = text
    for src, dst in mapping.items():
        if " " in src:
            out = re.sub(re.escape(src), dst, out, flags=re.IGNORECASE)
        else:
            out = re.sub(rf"\b{re.escape(src)}\b", dst, out, flags=re.IGNORECASE)
    return out


def perturb_text(text: str, attack_type: str) -> str:
    """Apply a controlled, deterministic defensive perturbation to email text."""
    if not text:
        return text

    if attack_type == "synonym_paraphrase":
        return _replace_case_insensitive(text, SYNONYM_MAP)

    if attack_type == "leetspeak_obfuscation":
        return _replace_case_insensitive(text, LEET_TARGETS)

    if attack_type == "spacing_injection":
        out = text
        for word in list(LEET_TARGETS.keys())[:12]:
            spaced = " ".join(list(word))
            out = re.sub(rf"\b{re.escape(word)}\b", spaced, out, flags=re.IGNORECASE)
        return out

    if attack_type == "benign_ham_padding":
        return text + BENIGN_PADDING

    if attack_type == "combined_evasion":
        # Paraphrase half, leetspeak remaining triggers, and append benign text
        partial_syn = {k: v for i, (k, v) in enumerate(SYNONYM_MAP.items()) if i % 2 == 0}
        out = _replace_case_insensitive(text, partial_syn)
        out = _replace_case_insensitive(out, LEET_TARGETS)
        return out + BENIGN_PADDING

    raise ValueError(f"Unknown attack_type: {attack_type}")


def perturb_email_record(record: dict[str, Any], attack_type: str) -> dict[str, Any]:
    """Perturb only the email text (subject & body) while preserving real metadata/URL/structure."""
    new_rec = {
        k: copy.deepcopy(v)
        for k, v in record.items()
        if not str(k).startswith("_")
    }
    new_rec["subject"] = perturb_text(str(record.get("subject") or ""), attack_type)
    new_rec["body_text"] = perturb_text(str(record.get("body_text") or ""), attack_type)
    return new_rec


def evaluate_adversarial_robustness(
    spam_df: pd.DataFrame,
    models: dict[str, Any],
    max_samples: int = 250,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Benchmark multiple models (e.g., Text-Only vs Multi-View) across all 5 defensive attacks."""
    if len(spam_df) > max_samples:
        eval_df = spam_df.sample(n=max_samples, random_state=42).reset_index(drop=True)
    else:
        eval_df = spam_df.reset_index(drop=True)

    results: list[dict[str, Any]] = []
    # Precompute clean baseline probabilities for each model
    clean_probs: dict[str, np.ndarray] = {}
    for model_label, pipe in models.items():
        clean_probs[model_label] = pipe.predict_proba(eval_df)[:, 1]

    for attack_key, meta in ATTACK_DESCRIPTIONS.items():
        perturbed_records = [
            perturb_email_record(rec, attack_key)
            for rec in eval_df.to_dict(orient="records")
        ]
        from src.features.feature_fusion import precompute_stateless_columns
        pert_df = precompute_stateless_columns(pd.DataFrame(perturbed_records))

        for model_label, pipe in models.items():
            base_p = clean_probs[model_label]
            pert_p = pipe.predict_proba(pert_df)[:, 1]

            base_caught = base_p >= threshold
            pert_caught = pert_p >= threshold

            clean_recall = float(np.mean(base_caught))
            attack_recall = float(np.mean(pert_caught))
            n_base_caught = int(np.sum(base_caught))
            evaded = int(np.sum(base_caught & (~pert_caught)))
            asr = (evaded / n_base_caught) if n_base_caught > 0 else 0.0
            avg_conf_drop = float(np.mean(base_p - pert_p))

            results.append({
                "attack_key": attack_key,
                "attack_name": meta["name"],
                "model": model_label,
                "samples_tested": len(eval_df),
                "clean_recall": round(clean_recall, 4),
                "attack_recall": round(attack_recall, 4),
                "evasion_rate_asr": round(asr, 4),
                "avg_confidence_drop": round(avg_conf_drop, 4),
                "retention_ratio": round((attack_recall / clean_recall) if clean_recall > 0 else 0.0, 4),
            })

    return results
