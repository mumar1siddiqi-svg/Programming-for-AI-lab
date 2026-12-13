"""Multi-View Email Feature Extractor across 4 Views: Text/NLP, Sender, URL, and Structural."""
from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from src.config import (
    ALL_ENGINEERED_FEATURES,
    FREE_EMAIL_PROVIDERS,
    SUSPICIOUS_TLDS,
    URL_SHORTENERS,
    VIEW_FEATURE_GROUPS,
)
from src.features.nlp_preprocessing import analyze_linguistic_patterns

IP_URL_REGEX = re.compile(r"https?://(?:\d{1,3}\.){3}\d{1,3}", re.IGNORECASE)
HEX_URL_REGEX = re.compile(r"%[0-9a-fA-F]{2}")
CURRENCY_CHAR_REGEX = re.compile(r"[$€£¥₹]")
RE_FWD_REGEX = re.compile(r"^\s*(?:re|fwd|fw)\s*:", re.IGNORECASE)


def _get_tld(domain: str) -> str:
    if not domain or "." not in domain:
        return ""
    return domain.rsplit(".", 1)[-1].lower()


def _parse_url_list(urls_field: Any) -> list[str]:
    if isinstance(urls_field, list):
        return [str(u).strip() for u in urls_field if str(u).strip()]
    if not urls_field or (isinstance(urls_field, float) and np.isnan(urls_field)):
        return []
    return [u.strip() for u in str(urls_field).split("||") if u.strip()]


def extract_single_email_features(record: dict[str, Any]) -> dict[str, float]:
    """Compute all 64 engineered multi-view features for a single parsed email record."""
    subject = str(record.get("subject") or "")
    body = str(record.get("body_text") or "")
    body_html = str(record.get("body_html") or "")
    sender_name = str(record.get("sender_name") or "")
    sender_email = str(record.get("sender_email") or "").lower()
    sender_domain = str(record.get("sender_domain") or "").lower()
    reply_to_email = str(record.get("reply_to_email") or "").lower()
    reply_to_domain = str(record.get("reply_to_domain") or "").lower()
    return_path_domain = str(record.get("return_path_domain") or "").lower()
    urls = _parse_url_list(record.get("urls", ""))

    # ---------------- VIEW 1: TEXT / NLP VIEW ----------------
    subj_len = len(subject)
    body_len = len(body)
    words = re.findall(r"[A-Za-z0-9']+", body)
    word_count = len(words)
    avg_word_len = float(np.mean([len(w) for w in words])) if words else 0.0

    subj_alpha = sum(1 for c in subject if c.isalpha())
    body_alpha = sum(1 for c in body if c.isalpha())
    upper_ratio_subject = (sum(1 for c in subject if c.isupper()) / subj_alpha) if subj_alpha > 0 else 0.0
    upper_ratio_body = (sum(1 for c in body if c.isupper()) / body_alpha) if body_alpha > 0 else 0.0

    excl_count_subject = subject.count("!")
    excl_count_body = body.count("!")
    question_count = subject.count("?") + body.count("?")
    digit_ratio_body = (sum(1 for c in body if c.isdigit()) / body_len) if body_len > 0 else 0.0
    currency_symbol_count = len(CURRENCY_CHAR_REGEX.findall(f"{subject} {body}"))

    ling = analyze_linguistic_patterns(subject, body)
    subject_missing = 1.0 if not subject.strip() else 0.0
    subject_re_fwd = 1.0 if RE_FWD_REGEX.search(subject) else 0.0
    all_caps_words_count = sum(1 for w in re.findall(r"\b[A-Z]{3,}\b", f"{subject} {body}"))
    non_ascii_ratio = (sum(1 for c in body if ord(c) > 127) / body_len) if body_len > 0 else 0.0
    special_char_ratio = (
        sum(1 for c in body if not c.isalnum() and not c.isspace()) / body_len
    ) if body_len > 0 else 0.0

    # ---------------- VIEW 2: SENDER VIEW ----------------
    sender_missing = 1.0 if not sender_email else 0.0
    sender_has_display_name = 1.0 if sender_name.strip() else 0.0
    local_part = sender_email.split("@", 1)[0] if "@" in sender_email else ""
    sender_local_len = len(local_part)
    sender_local_digit_ratio = (
        sum(1 for c in local_part if c.isdigit()) / sender_local_len
    ) if sender_local_len > 0 else 0.0

    sender_domain_len = len(sender_domain)
    sender_subdomain_count = max(sender_domain.count(".") - 1, 0) if sender_domain else 0
    sender_is_free_mail = 1.0 if sender_domain in FREE_EMAIL_PROVIDERS else 0.0
    sender_suspicious_tld = 1.0 if _get_tld(sender_domain) in SUSPICIOUS_TLDS else 0.0
    reply_to_present = 1.0 if reply_to_email else 0.0
    reply_to_domain_mismatch = (
        1.0 if (reply_to_domain and sender_domain and reply_to_domain != sender_domain) else 0.0
    )
    return_path_mismatch = (
        1.0 if (return_path_domain and sender_domain and return_path_domain != sender_domain) else 0.0
    )
    sender_domain_has_digits = 1.0 if any(c.isdigit() for c in sender_domain) else 0.0
    sender_domain_hyphens = float(sender_domain.count("-"))

    # ---------------- VIEW 3: URL VIEW ----------------
    url_count = len(urls)
    url_domains: set[str] = set()
    has_ip_url = 0.0
    has_shortener_url = 0.0
    suspicious_tld_url_count = 0
    url_lens: list[int] = []
    url_has_at_symbol = 0.0
    url_query_param_count = 0
    https_count = 0
    has_hex_obfuscated_url = 0.0

    for u in urls:
        url_lens.append(len(u))
        if IP_URL_REGEX.search(u):
            has_ip_url = 1.0
        if "@" in u:
            url_has_at_symbol = 1.0
        if len(HEX_URL_REGEX.findall(u)) >= 3:
            has_hex_obfuscated_url = 1.0
        if u.lower().startswith("https://"):
            https_count += 1
        try:
            u_norm = u if u.lower().startswith(("http://", "https://")) else f"http://{u}"
            parsed = urlparse(u_norm)
            host = (parsed.hostname or "").lower().removeprefix("www.")
            if host:
                url_domains.add(host)
                if host in URL_SHORTENERS:
                    has_shortener_url = 1.0
                if _get_tld(host) in SUSPICIOUS_TLDS:
                    suspicious_tld_url_count += 1
            if parsed.query:
                url_query_param_count += len(parsed.query.split("&"))
        except Exception:
            pass

    unique_url_domains = len(url_domains)
    max_url_len = float(max(url_lens)) if url_lens else 0.0
    avg_url_len = float(np.mean(url_lens)) if url_lens else 0.0
    https_ratio = (https_count / url_count) if url_count > 0 else 0.0
    url_to_word_ratio = url_count / max(word_count, 1)
    anchor_mismatch_count = float(record.get("anchor_mismatch_count") or 0)

    # ---------------- VIEW 4: STRUCTURAL VIEW ----------------
    html_len = len(body_html)
    has_html = 1.0 if html_len > 0 or int(record.get("html_tag_count") or 0) > 0 else 0.0
    html_to_text_ratio = min(html_len / max(body_len, 1), 20.0) if html_len > 0 else 0.0
    html_tag_count = float(record.get("html_tag_count") or 0)
    img_tag_count = float(record.get("img_tag_count") or 0)
    form_tag_count = float(record.get("form_tag_count") or 0)
    script_tag_count = float(record.get("script_tag_count") or 0)
    iframe_tag_count = float(record.get("iframe_tag_count") or 0)
    style_tag_count = float(record.get("style_tag_count") or 0)
    table_tag_count = float(record.get("table_tag_count") or 0)
    hidden_text_signals = float(record.get("hidden_text_signals") or 0)
    is_multipart = float(record.get("is_multipart") or 0)
    attachment_count = float(record.get("attachment_count") or 0)
    has_attachments = 1.0 if attachment_count > 0 else 0.0
    received_hops = float(record.get("received_hops") or 0)
    header_count = float(record.get("header_count") or 0)
    missing_message_id = float(record.get("missing_message_id") or 0)
    missing_date_header = float(record.get("missing_date_header") or 0)
    has_x_mailer = float(record.get("has_x_mailer") or 0)
    has_list_unsubscribe = float(record.get("has_list_unsubscribe") or 0)

    return {
        # Text / NLP View
        "subject_len": float(subj_len),
        "body_len": float(min(body_len, 50000)),
        "word_count": float(min(word_count, 10000)),
        "avg_word_len": float(avg_word_len),
        "upper_ratio_subject": float(upper_ratio_subject),
        "upper_ratio_body": float(upper_ratio_body),
        "excl_count_subject": float(excl_count_subject),
        "excl_count_body": float(min(excl_count_body, 50)),
        "question_count": float(min(question_count, 50)),
        "digit_ratio_body": float(digit_ratio_body),
        "currency_symbol_count": float(min(currency_symbol_count, 30)),
        "urgency_score": float(ling["urgency_score"]),
        "promo_score": float(ling["promo_score"]),
        "deception_score": float(ling["deception_score"]),
        "subject_missing": float(subject_missing),
        "subject_re_fwd": float(subject_re_fwd),
        "all_caps_words_count": float(min(all_caps_words_count, 100)),
        "non_ascii_ratio": float(non_ascii_ratio),
        "special_char_ratio": float(special_char_ratio),
        # Sender View
        "sender_missing": float(sender_missing),
        "sender_has_display_name": float(sender_has_display_name),
        "sender_local_digit_ratio": float(sender_local_digit_ratio),
        "sender_local_len": float(sender_local_len),
        "sender_domain_len": float(sender_domain_len),
        "sender_subdomain_count": float(sender_subdomain_count),
        "sender_is_free_mail": float(sender_is_free_mail),
        "sender_suspicious_tld": float(sender_suspicious_tld),
        "reply_to_present": float(reply_to_present),
        "reply_to_domain_mismatch": float(reply_to_domain_mismatch),
        "return_path_mismatch": float(return_path_mismatch),
        "sender_domain_has_digits": float(sender_domain_has_digits),
        "sender_domain_hyphens": float(sender_domain_hyphens),
        # URL View
        "url_count": float(min(url_count, 100)),
        "unique_url_domains": float(min(unique_url_domains, 50)),
        "has_ip_url": float(has_ip_url),
        "has_shortener_url": float(has_shortener_url),
        "suspicious_tld_url_count": float(min(suspicious_tld_url_count, 20)),
        "max_url_len": float(min(max_url_len, 1000)),
        "avg_url_len": float(min(avg_url_len, 500)),
        "url_has_at_symbol": float(url_has_at_symbol),
        "url_query_param_count": float(min(url_query_param_count, 50)),
        "https_ratio": float(https_ratio),
        "url_to_word_ratio": float(min(url_to_word_ratio, 5.0)),
        "anchor_mismatch_count": float(min(anchor_mismatch_count, 20)),
        "has_hex_obfuscated_url": float(has_hex_obfuscated_url),
        # Structural View
        "has_html": float(has_html),
        "html_to_text_ratio": float(html_to_text_ratio),
        "html_tag_count": float(min(html_tag_count, 2000)),
        "img_tag_count": float(min(img_tag_count, 100)),
        "form_tag_count": float(min(form_tag_count, 20)),
        "script_tag_count": float(min(script_tag_count, 20)),
        "iframe_tag_count": float(min(iframe_tag_count, 20)),
        "style_tag_count": float(min(style_tag_count, 50)),
        "table_tag_count": float(min(table_tag_count, 200)),
        "hidden_text_signals": float(min(hidden_text_signals, 30)),
        "is_multipart": float(is_multipart),
        "has_attachments": float(has_attachments),
        "attachment_count": float(min(attachment_count, 20)),
        "received_hops": float(min(received_hops, 30)),
        "header_count": float(min(header_count, 100)),
        "missing_message_id": float(missing_message_id),
        "missing_date_header": float(missing_date_header),
        "has_x_mailer": float(has_x_mailer),
        "has_list_unsubscribe": float(has_list_unsubscribe),
    }


def extract_features_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Extract the complete 64-feature multi-view matrix for a DataFrame of email records."""
    rows = [extract_single_email_features(rec) for rec in df.to_dict(orient="records")]
    feat_df = pd.DataFrame(rows, index=df.index)
    return feat_df[ALL_ENGINEERED_FEATURES]


def inspect_multiview_diagnostics(record: dict[str, Any]) -> dict[str, Any]:
    """Generate human-readable per-view threat diagnostics & risk sub-scores for the UI."""
    feats = extract_single_email_features(record)
    ling = analyze_linguistic_patterns(str(record.get("subject") or ""), str(record.get("body_text") or ""))
    urls = _parse_url_list(record.get("urls", ""))

    # Text / NLP View Signals
    text_flags = []
    text_risk = 0.0
    if ling["urgency_hits"]:
        text_flags.append(f"Urgency triggers detected: {', '.join(ling['urgency_hits'][:5])}")
        text_risk += min(len(ling["urgency_hits"]) * 14, 38)
    if ling["promo_hits"]:
        text_flags.append(f"Promotional / reward language: {', '.join(ling['promo_hits'][:5])}")
        text_risk += min(len(ling["promo_hits"]) * 10, 32)
    if ling["deception_hits"]:
        text_flags.append(f"Credential / financial bait terms: {', '.join(ling['deception_hits'][:5])}")
        text_risk += min(len(ling["deception_hits"]) * 12, 35)
    if feats["upper_ratio_subject"] > 0.45 and feats["subject_len"] > 6:
        text_flags.append(f"Aggressive ALL-CAPS subject ({feats['upper_ratio_subject']:.0%} uppercase)")
        text_risk += 15
    if feats["excl_count_subject"] >= 1 or feats["excl_count_body"] >= 3:
        text_flags.append(f"Excessive exclamation marks ({int(feats['excl_count_subject'] + feats['excl_count_body'])})")
        text_risk += 10
    if feats["currency_symbol_count"] >= 1:
        text_flags.append(f"Monetary symbols detected ({int(feats['currency_symbol_count'])})")
        text_risk += 10
    if not text_flags:
        text_flags.append("Natural, low-pressure language with no high-risk spam lexicon clusters.")

    # Sender View Signals
    sender_flags = []
    sender_risk = 0.0
    if feats["sender_missing"] > 0:
        sender_flags.append("Missing sender email address.")
        sender_risk += 25
    if feats["reply_to_domain_mismatch"] > 0:
        sender_flags.append(
            f"Reply-To domain ({record.get('reply_to_domain')}) differs from Sender domain ({record.get('sender_domain')})!"
        )
        sender_risk += 38
    if feats["return_path_mismatch"] > 0:
        sender_flags.append("Return-Path domain does not match From domain.")
        sender_risk += 20
    if feats["sender_suspicious_tld"] > 0:
        sender_flags.append(f"Sender uses high-risk TLD domain: {record.get('sender_domain')}")
        sender_risk += 32
    if feats["sender_local_digit_ratio"] > 0.35:
        sender_flags.append(f"Auto-generated digit-heavy sender username ({feats['sender_local_digit_ratio']:.0%} digits).")
        sender_risk += 22
    if feats["sender_domain_hyphens"] >= 2 or feats["sender_domain_has_digits"] > 0:
        sender_flags.append(f"Suspicious sender domain pattern: {record.get('sender_domain')}")
        sender_risk += 18
    if feats["sender_is_free_mail"] > 0 and (ling["deception_hits"] or ling["urgency_hits"]):
        sender_flags.append("Free webmail provider combined with urgent/account-verification wording.")
        sender_risk += 18
    if not sender_flags:
        sender_flags.append(f"Sender domain ({record.get('sender_domain') or 'N/A'}) shows normal structure and consistent headers.")

    # URL View Signals
    url_flags = []
    url_risk = 0.0
    if feats["has_ip_url"] > 0:
        url_flags.append("Direct raw IP address link detected (common phishing tactic).")
        url_risk += 45
    if feats["anchor_mismatch_count"] > 0:
        url_flags.append(f"Deceptive anchor-text mismatch: {int(feats['anchor_mismatch_count'])} link(s) disguise true destination!")
        url_risk += 45
    if feats["has_shortener_url"] > 0:
        url_flags.append("URL shortener detected (hides actual landing page).")
        url_risk += 30
    if feats["suspicious_tld_url_count"] > 0:
        url_flags.append(f"{int(feats['suspicious_tld_url_count'])} link(s) point to high-risk TLDs.")
        url_risk += 32
    if feats["url_has_at_symbol"] > 0 or feats["has_hex_obfuscated_url"] > 0:
        url_flags.append("Obfuscated URL syntax (@ symbol or heavy hex encoding).")
        url_risk += 30
    if feats["url_count"] >= 4 and feats["https_ratio"] < 0.5:
        url_flags.append(f"Multiple unencrypted HTTP links ({int(feats['url_count'])} total links).")
        url_risk += 18
    elif feats["url_count"] > 0 and not url_flags:
        url_flags.append(f"{int(feats['url_count'])} link(s) found; no IP/shortener/anchor spoofing detected.")
    elif feats["url_count"] == 0:
        url_flags.append("No external hyperlinks detected.")

    # Structural View Signals
    struct_flags = []
    struct_risk = 0.0
    if feats["form_tag_count"] > 0:
        struct_flags.append(f"Embedded HTML <form> detected ({int(feats['form_tag_count'])}) — potential credential harvesting.")
        struct_risk += 38
    if feats["script_tag_count"] > 0 or feats["iframe_tag_count"] > 0:
        struct_flags.append("Active HTML <script> or <iframe> element detected.")
        struct_risk += 35
    if feats["hidden_text_signals"] > 0:
        struct_flags.append(f"Hidden HTML/CSS text evasion detected ({int(feats['hidden_text_signals'])} element(s)).")
        struct_risk += 35
    if feats["html_to_text_ratio"] > 4.0:
        struct_flags.append(f"Heavy HTML markup vs low visible text (ratio {feats['html_to_text_ratio']:.1f}x).")
        struct_risk += 18
    if feats["missing_message_id"] > 0 or feats["missing_date_header"] > 0:
        struct_flags.append("Missing standard RFC-822 headers (Message-ID or Date).")
        struct_risk += 20
    if feats["has_list_unsubscribe"] > 0:
        struct_flags.append("Legitimate List-Unsubscribe header present (reduces newsletter false positives).")
        struct_risk = max(struct_risk - 15, 0)
    if not struct_flags:
        struct_flags.append("Clean email structure with standard formatting and headers.")

    return {
        "engineered_features": feats,
        "linguistic": ling,
        "urls": urls,
        "view_scores": {
            "Text / NLP View": round(min(text_risk, 100.0), 1),
            "Sender View": round(min(sender_risk, 100.0), 1),
            "URL View": round(min(url_risk, 100.0), 1),
            "Structural View": round(min(struct_risk, 100.0), 1),
        },
        "view_signals": {
            "Text / NLP View": text_flags,
            "Sender View": sender_flags,
            "URL View": url_flags,
            "Structural View": struct_flags,
        },
        "view_feature_groups": VIEW_FEATURE_GROUPS,
    }
