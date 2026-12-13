"""RFC-822 / MIME email parser extracting all four views (Text, Sender, URL, Structural)."""
from __future__ import annotations

import email
import hashlib
import logging
import re
from email import policy
from email.header import decode_header
from email.utils import parseaddr
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
from bs4 import BeautifulSoup

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, SPAMASSASSIN_ARCHIVES

logger = logging.getLogger(__name__)

URL_REGEX = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'()\[\]{}]+",
    re.IGNORECASE,
)


def _decode_header_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        try:
            parts = decode_header(value)
            decoded = []
            for part, enc in parts:
                if isinstance(part, bytes):
                    decoded.append(part.decode(enc or "utf-8", errors="replace"))
                else:
                    decoded.append(str(part))
            return " ".join(decoded).strip()
        except Exception:
            return value.strip()
    return str(value).strip()


def _extract_domain(addr: str) -> str:
    if not addr or "@" not in addr:
        return ""
    return addr.split("@", 1)[1].strip().lower().strip(">;,. ")


def _clean_url(url: str) -> str:
    return url.rstrip(".,;:!?)\"'<>]")


def _extract_domain_from_url(url: str) -> str:
    try:
        u = url if url.lower().startswith(("http://", "https://")) else f"http://{url}"
        parsed = urlparse(u)
        host = (parsed.hostname or "").lower()
        return host.removeprefix("www.")
    except Exception:
        return ""


def _parse_html_details(html_content: str) -> dict[str, Any]:
    """Parse HTML body to extract visible text, links, tags, and deceptive anchor mismatches."""
    if not html_content or not html_content.strip():
        return {
            "html_text": "",
            "html_urls": [],
            "html_tag_count": 0,
            "img_tag_count": 0,
            "form_tag_count": 0,
            "script_tag_count": 0,
            "iframe_tag_count": 0,
            "style_tag_count": 0,
            "table_tag_count": 0,
            "hidden_text_signals": 0,
            "anchor_mismatch_count": 0,
        }

    try:
        soup = BeautifulSoup(html_content, "lxml")
    except Exception:
        soup = BeautifulSoup(html_content, "html.parser")

    tags = soup.find_all(True)
    html_tag_count = len(tags)
    img_tag_count = len(soup.find_all("img"))
    form_tag_count = len(soup.find_all("form"))
    script_tag_count = len(soup.find_all("script"))
    iframe_tag_count = len(soup.find_all("iframe"))
    style_tag_count = len(soup.find_all("style"))
    table_tag_count = len(soup.find_all("table"))

    hidden_signals = 0
    for tag in tags:
        style = str(tag.get("style", "")).lower().replace(" ", "")
        if any(
            pat in style
            for pat in [
                "display:none",
                "visibility:hidden",
                "font-size:0",
                "opacity:0",
                "color:#fff",
                "color:white",
            ]
        ):
            hidden_signals += 1

    html_urls: list[str] = []
    anchor_mismatches = 0
    for a in soup.find_all("a", href=True):
        href = _clean_url(str(a["href"]).strip())
        if href.lower().startswith(("http://", "https://", "www.")):
            html_urls.append(href)
            visible_text = a.get_text(" ", strip=True)
            if URL_REGEX.search(visible_text):
                vis_url = URL_REGEX.search(visible_text).group(0)
                d_href = _extract_domain_from_url(href)
                d_vis = _extract_domain_from_url(vis_url)
                if d_href and d_vis and d_href != d_vis:
                    anchor_mismatches += 1

    for bad in soup(["script", "style"]):
        bad.decompose()
    html_text = soup.get_text(" ", strip=True)

    return {
        "html_text": html_text,
        "html_urls": html_urls,
        "html_tag_count": html_tag_count,
        "img_tag_count": img_tag_count,
        "form_tag_count": form_tag_count,
        "script_tag_count": script_tag_count,
        "iframe_tag_count": iframe_tag_count,
        "style_tag_count": style_tag_count,
        "table_tag_count": table_tag_count,
        "hidden_text_signals": hidden_signals,
        "anchor_mismatch_count": anchor_mismatches,
    }


def parse_raw_email_bytes(
    raw_bytes: bytes,
    label: int | None = None,
    subset: str = "custom",
    source_id: str = "",
) -> dict[str, Any]:
    """Parse raw RFC-822 email bytes into a rich multi-view structured dictionary."""
    try:
        msg = email.message_from_bytes(raw_bytes, policy=policy.compat32)
    except Exception:
        text_fallback = raw_bytes.decode("utf-8", errors="replace")
        return build_email_record(
            subject="",
            body_text=text_fallback,
            body_html="",
            sender_raw="",
            reply_to_raw="",
            return_path_raw="",
            label=label,
            subset=subset,
            source_id=source_id,
        )

    subject = _decode_header_str(msg.get("Subject", ""))
    sender_raw = _decode_header_str(msg.get("From", ""))
    reply_to_raw = _decode_header_str(msg.get("Reply-To", ""))
    return_path_raw = _decode_header_str(msg.get("Return-Path", ""))
    x_mailer = _decode_header_str(msg.get("X-Mailer", "") or msg.get("User-Agent", ""))
    content_type = _decode_header_str(msg.get("Content-Type", "text/plain")).lower()

    received_headers = msg.get_all("Received") or []
    header_count = len(msg.keys())
    missing_message_id = 1 if not msg.get("Message-ID") else 0
    missing_date_header = 1 if not msg.get("Date") else 0
    has_list_unsubscribe = 1 if msg.get("List-Unsubscribe") else 0
    is_multipart = 1 if msg.is_multipart() else 0

    plain_parts: list[str] = []
    html_parts: list[str] = []
    attachment_count = 0

    if msg.is_multipart():
        for part in msg.walk():
            ctype = (part.get_content_type() or "").lower()
            cdisp = str(part.get("Content-Disposition") or "").lower()
            if "attachment" in cdisp or part.get_filename():
                attachment_count += 1
                continue
            if ctype in ("text/plain", "text/html"):
                payload = part.get_payload(decode=True)
                if payload is None:
                    continue
                charset = part.get_content_charset() or "utf-8"
                try:
                    decoded = payload.decode(charset, errors="replace")
                except LookupError:
                    decoded = payload.decode("utf-8", errors="replace")
                if ctype == "text/plain":
                    plain_parts.append(decoded)
                else:
                    html_parts.append(decoded)
    else:
        payload = msg.get_payload(decode=True)
        if payload is None:
            raw_p = msg.get_payload()
            decoded = str(raw_p) if raw_p else ""
        else:
            charset = msg.get_content_charset() or "utf-8"
            try:
                decoded = payload.decode(charset, errors="replace")
            except LookupError:
                decoded = payload.decode("utf-8", errors="replace")
        if "text/html" in content_type or "<html" in decoded.lower()[:500]:
            html_parts.append(decoded)
        else:
            plain_parts.append(decoded)

    body_text = "\n".join(plain_parts).strip()
    body_html = "\n".join(html_parts).strip()

    return build_email_record(
        subject=subject,
        body_text=body_text,
        body_html=body_html,
        sender_raw=sender_raw,
        reply_to_raw=reply_to_raw,
        return_path_raw=return_path_raw,
        x_mailer=x_mailer,
        is_multipart=is_multipart,
        attachment_count=attachment_count,
        received_hops=len(received_headers),
        header_count=header_count,
        missing_message_id=missing_message_id,
        missing_date_header=missing_date_header,
        has_list_unsubscribe=has_list_unsubscribe,
        label=label,
        subset=subset,
        source_id=source_id,
    )


def build_email_record(
    subject: str = "",
    body_text: str = "",
    body_html: str = "",
    sender_raw: str = "",
    reply_to_raw: str = "",
    return_path_raw: str = "",
    x_mailer: str = "",
    is_multipart: int = 0,
    attachment_count: int = 0,
    received_hops: int = 2,
    header_count: int = 10,
    missing_message_id: int = 0,
    missing_date_header: int = 0,
    has_list_unsubscribe: int = 0,
    label: int | None = None,
    subset: str = "custom",
    source_id: str = "",
) -> dict[str, Any]:
    """Create a normalized multi-view record from either parsed RFC-822 or user form input."""
    # If HTML was pasted inside body_text (common in UI forms), auto-detect it
    if not body_html and re.search(r"<(html|body|div|table|a\s+href|script|form|img)\b", body_text, re.I):
        body_html = body_text

    html_info = _parse_html_details(body_html)
    effective_body = body_text.strip() if body_text.strip() else html_info["html_text"]
    if body_text.strip() and body_html.strip() and body_text.strip() == body_html.strip():
        effective_body = html_info["html_text"]

    # Extract URLs from subject, plain body, and HTML links
    text_urls = [
        _clean_url(u)
        for u in URL_REGEX.findall(f"{subject} {effective_body}")
    ]
    all_urls = list(dict.fromkeys(text_urls + html_info["html_urls"]))

    sender_name, sender_email = parseaddr(sender_raw or "")
    sender_email = sender_email.strip().lower()
    sender_domain = _extract_domain(sender_email)

    _, reply_to_email = parseaddr(reply_to_raw or "")
    reply_to_email = reply_to_email.strip().lower()
    reply_to_domain = _extract_domain(reply_to_email)

    _, return_path_email = parseaddr(return_path_raw or "")
    return_path_domain = _extract_domain(return_path_email.strip().lower())

    dedup_key = hashlib.md5(
        f"{subject.strip().lower()}||{effective_body.strip().lower()[:2000]}".encode("utf-8", errors="ignore")
    ).hexdigest()

    return {
        "source_id": source_id,
        "subset": subset,
        "label": label,
        "subject": subject or "",
        "body_text": effective_body or "",
        "body_html": body_html or "",
        "sender_raw": sender_raw or "",
        "sender_name": sender_name or "",
        "sender_email": sender_email,
        "sender_domain": sender_domain,
        "reply_to_email": reply_to_email,
        "reply_to_domain": reply_to_domain,
        "return_path_domain": return_path_domain,
        "urls": " || ".join(all_urls),
        "url_count_raw": len(all_urls),
        "html_tag_count": html_info["html_tag_count"],
        "img_tag_count": html_info["img_tag_count"],
        "form_tag_count": html_info["form_tag_count"],
        "script_tag_count": html_info["script_tag_count"],
        "iframe_tag_count": html_info["iframe_tag_count"],
        "style_tag_count": html_info["style_tag_count"],
        "table_tag_count": html_info["table_tag_count"],
        "hidden_text_signals": html_info["hidden_text_signals"],
        "anchor_mismatch_count": html_info["anchor_mismatch_count"],
        "is_multipart": int(is_multipart),
        "attachment_count": int(attachment_count),
        "received_hops": int(received_hops),
        "header_count": int(header_count),
        "missing_message_id": int(missing_message_id),
        "missing_date_header": int(missing_date_header),
        "has_x_mailer": 1 if x_mailer else 0,
        "has_list_unsubscribe": int(has_list_unsubscribe),
        "dedup_hash": dedup_key,
    }


def build_spamassassin_dataset(force_rebuild: bool = False) -> pd.DataFrame:
    """Parse all SpamAssassin raw RFC-822 files into a deduplicated multi-view parquet dataset."""
    out_path = PROCESSED_DATA_DIR / "spamassassin_multiview.parquet"
    if out_path.exists() and not force_rebuild:
        logger.info("Loading cached processed dataset: %s", out_path)
        return pd.read_parquet(out_path)

    sa_dir = RAW_DATA_DIR / "spamassassin"
    records: list[dict[str, Any]] = []
    for subset, meta in SPAMASSASSIN_ARCHIVES.items():
        subset_dir = sa_dir / subset
        if not subset_dir.exists():
            raise FileNotFoundError(f"Missing SpamAssassin subset directory: {subset_dir}")
        files = sorted(p for p in subset_dir.iterdir() if p.is_file())
        logger.info("Parsing %d emails from SpamAssassin/%s ...", len(files), subset)
        for fp in files:
            try:
                raw = fp.read_bytes()
                rec = parse_raw_email_bytes(
                    raw,
                    label=meta["label"],
                    subset=subset,
                    source_id=f"{subset}/{fp.name}",
                )
                records.append(rec)
            except Exception as exc:
                logger.debug("Skipped %s due to parse error: %s", fp.name, exc)

    df = pd.DataFrame(records)
    raw_count = len(df)
    # Remove empty-content anomalies and exact duplicate email bodies BEFORE any train/test split
    df = df[(df["subject"].str.len() + df["body_text"].str.len()) > 5].copy()
    df = df.drop_duplicates(subset=["dedup_hash"]).reset_index(drop=True)
    logger.info(
        "SpamAssassin parsed: %d raw -> %d clean deduplicated (Spam=%d, Ham=%d)",
        raw_count,
        len(df),
        int((df["label"] == 1).sum()),
        int((df["label"] == 0).sum()),
    )
    df.to_parquet(out_path, index=False)
    return df


def build_enron_dataset(max_samples: int = 4000, force_rebuild: bool = False) -> pd.DataFrame | None:
    """Parse Enron-Spam CSV into the same multi-view schema for cross-dataset generalization."""
    out_path = PROCESSED_DATA_DIR / "enron_multiview.parquet"
    if out_path.exists() and not force_rebuild:
        return pd.read_parquet(out_path)

    csv_path = RAW_DATA_DIR / "enron" / "enron_spam_data.csv"
    if not csv_path.exists():
        logger.warning("Enron-Spam CSV not found at %s", csv_path)
        return None

    raw_df = pd.read_csv(csv_path)
    # Identify columns robustly
    cols = {c.lower().strip(): c for c in raw_df.columns}
    subj_col = cols.get("subject")
    msg_col = cols.get("message") or cols.get("text") or cols.get("body")
    lbl_col = cols.get("spam/ham") or cols.get("label") or cols.get("spam")

    if not msg_col or not lbl_col:
        logger.warning("Unexpected Enron-Spam columns: %s", list(raw_df.columns))
        return None

    raw_df = raw_df.dropna(subset=[lbl_col]).copy()
    raw_df["label_num"] = raw_df[lbl_col].astype(str).str.lower().str.strip().map(
        {"spam": 1, "1": 1, "ham": 0, "0": 0}
    )
    raw_df = raw_df.dropna(subset=["label_num"]).copy()
    raw_df["label_num"] = raw_df["label_num"].astype(int)

    # Stratified subsample for fast reproducible cross-dataset benchmark
    if len(raw_df) > max_samples:
        half = max_samples // 2
        spam_sub = raw_df[raw_df["label_num"] == 1].sample(
            n=min(half, int((raw_df["label_num"] == 1).sum())), random_state=42
        )
        ham_sub = raw_df[raw_df["label_num"] == 0].sample(
            n=min(half, int((raw_df["label_num"] == 0).sum())), random_state=42
        )
        raw_df = pd.concat([spam_sub, ham_sub], ignore_index=True)

    records = []
    for idx, row in raw_df.iterrows():
        subj = str(row[subj_col]) if subj_col and pd.notna(row[subj_col]) else ""
        body = str(row[msg_col]) if pd.notna(row[msg_col]) else ""
        # Check if Enron text embeds an email address for sender heuristic
        sender_match = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", body[:400])
        sender_raw = sender_match.group(0) if sender_match else ""
        rec = build_email_record(
            subject=subj,
            body_text=body,
            sender_raw=sender_raw,
            received_hops=2,
            header_count=8,
            label=int(row["label_num"]),
            subset="enron",
            source_id=f"enron/{idx}",
        )
        records.append(rec)

    df = pd.DataFrame(records)
    df = df[(df["subject"].str.len() + df["body_text"].str.len()) > 5].copy()
    df = df.drop_duplicates(subset=["dedup_hash"]).reset_index(drop=True)
    logger.info(
        "Enron-Spam parsed: %d emails (Spam=%d, Ham=%d)",
        len(df),
        int((df["label"] == 1).sum()),
        int((df["label"] == 0).sum()),
    )
    df.to_parquet(out_path, index=False)
    return df
