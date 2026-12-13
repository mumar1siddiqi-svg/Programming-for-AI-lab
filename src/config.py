"""Central configuration, paths, lexicons, and constants."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
RESULTS_DIR = ARTIFACTS_DIR / "results"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"

for _dir in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    DOCS_DIR,
]:
    _dir.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.15

# Real public SpamAssassin Public Corpus archives (RFC-822 full emails with headers, sender, HTML, URLs)
SPAMASSASSIN_ARCHIVES = {
    "easy_ham": {
        "url": "https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham.tar.bz2",
        "filename": "20030228_easy_ham.tar.bz2",
        "label": 0,
    },
    "hard_ham": {
        "url": "https://spamassassin.apache.org/old/publiccorpus/20030228_hard_ham.tar.bz2",
        "filename": "20030228_hard_ham.tar.bz2",
        "label": 0,
    },
    "spam": {
        "url": "https://spamassassin.apache.org/old/publiccorpus/20030228_spam.tar.bz2",
        "filename": "20030228_spam.tar.bz2",
        "label": 1,
    },
    "spam_2": {
        "url": "https://spamassassin.apache.org/old/publiccorpus/20050311_spam_2.tar.bz2",
        "filename": "20050311_spam_2.tar.bz2",
        "label": 1,
    },
}

# Real public Enron-Spam dataset for cross-dataset generalization testing
ENRON_SPAM_URLS = [
    "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.zip",
    "https://github.com/MWiechmann/enron_spam_data/raw/master/enron_spam_data.zip",
]

# Linguistic & Security Lexicons (Dimension 1 & Dimension 2)
URGENCY_TERMS = {
    "urgent", "immediately", "asap", "act now", "limited time", "expires",
    "expire", "final notice", "last chance", "deadline", "hurry", "instant",
    "right now", "today only", "warning", "suspended", "suspend", "verify now",
    "action required", "confirm immediately", "within 24 hours", "locked",
    "unauthorized", "compromised", "alert", "attention", "important notice",
}

PROMOTIONAL_TERMS = {
    "free", "winner", "won", "prize", "cash", "bonus", "discount", "offer",
    "deal", "save", "cheap", "lowest price", "guarantee", "guaranteed",
    "million", "dollars", "credit", "loan", "mortgage", "invest", "investment",
    "profit", "income", "earn", "rich", "luxury", "promo", "promotion",
    "coupon", "voucher", "jackpot", "lottery", "reward", "gift", "claim",
    "subscribe", "unsubscribe", "order now", "buy now", "click here",
    "special offer", "risk free", "no obligation", "100% free", "congratulations",
}

DECEPTIVE_TERMS = {
    "password", "account", "login", "log in", "sign in", "verify", "confirm",
    "credentials", "bank", "banking", "paypal", "wire transfer", "ssn",
    "social security", "billing", "invoice", "payment", "update your",
    "click below", "click the link", "security check", "reset your",
    "validate", "beneficiary", "inheritance", "prince", "confidential",
    "selected", "exclusive", "secret", "miracle", "weight loss", "viagra",
    "cialis", "pharmacy", "pills", "prescription", "crypto", "bitcoin",
}

SUSPICIOUS_TLDS = {
    "xyz", "top", "club", "info", "biz", "click", "link", "work", "gq",
    "ml", "ga", "cf", "tk", "pw", "cc", "ru", "cn", "su", "zip", "mov",
    "loan", "win", "bid", "trade", "download", "stream", "racing", "vip",
}

URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "bit.do", "mcaf.ee", "su.pr", "tiny.cc", "rb.gy", "cutt.ly",
    "shorturl.at", "rebrand.ly", "lnkd.in", "s.id",
}

FREE_EMAIL_PROVIDERS = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com",
    "live.com", "msn.com", "mail.com", "yandex.com", "protonmail.com",
    "icloud.com", "zoho.com", "gmx.com", "rediffmail.com", "qq.com",
}

VIEW_FEATURE_GROUPS = {
    "Text / NLP View": [
        "subject_len", "body_len", "word_count", "avg_word_len",
        "upper_ratio_subject", "upper_ratio_body",
        "excl_count_subject", "excl_count_body", "question_count",
        "digit_ratio_body", "currency_symbol_count",
        "urgency_score", "promo_score", "deception_score",
        "subject_missing", "subject_re_fwd", "all_caps_words_count",
        "non_ascii_ratio", "special_char_ratio",
    ],
    "Sender View": [
        "sender_missing", "sender_has_display_name", "sender_local_digit_ratio",
        "sender_local_len", "sender_domain_len", "sender_subdomain_count",
        "sender_is_free_mail", "sender_suspicious_tld", "reply_to_present",
        "reply_to_domain_mismatch", "return_path_mismatch",
        "sender_domain_has_digits", "sender_domain_hyphens",
    ],
    "URL View": [
        "url_count", "unique_url_domains", "has_ip_url", "has_shortener_url",
        "suspicious_tld_url_count", "max_url_len", "avg_url_len",
        "url_has_at_symbol", "url_query_param_count", "https_ratio",
        "url_to_word_ratio", "anchor_mismatch_count", "has_hex_obfuscated_url",
    ],
    "Structural View": [
        "has_html", "html_to_text_ratio", "html_tag_count", "img_tag_count",
        "form_tag_count", "script_tag_count", "iframe_tag_count",
        "style_tag_count", "table_tag_count", "hidden_text_signals",
        "is_multipart", "has_attachments", "attachment_count",
        "received_hops", "header_count", "missing_message_id",
        "missing_date_header", "has_x_mailer", "has_list_unsubscribe",
    ],
}

ALL_ENGINEERED_FEATURES = [
    feat for feats in VIEW_FEATURE_GROUPS.values() for feat in feats
]
