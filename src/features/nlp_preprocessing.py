"""Advanced NLP preprocessing, normalization, and suspicious linguistic pattern analyzers."""
from __future__ import annotations

import html
import re
import unicodedata
from functools import lru_cache

from src.config import DECEPTIVE_TERMS, PROMOTIONAL_TERMS, URGENCY_TERMS

# Fallback stopwords if NLTK data is unavailable
FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
    "were", "will", "with", "this", "but", "they", "have", "had", "what",
    "when", "where", "who", "which", "why", "how", "all", "each", "she",
    "do", "does", "did", "we", "you", "your", "our", "or", "if", "so",
}

LEET_MAP = str.maketrans({
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
    "!": "i",
})

URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
CURRENCY_PATTERN = re.compile(r"[$€£¥₹]\s*\d[\d,.]*|\b\d[\d,.]*\s*(?:usd|dollars|eur|gbp|pounds)\b", re.IGNORECASE)
ZERO_WIDTH_PATTERN = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
SPACED_LETTERS_PATTERN = re.compile(r"(?<!\w)([a-zA-Z])(?:\s+([a-zA-Z])){2,}(?!\w)")


@lru_cache(maxsize=1)
def _get_stopwords() -> set[str]:
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except Exception:
        return FALLBACK_STOPWORDS


@lru_cache(maxsize=1)
def _get_lemmatizer():
    try:
        from nltk.stem import WordNetLemmatizer
        lem = WordNetLemmatizer()
        lem.lemmatize("running")
        return lem
    except Exception:
        return None


def deobfuscate_text(text: str) -> str:
    """Normalize common spam obfuscation tricks (zero-width chars, unicode lookalikes, spaced letters)."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", html.unescape(text))
    text = ZERO_WIDTH_PATTERN.sub("", text)

    # Collapse single-letter spaced obfuscations like "u r g e n t" -> "urgent"
    def _collapse_spaced(match: re.Match) -> str:
        return re.sub(r"\s+", "", match.group(0))

    text = SPACED_LETTERS_PATTERN.sub(_collapse_spaced, text)
    return text


def normalize_for_tfidf(text: str, remove_stopwords: bool = True, lemmatize: bool = True) -> str:
    """Clean and normalize email text while preserving meaningful security placeholder tokens."""
    if not text:
        return ""
    text = deobfuscate_text(text)
    text = URL_PATTERN.sub(" __url__ ", text)
    text = EMAIL_PATTERN.sub(" __email__ ", text)
    text = CURRENCY_PATTERN.sub(" __money__ ", text)
    text = text.lower()
    # Normalize words with embedded leetspeak (e.g. "fr33", "c@sh", "v1agra")
    tokens = re.findall(r"__[a-z]+__|[a-z0-9@$!']+", text)
    sw = _get_stopwords() if remove_stopwords else set()
    lem = _get_lemmatizer() if lemmatize else None

    cleaned: list[str] = []
    for tok in tokens:
        if tok.startswith("__") and tok.endswith("__"):
            cleaned.append(tok)
            continue
        # Apply leetspeak restoration only if token mixes letters and leet chars
        if any(c.isalpha() for c in tok) and any(c in "013457@$!" for c in tok):
            tok = tok.translate(LEET_MAP)
        tok = re.sub(r"[^a-z]", "", tok)
        if len(tok) < 2:
            continue
        if remove_stopwords and tok in sw:
            continue
        if lem is not None:
            tok = lem.lemmatize(tok)
        cleaned.append(tok)
    return " ".join(cleaned)


def analyze_linguistic_patterns(subject: str, body: str) -> dict:
    """Detect urgency, promotional, and deceptive wording patterns and return matched phrases."""
    raw = deobfuscate_text(f"{subject} {body}").lower()
    # Also prepare leetspeak-normalized version so obfuscated triggers are still caught
    words = raw.split()
    norm_words = [
        w.translate(LEET_MAP) if (any(c.isalpha() for c in w) and any(c in "013457@$!" for c in w)) else w
        for w in words
    ]
    searchable = f"{raw} {' '.join(norm_words)}"

    def _find_matches(lexicon: set[str]) -> list[str]:
        found = []
        for term in lexicon:
            if " " in term:
                if term in searchable:
                    found.append(term)
            else:
                if re.search(rf"\b{re.escape(term)}\b", searchable):
                    found.append(term)
        return sorted(set(found))

    urgency_hits = _find_matches(URGENCY_TERMS)
    promo_hits = _find_matches(PROMOTIONAL_TERMS)
    deception_hits = _find_matches(DECEPTIVE_TERMS)

    word_count = max(len(words), 1)
    scale = 100.0 / max(word_count, 20)

    return {
        "urgency_hits": urgency_hits,
        "promo_hits": promo_hits,
        "deception_hits": deception_hits,
        "urgency_score": min(len(urgency_hits) * scale * 2.5, 10.0),
        "promo_score": min(len(promo_hits) * scale * 2.0, 10.0),
        "deception_score": min(len(deception_hits) * scale * 2.5, 10.0),
    }
