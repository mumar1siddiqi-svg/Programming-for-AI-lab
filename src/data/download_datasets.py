"""Download and extract real public email datasets (SpamAssassin & Enron-Spam)."""
from __future__ import annotations

import logging
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from src.config import ENRON_SPAM_URLS, RAW_DATA_DIR, SPAMASSASSIN_ARCHIVES

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _download_file(url: str, dest: Path, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        logger.info("Using cached file: %s", dest.name)
        return dest
    logger.info("Downloading %s -> %s", url, dest.name)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (ExplainableSpamResearch/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            out.write(chunk)
    logger.info("Saved %s (%.2f MB)", dest.name, dest.stat().st_size / (1024 * 1024))
    return dest


def download_spamassassin() -> Path:
    """Download and extract Apache SpamAssassin Public Corpus archives."""
    sa_dir = RAW_DATA_DIR / "spamassassin"
    sa_dir.mkdir(parents=True, exist_ok=True)

    for subset, meta in SPAMASSASSIN_ARCHIVES.items():
        archive_path = sa_dir / meta["filename"]
        extract_marker = sa_dir / f".extracted_{subset}"
        if extract_marker.exists():
            logger.info("SpamAssassin subset '%s' already extracted.", subset)
            continue

        _download_file(meta["url"], archive_path)
        logger.info("Extracting %s ...", archive_path.name)
        target_dir = sa_dir / subset
        target_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:bz2") as tar:
            members = [m for m in tar.getmembers() if m.isfile() and not m.name.endswith("cmds")]
            for m in members:
                # Flatten into subset directory cleanly with safe filename
                safe_name = Path(m.name).name
                if not safe_name or safe_name.startswith("."):
                    continue
                src_f = tar.extractfile(m)
                if src_f is not None:
                    (target_dir / safe_name).write_bytes(src_f.read())
        extract_marker.write_text("ok", encoding="utf-8")
        logger.info("Extracted %d emails into %s", len(list(target_dir.iterdir())), target_dir)

    return sa_dir


def download_enron_spam() -> Path | None:
    """Download Enron-Spam CSV dataset for cross-dataset generalization testing."""
    enron_dir = RAW_DATA_DIR / "enron"
    enron_dir.mkdir(parents=True, exist_ok=True)
    csv_path = enron_dir / "enron_spam_data.csv"
    if csv_path.exists() and csv_path.stat().st_size > 1024:
        logger.info("Using cached Enron-Spam CSV: %s", csv_path)
        return csv_path

    zip_path = enron_dir / "enron_spam_data.zip"
    downloaded = False
    for url in ENRON_SPAM_URLS:
        try:
            _download_file(url, zip_path, timeout=90)
            downloaded = True
            break
        except Exception as exc:
            logger.warning("Failed to download from %s: %s", url, exc)

    if not downloaded:
        logger.warning("Could not download Enron-Spam dataset.")
        return None

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.lower().endswith(".csv"):
                csv_path.write_bytes(zf.read(member))
                logger.info("Extracted Enron-Spam CSV: %s", csv_path)
                return csv_path

    return None


def download_nltk_resources() -> None:
    """Download lightweight NLTK corpora used for preprocessing."""
    import nltk

    for pkg in ["stopwords", "wordnet", "omw-1.4"]:
        try:
            nltk.download(pkg, quiet=True)
        except Exception as exc:
            logger.warning("Could not download NLTK package %s: %s", pkg, exc)


def main() -> None:
    download_nltk_resources()
    download_spamassassin()
    download_enron_spam()


if __name__ == "__main__":
    main()
