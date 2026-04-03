from __future__ import annotations

"""
loader.py — Raw data loaders for all three classification data sources.

Each loader returns a pandas DataFrame with a consistent schema so that
preprocessing.py can treat them uniformly.

Sources
-------
- AG News        : HuggingFace Hub  (ag_news)
- Reuters        : NLTK corpus      (reuters)
- Kaggle News    : Local JSON file  (News_Category_Dataset_v3.json)
                   Falls back to Kaggle API download if file is missing.
                   Returns an empty DataFrame if unavailable — pipeline
                   continues with just AG News + Reuters.
"""

import logging
import os
from pathlib import Path

import pandas as pd

from src.config import KAGGLE_DATA_PATH

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# AG News
# ---------------------------------------------------------------------------

def load_ag_news() -> pd.DataFrame:
    """Load AG News from HuggingFace Hub.

    Returns:
        DataFrame with columns [text, label] where label is an int
        (0=World, 1=Sports, 2=Business, 3=Sci/Tech).
    """
    from datasets import load_dataset  # lazy import — heavy library

    log.info("Loading AG News from HuggingFace Hub ...")
    ds = load_dataset("ag_news", split="train+test", trust_remote_code=False)
    df = ds.to_pandas()[["text", "label"]]
    log.info("AG News loaded: %d rows", len(df))
    return df


# ---------------------------------------------------------------------------
# Reuters
# ---------------------------------------------------------------------------

def load_reuters() -> pd.DataFrame:
    """Load Reuters corpus via NLTK.

    Downloads the corpus on first call (stored in ~/nltk_data).

    Returns:
        DataFrame with columns [text, labels] where labels is List[str]
        of Reuters category strings (e.g. ["crude", "trade"]).
    """
    import nltk

    # Download corpus data silently if not already present
    nltk.download("reuters", quiet=True)
    nltk.download("punkt", quiet=True)

    from nltk.corpus import reuters

    log.info("Loading Reuters corpus ...")
    rows: list[dict] = []
    for file_id in reuters.fileids():
        text = reuters.raw(file_id).strip()
        labels = list(reuters.categories(file_id))
        if text:
            rows.append({"text": text, "labels": labels})

    df = pd.DataFrame(rows, columns=["text", "labels"])
    log.info("Reuters loaded: %d documents", len(df))
    return df


# ---------------------------------------------------------------------------
# Kaggle News Category Dataset
# ---------------------------------------------------------------------------

def _attempt_kaggle_download(dest_path: Path) -> bool:
    """Try to download the Kaggle dataset using the Kaggle CLI.

    Reads KAGGLE_USERNAME and KAGGLE_KEY from environment (loaded from .env
    by the caller).  Returns True on success, False on any failure.
    """
    import subprocess

    username = os.environ.get("KAGGLE_USERNAME", "")
    key = os.environ.get("KAGGLE_KEY", "")

    if not username or not key:
        log.warning("KAGGLE_USERNAME / KAGGLE_KEY not set — skipping download.")
        return False

    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        log.info("Downloading Kaggle dataset to %s ...", dest_path.parent)

        env = {**os.environ, "KAGGLE_USERNAME": username, "KAGGLE_KEY": key}
        result = subprocess.run(
            [
                "kaggle", "datasets", "download",
                "-d", "rmisra/news-category-dataset",
                "-p", str(dest_path.parent),
                "--unzip",
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        if result.returncode != 0:
            log.warning("Kaggle CLI error: %s", result.stderr.strip())
            return False

        log.info("Kaggle download complete.")
        return True

    except FileNotFoundError:
        log.warning("kaggle CLI not found — install with: uv add kaggle")
        return False
    except Exception as exc:
        log.warning("Kaggle download failed (%s) — will skip Kaggle source.", exc)
        return False


def load_kaggle_news(json_path: str = KAGGLE_DATA_PATH) -> pd.DataFrame:
    """Load the Kaggle News Category Dataset from a local JSON file.

    If the file does not exist, attempts a download via the Kaggle API.
    Returns an **empty** DataFrame if the file is still unavailable so the
    rest of the pipeline can proceed without it.

    Args:
        json_path: Path to the local News_Category_Dataset_v3.json file.

    Returns:
        DataFrame with columns [headline, category], or empty DataFrame.
    """
    dest = Path(json_path)

    if not dest.exists():
        log.warning("Kaggle file not found at %s — attempting download ...", dest)
        success = _attempt_kaggle_download(dest)
        if not success or not dest.exists():
            log.warning("Kaggle dataset unavailable — skipping this source.")
            return pd.DataFrame(columns=["headline", "category"])

    log.info("Loading Kaggle news from %s ...", dest)
    # The file is JSONL (one JSON object per line), not a JSON array
    df = pd.read_json(dest, lines=True)

    if "headline" not in df.columns or "category" not in df.columns:
        log.warning(
            "Kaggle file missing expected columns. Found: %s", list(df.columns)
        )
        return pd.DataFrame(columns=["headline", "category"])

    df = df[["headline", "category"]].dropna()
    log.info("Kaggle news loaded: %d rows", len(df))
    return df


# ---------------------------------------------------------------------------
# Combined loader
# ---------------------------------------------------------------------------

def load_all_sources() -> dict[str, pd.DataFrame]:
    """Load all three data sources and return as a named dict.

    Returns:
        {
            "ag_news": DataFrame[text, label],
            "reuters": DataFrame[text, labels],
            "kaggle":  DataFrame[headline, category],  # may be empty
        }
    """
    sources = {
        "ag_news": load_ag_news(),
        "reuters": load_reuters(),
        "kaggle":  load_kaggle_news(),
    }
    for name, df in sources.items():
        log.info("Source %-10s : %d rows", name, len(df))
    return sources


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )

    ag = load_ag_news()
    print(f"\nAG News shape : {ag.shape}")
    print(ag.head(2).to_string())

    reuters_df = load_reuters()
    print(f"\nReuters shape : {reuters_df.shape}")
    print(f"Sample labels : {reuters_df['labels'].iloc[0]}")

    kaggle_df = load_kaggle_news()
    if kaggle_df.empty:
        print("\nKaggle : not available (skipped)")
    else:
        print(f"\nKaggle shape  : {kaggle_df.shape}")
        print(kaggle_df.head(2).to_string())
