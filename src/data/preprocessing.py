from __future__ import annotations

"""
preprocessing.py — Filter, label-encode, merge, and split all data sources.

Each source comes in with its own raw label format:
  - AG News  : single int label (0-3)
  - Reuters  : List[str] of category strings
  - Kaggle   : single str category

This module:
  1. Filters out irrelevant categories (sports, entertainment, etc.)
  2. Maps raw labels → FINAL_LABELS strings
  3. Multi-hot encodes into a fixed-length binary vector (len=NUM_LABELS)
  4. Merges all sources into a single DataFrame
  5. Splits 80 / 10 / 10  (train / val / test)
"""

import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    AG_MAPPING,
    AG_VALID_LABELS,
    KAGGLE_MAPPING,
    KAGGLE_VALID_CATEGORIES,
    LABEL2ID,
    NUM_LABELS,
    REUTERS_MAPPING,
    REUTERS_VALID_LABELS,
    SEED,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Label encoding
# ---------------------------------------------------------------------------

def encode_labels(label_list: list[str]) -> list[float]:
    """Convert a list of label strings into a multi-hot float vector.

    Unknown labels are silently ignored so that partial mappings don't crash.

    Args:
        label_list: e.g. ["energy", "macro"]

    Returns:
        Binary list of length NUM_LABELS, e.g. [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    """
    vector = [0.0] * NUM_LABELS
    for label in label_list:
        idx = LABEL2ID.get(label)
        if idx is not None:
            vector[idx] = 1.0
    return vector


# ---------------------------------------------------------------------------
# Per-source filters
# ---------------------------------------------------------------------------

def filter_ag_news(df: pd.DataFrame) -> pd.DataFrame:
    """Filter AG News to relevant categories and encode labels.

    Keeps labels in AG_VALID_LABELS (World=0, Business=2, Sci/Tech=3).
    Drops Sports (label=1).

    Args:
        df: Raw AG News DataFrame with columns [text, label].

    Returns:
        Filtered DataFrame with columns [text, labels_encoded].
    """
    before = len(df)
    df = df[df["label"].isin(AG_VALID_LABELS)].copy()
    after = len(df)
    log.info("AG News filter: %d → %d rows (dropped %d)", before, after, before - after)

    # Map int label → single FINAL_LABEL string → encode to multi-hot vector
    df["labels_encoded"] = df["label"].map(
        lambda x: encode_labels([AG_MAPPING[x]])
    )
    return df[["text", "labels_encoded"]].reset_index(drop=True)


def filter_reuters(df: pd.DataFrame) -> pd.DataFrame:
    """Filter Reuters to relevant categories and encode labels.

    Keeps only documents that contain at least one label in REUTERS_VALID_LABELS.
    Maps each valid category to a FINAL_LABEL and builds a multi-hot vector
    (a single Reuters doc can map to multiple FINAL_LABELS).

    Args:
        df: Raw Reuters DataFrame with columns [text, labels (List[str])].

    Returns:
        Filtered DataFrame with columns [text, labels_encoded].
    """
    before = len(df)

    valid_set = set(REUTERS_VALID_LABELS)

    def _has_valid(labels: list[str]) -> bool:
        return any(lbl in valid_set for lbl in labels)

    df = df[df["labels"].apply(_has_valid)].copy()
    after = len(df)
    log.info("Reuters filter: %d → %d rows (dropped %d)", before, after, before - after)

    def _encode(labels: list[str]) -> list[float]:
        mapped = [
            REUTERS_MAPPING[lbl]
            for lbl in labels
            if lbl in REUTERS_MAPPING
        ]
        return encode_labels(mapped)

    df["labels_encoded"] = df["labels"].apply(_encode)
    return df[["text", "labels_encoded"]].reset_index(drop=True)


def filter_kaggle(df: pd.DataFrame) -> pd.DataFrame:
    """Filter Kaggle News Category dataset and encode labels.

    Handles the empty DataFrame case gracefully (returns empty DataFrame).

    Args:
        df: Raw Kaggle DataFrame with columns [headline, category].
            May be empty if Kaggle source was unavailable.

    Returns:
        Filtered DataFrame with columns [text, labels_encoded],
        or empty DataFrame if input was empty.
    """
    if df.empty:
        log.info("Kaggle source is empty — skipping.")
        return pd.DataFrame(columns=["text", "labels_encoded"])

    before = len(df)
    df = df[df["category"].isin(KAGGLE_VALID_CATEGORIES)].copy()
    after = len(df)
    log.info("Kaggle filter: %d → %d rows (dropped %d)", before, after, before - after)

    df["labels_encoded"] = df["category"].map(
        lambda x: encode_labels([KAGGLE_MAPPING[x]])
    )
    # Rename headline → text for a uniform schema
    df = df.rename(columns={"headline": "text"})
    return df[["text", "labels_encoded"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Merge and split
# ---------------------------------------------------------------------------

def merge_and_split(
    sources: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply all filters, merge sources, and split 80 / 10 / 10.

    Args:
        sources: Dict returned by load_all_sources():
                 {"ag_news": df, "reuters": df, "kaggle": df}

    Returns:
        (train_df, val_df, test_df) — each with columns [text, labels_encoded].
    """
    filtered_parts: list[pd.DataFrame] = []

    ag_filtered = filter_ag_news(sources["ag_news"])
    filtered_parts.append(ag_filtered)
    log.info("AG News after filter: %d rows", len(ag_filtered))

    reuters_filtered = filter_reuters(sources["reuters"])
    filtered_parts.append(reuters_filtered)
    log.info("Reuters after filter: %d rows", len(reuters_filtered))

    kaggle_filtered = filter_kaggle(sources.get("kaggle", pd.DataFrame()))
    if not kaggle_filtered.empty:
        filtered_parts.append(kaggle_filtered)
        log.info("Kaggle after filter: %d rows", len(kaggle_filtered))

    combined = pd.concat(filtered_parts, ignore_index=True)
    combined = combined.dropna(subset=["text", "labels_encoded"])
    combined = combined[combined["text"].str.strip().astype(bool)]
    log.info("Combined total: %d rows", len(combined))

    # First split: 80% train, 20% temp
    train_df, temp_df = train_test_split(
        combined, test_size=0.20, random_state=SEED, shuffle=True
    )
    # Second split: 50% of temp → val (10%), 50% → test (10%)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=SEED, shuffle=True
    )

    log.info(
        "Split → train=%d  val=%d  test=%d",
        len(train_df), len(val_df), len(test_df),
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import logging as _logging
    import os
    from dotenv import load_dotenv

    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )

    load_dotenv()
    os.environ.setdefault("KAGGLE_USERNAME", os.getenv("KAGGLE_USERNAME", ""))
    os.environ.setdefault("KAGGLE_KEY", os.getenv("KAGGLE_KEY", ""))

    from src.data.loader import load_all_sources

    sources = load_all_sources()
    train, val, test = merge_and_split(sources)
    print(f"\nTrain : {len(train)}")
    print(f"Val   : {len(val)}")
    print(f"Test  : {len(test)}")
    print(f"\nSample labels_encoded: {train.iloc[0]['labels_encoded']}")
    print(f"Sample text          : {train.iloc[0]['text'][:100]}")
