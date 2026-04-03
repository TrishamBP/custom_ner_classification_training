from __future__ import annotations

"""
visualization.py — Dataset inspection and length analysis utilities.

Used to understand each data source before training:
  - Text length distributions (char + word)
  - Label distributions (single-label and multi-label)
  - Cross-source comparison table

Plots are saved as PNG files (Agg backend — no display required).
All functions degrade gracefully if matplotlib is unavailable.
"""

import logging
import os
from collections import Counter
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Length analysis
# ---------------------------------------------------------------------------

def analyze_lengths(df: pd.DataFrame, text_col: str, name: str) -> dict[str, Any]:
    """Compute character and word length statistics for a text column.

    Args:
        df:       Source DataFrame.
        text_col: Name of the column containing raw text.
        name:     Human-readable name of the dataset (used in logs).

    Returns:
        Dict with keys: name, rows, char_mean, char_median, char_p95,
        word_mean, word_median, word_p95.
    """
    texts = df[text_col].dropna().astype(str)

    char_lengths = texts.str.len()
    word_lengths = texts.str.split().str.len()

    stats: dict[str, Any] = {
        "name":        name,
        "rows":        len(texts),
        "char_mean":   round(char_lengths.mean(), 1),
        "char_median": round(char_lengths.median(), 1),
        "char_p95":    round(char_lengths.quantile(0.95), 1),
        "word_mean":   round(word_lengths.mean(), 1),
        "word_median": round(word_lengths.median(), 1),
        "word_p95":    round(word_lengths.quantile(0.95), 1),
    }

    log.info(
        "%s — rows=%d | words mean=%.1f median=%.1f p95=%.1f",
        name, stats["rows"],
        stats["word_mean"], stats["word_median"], stats["word_p95"],
    )
    return stats


# ---------------------------------------------------------------------------
# Dataset inspection
# ---------------------------------------------------------------------------

def inspect_dataset(
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    name: str,
    n_samples: int = 3,
) -> None:
    """Print shape, sample texts, and label distribution for a dataset.

    Handles both single-label (int/str) and multi-label (List[str]) columns.

    Args:
        df:        Source DataFrame.
        text_col:  Column containing raw text.
        label_col: Column containing labels (int, str, or List[str]).
        name:      Human-readable dataset name.
        n_samples: Number of sample rows to print.
    """
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"  Shape : {df.shape}")

    print(f"\n  Sample texts ({n_samples} rows):")
    for i, row in df.head(n_samples).iterrows():
        text = str(row[text_col])[:120]
        label = row[label_col]
        print(f"    [{i}] {text!r}")
        print(f"        label={label}")

    print(f"\n  Label distribution:")
    sample = df[label_col].dropna()

    # Detect multi-label (List[str]) vs single-label (int / str)
    first = sample.iloc[0] if len(sample) else None
    if isinstance(first, list):
        # Flatten all label lists and count
        all_labels: list[str] = [lbl for row in sample for lbl in row]
        counter = Counter(all_labels)
        total = len(sample)
        for lbl, cnt in sorted(counter.items(), key=lambda x: -x[1])[:20]:
            pct = 100.0 * cnt / total
            print(f"    {lbl:<20} {cnt:>6}  ({pct:.1f}% of docs)")
    else:
        counter_single = Counter(sample.astype(str))
        total = len(sample)
        for lbl, cnt in sorted(counter_single.items(), key=lambda x: -x[1])[:20]:
            pct = 100.0 * cnt / total
            print(f"    {lbl:<20} {cnt:>6}  ({pct:.1f}%)")


# ---------------------------------------------------------------------------
# Cross-source comparison
# ---------------------------------------------------------------------------

def compare_datasets(stats_list: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a side-by-side comparison DataFrame from analyze_lengths outputs.

    Args:
        stats_list: List of dicts returned by analyze_lengths().

    Returns:
        DataFrame with one row per dataset and columns for all metrics.
    """
    return pd.DataFrame(stats_list).set_index("name")


# ---------------------------------------------------------------------------
# Plot distributions
# ---------------------------------------------------------------------------

def plot_distributions(df: pd.DataFrame, text_col: str, name: str) -> None:
    """Save char-length and word-length histograms as PNG files.

    Uses the Agg backend so no display / GUI is needed.
    Silently skips if matplotlib is not installed.

    Args:
        df:       Source DataFrame.
        text_col: Column containing raw text.
        name:     Dataset name (used in title and filename).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not available — skipping plots for %s", name)
        return

    texts = df[text_col].dropna().astype(str)
    char_lengths = texts.str.len()
    word_lengths = texts.str.split().str.len()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"{name} — Text Length Distribution", fontsize=13)

    axes[0].hist(char_lengths, bins=60, color="steelblue", edgecolor="white")
    axes[0].set_title("Character Length")
    axes[0].set_xlabel("Characters")
    axes[0].set_ylabel("Count")

    axes[1].hist(word_lengths, bins=60, color="darkorange", edgecolor="white")
    axes[1].set_title("Word Count")
    axes[1].set_xlabel("Words")
    axes[1].set_ylabel("Count")

    plt.tight_layout()

    os.makedirs("results", exist_ok=True)
    safe_name = name.lower().replace(" ", "_")
    out_path = os.path.join("results", f"{safe_name}_lengths.png")
    plt.savefig(out_path, dpi=100)
    plt.close(fig)
    log.info("Saved plot: %s", out_path)


# ---------------------------------------------------------------------------
# Full analysis runner
# ---------------------------------------------------------------------------

def run_full_analysis() -> None:
    """Run length analysis and inspection on all data sources.

    Loads AG News, Reuters, and Kaggle (if available), prints per-source
    inspection reports, and prints a cross-source comparison table.
    """
    import os
    from dotenv import load_dotenv

    load_dotenv()
    os.environ.setdefault("KAGGLE_USERNAME", os.getenv("KAGGLE_USERNAME", ""))
    os.environ.setdefault("KAGGLE_KEY", os.getenv("KAGGLE_KEY", ""))

    from src.data.loader import load_ag_news, load_reuters, load_kaggle_news

    ag = load_ag_news()
    reuters_df = load_reuters()
    kaggle_df = load_kaggle_news()

    inspect_dataset(ag, "text", "label", "AG News")
    inspect_dataset(reuters_df, "text", "labels", "Reuters")
    if not kaggle_df.empty:
        inspect_dataset(kaggle_df, "headline", "category", "Kaggle")

    stats = [
        analyze_lengths(ag, "text", "AG News"),
        analyze_lengths(reuters_df, "text", "Reuters"),
    ]
    if not kaggle_df.empty:
        stats.append(analyze_lengths(kaggle_df, "headline", "Kaggle"))

    print("\n" + "="*60)
    print("  Cross-source comparison")
    print("="*60)
    print(compare_datasets(stats).to_string())

    plot_distributions(ag, "text", "AG News")
    plot_distributions(reuters_df, "text", "Reuters")
    if not kaggle_df.empty:
        plot_distributions(kaggle_df, "headline", "Kaggle")


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )
    run_full_analysis()
