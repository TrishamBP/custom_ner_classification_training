from __future__ import annotations

"""
config.py — Central configuration for the Energy Intelligence text classifier.

All hyperparameters, label definitions, data-source mappings, and path constants
live here so every other module imports from a single source of truth.
"""

import os

# ---------------------------------------------------------------------------
# Model identifiers
# ---------------------------------------------------------------------------

# NER-trained DistilBERT encoder on HuggingFace (encoder weights reused)
BASE_MODEL: str = "QuantBridge/energy-intelligence-multitask-custom-ner"

# Fallback if the org model is unreachable
FALLBACK_MODEL: str = "distilbert-base-uncased"

# Where the trained classifier will be pushed
HF_PUSH_REPO: str = "Quantbridge/energy-news-classifier-ner-multitask"

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Local directory to save trained model checkpoints
OUTPUT_DIR: str = "energy_news_classifier_ner"

# Local path where the Kaggle JSON file is expected (or will be downloaded to)
KAGGLE_DATA_PATH: str = os.path.join("news_data", "News_Category_Dataset_v3.json")

# ---------------------------------------------------------------------------
# Label space  (10-class multi-label)
# ---------------------------------------------------------------------------

FINAL_LABELS: list[str] = [
    "energy",       # Oil, gas, renewables, power grid
    "politics",     # Government policy, elections, sanctions
    "trade",        # Import/export, tariffs, trade agreements
    "stocks",       # Stock market, equity movements
    "regulation",   # Regulatory changes, compliance
    "shipping",     # Maritime, supply chain logistics
    "macro",        # Macroeconomics, GDP, inflation, central banks
    "business",     # Corporate earnings, M&A, business operations
    "technology",   # Tech developments, innovation
    "risk",         # Risk events, crises, geopolitical tension
]

NUM_LABELS: int = len(FINAL_LABELS)

# Bidirectional label ↔ id mappings (used by model config and collator)
LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(FINAL_LABELS)}
ID2LABEL: dict[int, str] = {idx: label for idx, label in enumerate(FINAL_LABELS)}

# ---------------------------------------------------------------------------
# Data source: AG News
# ---------------------------------------------------------------------------
# HuggingFace dataset "ag_news"
# Raw label integers: 0=World, 1=Sports, 2=Business, 3=Sci/Tech

AG_VALID_LABELS: list[int] = [0, 2, 3]   # Drop 1 (Sports)

AG_MAPPING: dict[int, str] = {
    0: "macro",
    2: "business",
    3: "technology",
}

# ---------------------------------------------------------------------------
# Data source: Reuters (NLTK corpus)
# ---------------------------------------------------------------------------
# Each document carries a List[str] of category strings.

REUTERS_VALID_LABELS: list[str] = [
    "crude", "gas", "ship", "trade", "money-fx", "interest", "earn", "acq",
]

REUTERS_MAPPING: dict[str, str] = {
    "crude":    "energy",
    "gas":      "energy",
    "ship":     "shipping",
    "trade":    "trade",
    "money-fx": "macro",
    "interest": "macro",
    "earn":     "business",
    "acq":      "business",
}

# ---------------------------------------------------------------------------
# Data source: Kaggle News Category Dataset
# ---------------------------------------------------------------------------
# JSON file: headline + category columns

KAGGLE_VALID_CATEGORIES: list[str] = [
    "POLITICS",
    "BUSINESS",
    "TECH",
    "WORLD NEWS",
]

KAGGLE_MAPPING: dict[str, str] = {
    "POLITICS":   "politics",
    "BUSINESS":   "business",
    "TECH":       "technology",
    "WORLD NEWS": "macro",
}

# ---------------------------------------------------------------------------
# Training hyperparameters  (optimised for Lightning.ai T4 GPU, 16 GB VRAM)
# ---------------------------------------------------------------------------

MAX_LENGTH: int   = 128
EPOCHS: int       = 10
TRAIN_BATCH: int  = 32    # T4 handles this comfortably at seq_len=128
EVAL_BATCH: int   = 64
LR: float         = 2e-5
WARMUP_STEPS: int = 500
WEIGHT_DECAY: float = 0.01
MAX_GRAD_NORM: float = 1.0
LOGGING_STEPS: int  = 50
SAVE_TOTAL_LIMIT: int = 2
SEED: int           = 42

# fp16, pin_memory, and num_workers are resolved at runtime based on CUDA availability
# (True / 2 workers on GPU  →  False / 0 workers on CPU)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Labels : {FINAL_LABELS}")
    print(f"Count  : {NUM_LABELS}")
    print(f"Model  : {BASE_MODEL}")
    print(f"LABEL2ID sample: energy={LABEL2ID['energy']}, risk={LABEL2ID['risk']}")
    print(f"ID2LABEL sample: 0={ID2LABEL[0]}, 9={ID2LABEL[9]}")
