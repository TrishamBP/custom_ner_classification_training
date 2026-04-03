# CLAUDE.md — Energy Intelligence Text Classification Pipeline

> **For Claude Code**: Read this file completely before doing anything.
> Create files ONE AT A TIME. After each file, explain what you built,
> run the test command, and update README.md. Wait for user review before
> proceeding to the next step.

---

## 1. Project Context

This is the **text classification module** of the QuantBridge Energy Intelligence system.

### What already exists

We trained a **custom NER model** for energy + geopolitical entity extraction:

- Model on HuggingFace: `Quantbridge/energy-intelligence-multitask-custom-ner`
- Encoder: DistilBERT fine-tuned on ~10k energy/geopolitical NER samples
- Entity labels: COMPANY, COMMODITY, COUNTRY, LOCATION, INFRASTRUCTURE, MARKET, EVENT, ORGANIZATION, PERSON
- The encoder has learned rich representations of energy-domain text

### What we are building now

A **multi-label text classifier** that reuses the NER-trained encoder:

```
Quantbridge/energy-intelligence-multitask-custom-ner  (HuggingFace)
    │
    ├── DistilBERT encoder weights  ← REUSE THESE
    └── NER TokenClassification head  ← DISCARD
                │
                ▼
    AutoModelForSequenceClassification
        + ignore_mismatched_sizes=True
        + problem_type="multi_label_classification"
        + num_labels=10
                │
                ▼
    Fresh classification head (BCEWithLogitsLoss)
```

We are NOT training from scratch. We leverage the encoder's domain knowledge.

### Final objective

A system that can:

1. Extract entities (NER — done)
2. Classify article type (classification — this task)
3. Combine both into structured intelligence signals

Example: `"Russia cuts gas supply to Europe"` →

- NER: `Russia=COUNTRY`, `gas=COMMODITY`, `Europe=LOCATION`
- Classification: `energy`, `politics`, `macro`

---

## 2. Environment and Infrastructure

### Training: Lightning.ai T4 GPU (16 GB VRAM)

- Use fp16 for faster training
- Batch size 32 (T4 handles this comfortably at max_length=128)
- dataloader_num_workers=2, pin_memory=True
- Expected training time: ~15-25 min for 3 epochs

### Deployment: CPU

- Final model must work on CPU without any CUDA dependencies
- No fp16 at inference — standard float32
- Keep model lightweight (DistilBERT ~66M params)

### Auth and secrets

- `HF_TOKEN` lives in `.env` file in project root
- Use `python-dotenv` to load it
- Call `huggingface_hub.login(token=...)` before downloading models
- NEVER print or log the token

### Package management

- Use `uv` for dependency management
- `pyproject.toml` already exists — add dependencies there
- Run commands with `uv run python ...`

---

## 3. Classification Label Space

10-class **multi-label** classification. A single article can have multiple labels.

```python
FINAL_LABELS = [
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
```

---

## 4. Data Sources and Mappings

### Source 1: AG News (HuggingFace Hub: `ag_news`)

- Labels: 0=World, 1=Sports, 2=Business, 3=Sci/Tech
- **Filter**: Keep 0, 2, 3 — DROP 1 (Sports is irrelevant)
- **Mapping**: `{0: "macro", 2: "business", 3: "technology"}`

### Source 2: Reuters (NLTK `reuters` corpus)

- Multi-label: each doc has List[str] of categories
- **Filter**: Keep only `crude, gas, ship, trade, money-fx, interest, earn, acq`
- **Mapping**:
  - `crude, gas` → `"energy"`
  - `ship` → `"shipping"`
  - `trade` → `"trade"`
  - `money-fx, interest` → `"macro"`
  - `earn, acq` → `"business"`

### Source 3: Kaggle News Category Dataset (`rmisra/news-category-dataset`)

- Download via Kaggle API or skip if unavailable
- **Filter**: Keep only `POLITICS, BUSINESS, TECH, WORLD NEWS`
- **Mapping**: `{POLITICS: "politics", BUSINESS: "business", TECH: "technology", WORLD NEWS: "macro"}`
- **Text column**: `headline` (rename to `text`)

### Merge and split

- Concatenate all filtered sources into single DataFrame with `[text, labels_encoded]`
- Split: 80% train / 10% validation / 10% test (random_state=42)

---

## 5. Training Hyperparameters (T4 GPU optimised)

```
MAX_LENGTH         = 128
EPOCHS             = 3
TRAIN_BATCH        = 32         # T4 16GB handles this at seq_len=128
EVAL_BATCH         = 64
LR                 = 2e-5
WARMUP_STEPS       = 500
WEIGHT_DECAY       = 0.01
MAX_GRAD_NORM      = 1.0
LOGGING_STEPS      = 50
SAVE_TOTAL_LIMIT   = 2
SEED               = 42
FP16               = True on GPU, False on CPU
DATALOADER_WORKERS = 2 on GPU, 0 on CPU
PIN_MEMORY         = True on GPU, False on CPU
```

---

## 6. Key Technical Decisions (explain these in code comments)

1. **`ignore_mismatched_sizes=True`**: The NER model has a TokenClassification head with different output dimensions. This flag keeps the encoder and reinitialises only the classifier head.

2. **`problem_type="multi_label_classification"`**: Articles can belong to multiple categories simultaneously (e.g. "EU sanctions on Russian oil" = energy + politics + macro). This makes the model use BCEWithLogitsLoss internally.

3. **Custom `MultiLabelCollator`**: HuggingFace's `set_format("torch")` casts ALL tensors to int64 (Long). BCEWithLogitsLoss needs float32 labels. The collator pops labels before padding, then stacks them as float32. This fixes the "expected Float got Long" error.

4. **Labels stored as Python floats before collation**: Don't rely on `set_format` for label dtype. Store as `[float(x) for x in labels]` in the dataset, then the collator stacks to float32.

5. **Dataset filtering**: Sports/Entertainment/Lifestyle categories add noise and have zero overlap with energy intelligence. Removing them improves signal-to-noise ratio.

6. **`transformers` version compatibility**: The `eval_strategy` parameter name changed in v4.38+ (was `evaluation_strategy`). Handle both. Same for `processing_class` vs `tokenizer` in Trainer kwargs.

---

## 7. Folder Structure

```
custom_ner_classification_multitask/
├── .env                              # HF_TOKEN=hf_...  (already exists)
├── .gitignore                        # (already exists)
├── .python-version                   # (already exists)
├── pyproject.toml                    # (already exists — add deps here)
├── README.md                         # UPDATE AFTER EVERY STEP
├── CLAUDE.md                         # THIS FILE
│
├── gpu_train_classification.py       # Main entry point
│
├── src/
│   ├── __init__.py
│   ├── config.py                     # Constants, labels, hyperparams, mappings
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py                 # Load AG News, Reuters, Kaggle
│   │   ├── preprocessing.py          # Filter, map, encode, merge, split
│   │   ├── tokenization.py           # Tokenize with HF tokenizer into DatasetDict
│   │   └── visualization.py          # Length analysis, label distributions, plots
│   │
│   ├── model/
│   │   ├── __init__.py
│   │   ├── classifier.py             # Load NER encoder + attach cls head
│   │   └── collator.py               # MultiLabelCollator (float32 fix)
│   │
│   └── training/
│       ├── __init__.py
│       ├── metrics.py                # Multi-label F1, precision, recall
│       ├── trainer_args.py           # TrainingArguments factory
│       └── train.py                  # Orchestration: load, train, eval, save
│
└── scripts/
    └── push_to_hub.py                # Upload trained model to HF Hub
```

---

## 8. Step-by-Step Execution Plan

### STEP 1 — `src/config.py`

**Create**: `src/__init__.py` and `src/config.py`

**What config.py must contain**:

- All constants from Section 5 (hyperparameters)
- FINAL_LABELS, NUM_LABELS, LABEL2ID, ID2LABEL
- All filter lists and mappings from Section 4
- BASE_MODEL = `"Quantbridge/energy-intelligence-multitask-custom-ner"`
- FALLBACK_MODEL = `"distilbert-base-uncased"`
- OUTPUT_DIR, HF_PUSH_REPO = `"QuantBridge/energy-news-classifier"`
- KAGGLE_DATA_PATH

**Test**:

```bash
uv run python -c "from src.config import FINAL_LABELS, NUM_LABELS, BASE_MODEL; print(f'Labels: {FINAL_LABELS}'); print(f'Count: {NUM_LABELS}'); print(f'Model: {BASE_MODEL}')"
```

**Update README.md**: Add project overview, architecture description, label space table.

---

### STEP 2 — `src/data/loader.py`

**Create**: `src/data/__init__.py` and `src/data/loader.py`

**What loader.py must contain**:

- `load_ag_news()` → loads from HF Hub via `load_dataset("ag_news")`, returns DataFrame with [text, label]
- `load_reuters()` → downloads NLTK reuters corpus, iterates fileids, returns DataFrame with [text, labels] where labels is List[str]
- `load_kaggle_news(json_path)` → loads from local JSON, attempts Kaggle API download if missing, returns DataFrame with [headline, category]. Returns empty DataFrame if unavailable (graceful skip).
- `load_all_sources()` → calls all three, returns `dict[str, DataFrame]`
- Each function has proper logging (not print statements)
- Standalone test block in `if __name__ == "__main__"`

**Test**:

```bash
uv run python -c "from src.data.loader import load_ag_news; df = load_ag_news(); print(f'AG News: {df.shape}'); print(df.head(2))"
uv run python -c "from src.data.loader import load_reuters; df = load_reuters(); print(f'Reuters: {df.shape}'); print(df['labels'].iloc[0])"
```

**Update README.md**: Add data sources section with row counts.

---

### STEP 3 — `src/data/visualization.py`

**What it must contain**:

- `analyze_lengths(df, text_col, name)` → computes char/word length stats, returns dict, logs summary
- `inspect_dataset(df, text_col, label_col, name)` → prints shape, sample texts, label distribution (handles both single-label and multi-label)
- `compare_datasets(stats_list)` → builds comparison DataFrame
- `plot_distributions(df, text_col, name)` → matplotlib histograms (char + word length). Use `Agg` backend, save to PNG file. Gracefully skip if matplotlib unavailable.
- `run_full_analysis()` → runs everything on all sources, prints comparison table

**Test**:

```bash
uv run python -c "
from src.data.loader import load_ag_news, load_reuters
from src.data.visualization import analyze_lengths, compare_datasets
ag = load_ag_news()
r = load_reuters()
s1 = analyze_lengths(ag, 'text', 'AG News')
s2 = analyze_lengths(r, 'text', 'Reuters')
print(compare_datasets([s1, s2]).to_string(index=False))
"
```

**Update README.md**: Add dataset statistics table with word counts.

---

### STEP 4 — `src/data/preprocessing.py`

**What it must contain**:

- `encode_labels(label_list: list[str]) -> list[int]` — multi-hot encoding using LABEL2ID
- `filter_ag_news(df)` → filters to AG_VALID_LABELS, maps via AG_MAPPING, encodes. Returns [text, labels_encoded]
- `filter_reuters(df)` → filters rows with any REUTERS_VALID_LABELS, maps via REUTERS_MAPPING, encodes. Returns [text, labels_encoded]
- `filter_kaggle(df)` → filters to KAGGLE_VALID_CATEGORIES, maps, renames headline to text. Returns [text, labels_encoded]. Handles empty DataFrame gracefully.
- `merge_and_split(sources)` → applies all filters, concat, splits 80/10/10 using sklearn train_test_split with SEED. Returns (train_df, val_df, test_df).
- Log row counts at every filter step (before → after)

**Test**:

```bash
uv run python -c "
from src.data.loader import load_all_sources
from src.data.preprocessing import merge_and_split
sources = load_all_sources()
train, val, test = merge_and_split(sources)
print(f'Train: {len(train)}  Val: {len(val)}  Test: {len(test)}')
print(f'Sample labels_encoded: {train.iloc[0][\"labels_encoded\"]}')
"
```

**Update README.md**: Add preprocessing pipeline section with filtered counts.

---

### STEP 5 — `src/data/tokenization.py`

**What it must contain**:

- `load_tokenizer(model_name)` → loads AutoTokenizer from the model. **Must login to HF first** using token from .env.
- `build_tokenized_dataset(train_df, val_df, test_df, tokenizer, max_length)`:
  1. Convert DataFrames to HF Datasets (reset_index first!)
  2. Build DatasetDict with train/validation/test splits
  3. Tokenize with `tokenizer(text, truncation=True, padding="max_length", max_length=max_length)` batched, remove "text" column
  4. Rename `labels_encoded` to `labels`
  5. Cast labels to float: `lambda x: {"labels": [float(i) for i in x["labels"]]}`
  6. `set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])`
  7. Return the DatasetDict

**IMPORTANT**: The .env token must be loaded and `huggingface_hub.login()` called before downloading the tokenizer from the private/org model.

**Test**:

```bash
uv run python -c "
import os
from dotenv import load_dotenv
load_dotenv()
from huggingface_hub import login
login(token=os.getenv('HF_TOKEN'))
from src.data.loader import load_all_sources
from src.data.preprocessing import merge_and_split
from src.data.tokenization import load_tokenizer, build_tokenized_dataset
from src.config import BASE_MODEL
sources = load_all_sources()
train, val, test = merge_and_split(sources)
tok = load_tokenizer(BASE_MODEL)
ds = build_tokenized_dataset(train, val, test, tok)
sample = ds['train'][0]
print(f'Keys: {list(sample.keys())}')
print(f'input_ids shape: {sample[\"input_ids\"].shape}')
print(f'labels: {sample[\"labels\"]}')
print(f'labels dtype: {sample[\"labels\"].dtype}')
"
```

**Update README.md**: Add tokenization section.

---

### STEP 6 — `src/model/collator.py`

**Create**: `src/model/__init__.py` and `src/model/collator.py`

**What collator.py must contain**:

- `MultiLabelCollator(DataCollatorWithPadding)` — custom collator class:
  - In `__call__`: pop "labels" from features list BEFORE calling super()
  - Call `super().__call__(features)` to pad input_ids + attention_mask
  - Stack labels with `torch.stack(labels).to(torch.float32)`
  - Return batch dict
- `build_collator(tokenizer)` → factory function that returns MultiLabelCollator instance

**Test**:

```bash
uv run python -c "
import os, torch
from dotenv import load_dotenv
load_dotenv()
from huggingface_hub import login
login(token=os.getenv('HF_TOKEN'))
from src.data.loader import load_all_sources
from src.data.preprocessing import merge_and_split
from src.data.tokenization import load_tokenizer, build_tokenized_dataset
from src.model.collator import build_collator
from src.config import BASE_MODEL
sources = load_all_sources()
train, val, test = merge_and_split(sources)
tok = load_tokenizer(BASE_MODEL)
ds = build_tokenized_dataset(train, val, test, tok)
collator = build_collator(tok)
batch = collator([ds['train'][i] for i in range(4)])
print(f'Batch keys: {list(batch.keys())}')
print(f'Labels dtype: {batch[\"labels\"].dtype}')
print(f'Labels shape: {batch[\"labels\"].shape}')
"
```

**Update README.md**: Add model section.

---

### STEP 7 — `src/model/classifier.py`

**What it must contain**:

- `load_classification_model(model_name, num_labels, id2label, label2id, device=None)`:
  - Auto-detect device (cuda if available, else cpu)
  - Load with `AutoModelForSequenceClassification.from_pretrained()` with:
    - `num_labels=NUM_LABELS`
    - `problem_type="multi_label_classification"`
    - `id2label=ID2LABEL`, `label2id=LABEL2ID`
    - `ignore_mismatched_sizes=True` (CRITICAL — bridge from NER to classification)
  - Try BASE_MODEL first, fall back to FALLBACK_MODEL with warning if it fails
  - Move to device
  - Log param count (total + trainable)
  - Return (model, device_string)
- **IMPORTANT**: Caller must login to HF before calling this function

**Test**:

```bash
uv run python -c "
import os
from dotenv import load_dotenv
load_dotenv()
from huggingface_hub import login
login(token=os.getenv('HF_TOKEN'))
from src.model.classifier import load_classification_model
model, device = load_classification_model()
print(f'Model type: {type(model).__name__}')
print(f'problem_type: {model.config.problem_type}')
print(f'num_labels: {model.config.num_labels}')
print(f'Device: {device}')
"
```

**Update README.md**: Add architecture details.

---

### STEP 8 — `src/training/metrics.py`

**Create**: `src/training/__init__.py` and `src/training/metrics.py`

**What it must contain**:

- `compute_metrics(eval_pred)`:
  - Receives `(logits, labels)` tuple from Trainer
  - Apply sigmoid to logits → probabilities
  - Threshold at 0.5 → binary predictions
  - Compute micro-averaged F1, precision, recall using sklearn
  - Return dict `{"f1": ..., "precision": ..., "recall": ...}`
- `compute_per_label_metrics(logits, labels, id2label)`:
  - Same thresholding
  - Per-label F1/precision/recall
  - Returns dict mapping `label_name -> {f1, precision, recall}`

**Test**:

```bash
uv run python -c "
import numpy as np
from src.training.metrics import compute_metrics
logits = np.random.randn(16, 10)
labels = np.random.randint(0, 2, (16, 10)).astype(float)
result = compute_metrics((logits, labels))
print(f'Metrics: {result}')
assert 'f1' in result and 'precision' in result and 'recall' in result
print('PASS')
"
```

**Update README.md**: Add metrics section.

---

### STEP 9 — `src/training/trainer_args.py`

**What it must contain**:

- `build_training_args(output_dir, epochs, batch_size, lr, ...)` → returns TrainingArguments:
  - `fp16=torch.cuda.is_available()` (True on T4, False on CPU)
  - `dataloader_pin_memory=torch.cuda.is_available()`
  - `dataloader_num_workers=2` if CUDA else `0`
  - `eval_strategy="epoch"` (handle both old and new transformers param name)
  - `save_strategy="epoch"`
  - `load_best_model_at_end=True`
  - `metric_for_best_model="f1"`
  - `greater_is_better=True`
  - `max_grad_norm=1.0`
  - `report_to="none"`
  - All other hyperparams from config
- Handle transformers version compatibility for `eval_strategy` vs `evaluation_strategy`

**Test**:

```bash
uv run python -c "
from src.training.trainer_args import build_training_args
args = build_training_args()
print(f'Output dir: {args.output_dir}')
print(f'Epochs: {args.num_train_epochs}')
print(f'FP16: {args.fp16}')
print(f'Metric: {args.metric_for_best_model}')
"
```

**Update README.md**: Add training configuration.

---

### STEP 10 — `src/training/train.py`

**What it must contain**:

- `run_training(args=None)` — the main orchestration function:
  1. Load .env → login to HF
  2. Log environment (Python version, PyTorch version, CUDA status, GPU name if available)
  3. Load all data sources via `load_all_sources()`
  4. Run `merge_and_split()`
  5. Load tokenizer
  6. Build tokenized dataset
  7. Load classification model
  8. Build collator
  9. Build training args
  10. Build Trainer (handle `processing_class` vs `tokenizer` kwarg based on transformers version)
  11. `trainer.train()`
  12. Evaluate on validation set — log precision, recall, F1
  13. Evaluate on test set — log precision, recall, F1
  14. Optionally compute per-label metrics and log them
  15. Save model + tokenizer to OUTPUT_DIR
  16. Save label_map.json alongside model
  17. Run reload sanity check
  18. Log total training time
  19. Return test metrics dict
- Use proper logging throughout (banner functions for section headers like the NER script)
- GPU stats logging if CUDA available (allocated/reserved/total VRAM)
- `flush_gpu()` helper (`gc.collect` + `torch.cuda.empty_cache`)
- Accept CLI args via argparse: `--epochs`, `--batch-size`, `--lr`, `--max-length`, `--output-dir`

**Test**:

```bash
uv run python -c "from src.training.train import run_training; print('Import OK')"
```

**Update README.md**: Add training section.

---

### STEP 11 — `gpu_train_classification.py` (entry point)

**What it must contain**:

- Thin wrapper that calls `run_training()` from `src.training.train`
- Argparse with all relevant flags
- Clean docstring with usage examples:
  ```
  uv run python gpu_train_classification.py
  uv run python gpu_train_classification.py --epochs 5 --batch-size 16
  ```
- Lightning.ai setup instructions in docstring (same style as the NER gpu_train_main.py script)

**Test**:

```bash
uv run python gpu_train_classification.py --help
```

**Update README.md**: Add full usage section with Lightning.ai setup instructions.

---

### STEP 12 — `scripts/push_to_hub.py`

**Create**: `scripts/` directory and `scripts/push_to_hub.py`

**What it must contain**:

- Load .env for HF_TOKEN
- Login to HF Hub
- Load saved model + tokenizer from OUTPUT_DIR
- Push both to HF_PUSH_REPO
- Argparse for `--model-dir` and `--repo-id` overrides
- Print success message with link to model page

**Test**:

```bash
uv run python scripts/push_to_hub.py --help
```

**Update README.md**: Add deployment section.

---

### STEP 13 — Integration test

Run the full pipeline end-to-end:

```bash
uv run python gpu_train_classification.py --epochs 1
```

- Verify training completes without errors
- Verify model saves to disk
- Verify reload works
- Log test F1
- Update README.md with actual results

---

## 9. Code Style Rules

- `from __future__ import annotations` in every file
- Logging: `log = logging.getLogger(__name__)` — never bare `print()` in library code
- Type hints on all function signatures
- Docstrings on every public function (Google style)
- Constants in `UPPER_SNAKE_CASE`
- f-strings for formatting
- Import order: stdlib then third-party then local (blank line between groups)
- Every module has `if __name__ == "__main__"` test block
- Keep files focused — one responsibility per file
- No wildcard imports
- Log with `%s` formatting (not f-strings) for lazy evaluation

---

## 10. README.md Structure

Update incrementally after each step. Final structure should be:

```markdown
# Energy Intelligence — Text Classification

## Overview

## Architecture

## Label Space

## Data Sources

## Dataset Statistics

## Preprocessing Pipeline

## Model

## Training Configuration

## Usage

### Prerequisites

### Lightning.ai Setup

### Training

### Push to Hub

## Results

## File Structure

## Next Steps
```

---

## 11. Dependencies to Add to pyproject.toml

```toml
[project]
dependencies = [
    "torch",
    "transformers>=4.36.0",
    "datasets",
    "accelerate",
    "evaluate",
    "scikit-learn",
    "pandas",
    "numpy",
    "nltk",
    "tqdm",
    "python-dotenv",
    "huggingface-hub",
    "matplotlib",
]
```

---

## 12. .gitignore Additions

Make sure .gitignore includes:

```
.env
__pycache__/
*.pyc
energy_news_classifier/
results/
logs/
*.png
news_data/
*.zip
.venv/
```

---

## 13. Critical Reminders

1. **Always load .env and login to HF before downloading models/tokenizers**
2. **Labels must be float32 at training time** — the MultiLabelCollator handles this
3. **`ignore_mismatched_sizes=True`** is non-negotiable when loading NER model for classification
4. **Test every file individually** before moving to the next step
5. **Update README.md after every step** — this is the project's living documentation
6. **Handle the case where Kaggle data is unavailable** — pipeline must work with just AG News + Reuters
7. **Log everything** — training is expensive, you want to know what happened
8. **Save label_map.json** alongside the model — inference code needs it later
9. **Do NOT create all files at once** — go step by step, one file, test it, get user approval, then next
