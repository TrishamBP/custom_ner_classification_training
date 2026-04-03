# Energy Intelligence - Text Classification

## Overview

This module builds a multi-label news classifier for energy intelligence. It reuses the encoder from:

- `Quantbridge/energy-intelligence-multitask-custom-ner`

Pipeline objective:

1. NER extracts entities.
2. Classification assigns one or more article labels.
3. Both outputs can be combined into structured intelligence signals.

## Architecture

```
Quantbridge/energy-intelligence-multitask-custom-ner
  -> DistilBERT encoder (reused)
  -> NER token head (discarded)
  -> AutoModelForSequenceClassification
       ignore_mismatched_sizes=True
       problem_type="multi_label_classification"
       num_labels=10
```

## Label Space

The classifier predicts a 10-class multi-label vector:

- `energy`
- `politics`
- `trade`
- `stocks`
- `regulation`
- `shipping`
- `macro`
- `business`
- `technology`
- `risk`

## Data Sources

- AG News (`ag_news`) from HuggingFace Datasets
- Reuters corpus (`nltk.corpus.reuters`)
- Kaggle News Category dataset (`rmisra/news-category-dataset`) if credentials/data are available

## Dataset Statistics

Length analysis utilities are in `src/data/visualization.py`:

- `analyze_lengths()`
- `compare_datasets()`
- `plot_distributions()`

Generated charts are saved under `results/`.

## Preprocessing Pipeline

`src/data/preprocessing.py` provides:

- source-specific filtering
- label mapping into final taxonomy
- multi-hot label encoding
- merged dataset split: train/validation/test = 80/10/10 with seed 42

## Model

Model loading is implemented in `src/model/classifier.py`:

- loads base NER model with `ignore_mismatched_sizes=True`
- sets `problem_type="multi_label_classification"`
- falls back to `distilbert-base-uncased` if base model loading fails

Batch collation is implemented in `src/model/collator.py`:

- custom `MultiLabelCollator`
- stacks labels as `torch.float32` for `BCEWithLogitsLoss`

## Training Configuration

`src/training/trainer_args.py` creates `TrainingArguments` with:

- T4-friendly defaults (`fp16`, workers, pin memory on CUDA)
- best-model selection on `f1`
- compatibility handling for `eval_strategy` vs `evaluation_strategy`

`src/training/metrics.py` computes:

- micro F1 / precision / recall
- optional per-label metrics

## Usage

### Prerequisites

1. Put `HF_TOKEN` in `.env`.
2. Optionally set `KAGGLE_USERNAME` and `KAGGLE_KEY`.
3. Install dependencies:

```bash
uv sync
```

### Lightning.ai Setup

1. Start a T4 workspace.
2. Clone/open this repository.
3. Ensure `.env` is present.
4. Run training command below.

### Training

```bash
uv run python gpu_train_classification.py
uv run python gpu_train_classification.py --epochs 5 --batch-size 16
```

### Push To Hub

```bash
uv run python scripts/push_to_hub.py
uv run python scripts/push_to_hub.py --model-dir energy_news_classifier_ner --repo-id Quantbridge/energy-news-classifier-ner-multitask
```

## Results

Run end-to-end training and record:

- validation/test metrics
- per-label metrics
- training runtime

## File Structure

```
src/
  config.py
  data/
    loader.py
    visualization.py
    preprocessing.py
    tokenization.py
  model/
    collator.py
    classifier.py
  training/
    metrics.py
    trainer_args.py
    train.py
gpu_train_classification.py
scripts/push_to_hub.py
```

## Next Steps

1. Run `uv run python gpu_train_classification.py --epochs 1` for an integration check.
2. Review test F1 and per-label metrics.
3. Push the best checkpoint to HuggingFace Hub.
