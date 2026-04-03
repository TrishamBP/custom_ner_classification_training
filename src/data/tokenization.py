from __future__ import annotations

"""
tokenization.py — Tokenize the merged DataFrame splits into a HuggingFace DatasetDict.

Design notes
------------
1. HF login is the CALLER's responsibility before invoking load_tokenizer().
   train.py calls huggingface_hub.login() at startup so every downstream
   function can assume credentials are already active.

2. Labels are stored as Python floats BEFORE set_format("torch").
   set_format casts every tensor to int64 (Long) by default.
   BCEWithLogitsLoss requires float32.  Storing as Python floats first and
   then letting the collator stack them as float32 avoids the
   "expected Float got Long" runtime error.

3. reset_index() on DataFrames before converting to HF Dataset prevents
   duplicate/non-contiguous index errors in datasets.Dataset.from_pandas().
"""

import logging

import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.config import BASE_MODEL, MAX_LENGTH

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tokenizer loader
# ---------------------------------------------------------------------------

def load_tokenizer(model_name: str = BASE_MODEL) -> PreTrainedTokenizerBase:
    """Load the DistilBERT tokenizer from the NER-trained model.

    The caller must have already called huggingface_hub.login() with a valid
    HF_TOKEN before invoking this function.

    Args:
        model_name: HuggingFace model ID. Defaults to BASE_MODEL.

    Returns:
        Loaded AutoTokenizer instance.
    """
    log.info("Loading tokenizer from %s ...", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    log.info(
        "Tokenizer loaded — vocab size: %d, max length: %d",
        tokenizer.vocab_size,
        tokenizer.model_max_length,
    )
    return tokenizer


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

def build_tokenized_dataset(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = MAX_LENGTH,
) -> DatasetDict:
    """Convert DataFrame splits into a tokenized HuggingFace DatasetDict.

    Pipeline per split:
      DataFrame → HF Dataset → tokenize → rename labels_encoded → cast to
      float → set_format("torch") → return DatasetDict

    Args:
        train_df:   Training split with columns [text, labels_encoded].
        val_df:     Validation split.
        test_df:    Test split.
        tokenizer:  Loaded tokenizer (must match the encoder).
        max_length: Truncation / padding length (default 128).

    Returns:
        DatasetDict with splits: train / validation / test.
        Each example has keys: input_ids, attention_mask, labels.
        labels dtype: torch.float32  (required by BCEWithLogitsLoss).
    """

    def _to_dataset(df: pd.DataFrame) -> Dataset:
        return Dataset.from_pandas(df.reset_index(drop=True))

    dataset_dict = DatasetDict(
        {
            "train":      _to_dataset(train_df),
            "validation": _to_dataset(val_df),
            "test":       _to_dataset(test_df),
        }
    )
    log.info(
        "DatasetDict created — train=%d  val=%d  test=%d",
        len(dataset_dict["train"]),
        len(dataset_dict["validation"]),
        len(dataset_dict["test"]),
    )

    # --- Tokenize ----------------------------------------------------------------
    def _tokenize(batch: dict) -> dict:
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    log.info("Tokenizing (max_length=%d, batched) ...", max_length)
    dataset_dict = dataset_dict.map(
        _tokenize,
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing",
    )

    # --- Rename labels_encoded → labels ------------------------------------------
    dataset_dict = dataset_dict.rename_column("labels_encoded", "labels")

    # --- Cast labels to Python floats BEFORE set_format --------------------------
    # set_format("torch") would coerce everything to int64 (Long).
    # BCEWithLogitsLoss needs float32.  Storing as Python floats here means
    # the MultiLabelCollator can stack them cleanly as torch.float32.
    def _cast_labels_to_float(batch: dict) -> dict:
        batch["labels"] = [
            [float(v) for v in row] for row in batch["labels"]
        ]
        return batch

    dataset_dict = dataset_dict.map(
        _cast_labels_to_float,
        batched=True,
        desc="Casting labels to float",
    )

    # --- Set torch format --------------------------------------------------------
    dataset_dict.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"],
    )
    log.info("DatasetDict ready — format=torch, columns=%s", ["input_ids", "attention_mask", "labels"])

    return dataset_dict


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import logging as _logging
    import os

    from dotenv import load_dotenv
    from huggingface_hub import login

    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )

    load_dotenv()
    login(token=os.getenv("HF_TOKEN"))

    os.environ.setdefault("KAGGLE_USERNAME", os.getenv("KAGGLE_USERNAME", ""))
    os.environ.setdefault("KAGGLE_KEY", os.getenv("KAGGLE_KEY", ""))

    from src.data.loader import load_all_sources
    from src.data.preprocessing import merge_and_split

    sources = load_all_sources()
    train, val, test = merge_and_split(sources)
    tok = load_tokenizer()
    ds = build_tokenized_dataset(train, val, test, tok)

    sample = ds["train"][0]
    print(f"\nKeys           : {list(sample.keys())}")
    print(f"input_ids shape: {sample['input_ids'].shape}")
    print(f"labels         : {sample['labels']}")
    print(f"labels dtype   : {sample['labels'].dtype}")
