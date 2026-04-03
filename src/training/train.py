from __future__ import annotations

"""End-to-end training orchestration for multi-label classification."""

import argparse
import gc
import inspect
import json
import logging
import os
import platform
import time
from pathlib import Path
from typing import Any

import torch
import transformers
from dotenv import load_dotenv
from huggingface_hub import login
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
)

from src.config import (
    BASE_MODEL,
    EPOCHS,
    EVAL_BATCH,
    ID2LABEL,
    LR,
    MAX_LENGTH,
    OUTPUT_DIR,
    TRAIN_BATCH,
)
from src.data.loader import load_all_sources
from src.data.preprocessing import merge_and_split
from src.data.tokenization import build_tokenized_dataset, load_tokenizer
from src.model.classifier import load_classification_model
from src.model.collator import build_collator
from src.training.metrics import compute_metrics, compute_per_label_metrics
from src.training.trainer_args import build_training_args

log = logging.getLogger(__name__)


def _banner(title: str) -> None:
    line = "=" * 25
    log.info("%s %s %s", line, title, line)


def flush_gpu() -> None:
    """Release as much GPU memory as possible between stages."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _log_environment() -> None:
    _banner("Environment")
    log.info("Python: %s", platform.python_version())
    log.info("PyTorch: %s", torch.__version__)
    log.info("Transformers: %s", transformers.__version__)
    log.info("CUDA available: %s", torch.cuda.is_available())
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        total_gb = props.total_memory / (1024**3)
        allocated_gb = torch.cuda.memory_allocated(0) / (1024**3)
        reserved_gb = torch.cuda.memory_reserved(0) / (1024**3)
        log.info("GPU: %s", name)
        log.info(
            "VRAM GB: total=%.2f allocated=%.2f reserved=%.2f",
            total_gb,
            allocated_gb,
            reserved_gb,
        )


def _login_hf() -> None:
    load_dotenv()
    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN is missing. Add it to .env before training.")
    login(token=token)
    log.info("HuggingFace authentication succeeded.")


def _build_trainer_kwargs(tokenizer: Any) -> dict[str, Any]:
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_params:
        return {"processing_class": tokenizer}
    return {"tokenizer": tokenizer}


def run_training(args: argparse.Namespace | None = None) -> dict[str, float]:
    """Run full training pipeline and return test metrics."""
    start_time = time.time()
    args = args or argparse.Namespace()

    _banner("Auth")
    _login_hf()
    _log_environment()

    _banner("Data Load")
    sources = load_all_sources()
    train_df, val_df, test_df = merge_and_split(sources)
    log.info("Splits: train=%d val=%d test=%d", len(train_df), len(val_df), len(test_df))

    _banner("Tokenization")
    max_length = int(getattr(args, "max_length", MAX_LENGTH))
    tokenizer = load_tokenizer(BASE_MODEL)
    datasets = build_tokenized_dataset(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        tokenizer=tokenizer,
        max_length=max_length,
    )

    _banner("Model")
    model, device = load_classification_model(model_name=BASE_MODEL)
    log.info("Model device: %s", device)
    collator = build_collator(tokenizer)

    _banner("Trainer Setup")
    training_args = build_training_args(
        output_dir=getattr(args, "output_dir", OUTPUT_DIR),
        epochs=int(getattr(args, "epochs", EPOCHS)),
        train_batch_size=int(getattr(args, "batch_size", TRAIN_BATCH)),
        eval_batch_size=int(getattr(args, "eval_batch_size", EVAL_BATCH)),
        learning_rate=float(getattr(args, "lr", LR)),
    )
    trainer_kwargs = _build_trainer_kwargs(tokenizer)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        data_collator=collator,
        compute_metrics=compute_metrics,
        **trainer_kwargs,
    )

    _banner("Train")
    trainer.train()
    flush_gpu()

    _banner("Evaluate")
    val_metrics = trainer.evaluate(eval_dataset=datasets["validation"], metric_key_prefix="val")
    test_metrics = trainer.evaluate(eval_dataset=datasets["test"], metric_key_prefix="test")
    log.info("Validation metrics: %s", val_metrics)
    log.info("Test metrics: %s", test_metrics)

    preds = trainer.predict(datasets["test"])
    per_label = compute_per_label_metrics(preds.predictions, preds.label_ids, ID2LABEL)
    for label, metrics in per_label.items():
        log.info(
            "Label=%s | f1=%.4f precision=%.4f recall=%.4f",
            label,
            metrics["f1"],
            metrics["precision"],
            metrics["recall"],
        )

    _banner("Save")
    out_dir = Path(training_args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)
    with open(out_dir / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({"id2label": ID2LABEL}, f, indent=2)
    log.info("Saved model assets to %s", out_dir)

    _banner("Reload Check")
    _ = AutoModelForSequenceClassification.from_pretrained(training_args.output_dir)
    _ = AutoTokenizer.from_pretrained(training_args.output_dir)
    log.info("Reload sanity check passed.")

    elapsed = time.time() - start_time
    log.info("Total training time: %.2f seconds", elapsed)

    return {
        "f1": float(test_metrics.get("test_f1", 0.0)),
        "precision": float(test_metrics.get("test_precision", 0.0)),
        "recall": float(test_metrics.get("test_recall", 0.0)),
        "runtime_seconds": elapsed,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train energy intelligence classifier.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=TRAIN_BATCH, help="Train batch size per device.")
    parser.add_argument("--eval-batch-size", type=int, default=EVAL_BATCH, help="Eval batch size per device.")
    parser.add_argument("--lr", type=float, default=LR, help="Learning rate.")
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH, help="Tokenizer max sequence length.")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR, help="Output directory.")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    cli_args = _parse_args()
    results = run_training(cli_args)
    log.info("Final test metrics: %s", results)
