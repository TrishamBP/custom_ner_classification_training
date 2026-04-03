from __future__ import annotations

"""Factory for transformers.TrainingArguments with version compatibility."""

import inspect

import torch
from transformers import TrainingArguments

from src.config import (
    EPOCHS,
    EVAL_BATCH,
    LOGGING_STEPS,
    LR,
    MAX_GRAD_NORM,
    OUTPUT_DIR,
    SAVE_TOTAL_LIMIT,
    TRAIN_BATCH,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)


def build_training_args(
    output_dir: str = OUTPUT_DIR,
    epochs: int = EPOCHS,
    train_batch_size: int = TRAIN_BATCH,
    eval_batch_size: int = EVAL_BATCH,
    learning_rate: float = LR,
    warmup_steps: int = WARMUP_STEPS,
    weight_decay: float = WEIGHT_DECAY,
    max_grad_norm: float = MAX_GRAD_NORM,
    logging_steps: int = LOGGING_STEPS,
    save_total_limit: int = SAVE_TOTAL_LIMIT,
) -> TrainingArguments:
    """Build TrainingArguments while handling API differences across versions."""
    has_cuda = torch.cuda.is_available()
    init_params = inspect.signature(TrainingArguments.__init__).parameters

    kwargs: dict[str, object] = {
        "output_dir": output_dir,
        "num_train_epochs": float(epochs),
        "per_device_train_batch_size": train_batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "learning_rate": learning_rate,
        "warmup_steps": warmup_steps,
        "weight_decay": weight_decay,
        "max_grad_norm": max_grad_norm,
        "logging_steps": logging_steps,
        "save_strategy": "epoch",
        "save_total_limit": save_total_limit,
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "report_to": "none",
        "fp16": has_cuda,
        "dataloader_pin_memory": has_cuda,
        "dataloader_num_workers": 2 if has_cuda else 0,
        "seed": 42,
    }

    # transformers >=4.38 uses eval_strategy; older versions use evaluation_strategy
    if "eval_strategy" in init_params:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"

    return TrainingArguments(**kwargs)


if __name__ == "__main__":
    args = build_training_args()
    print(args.output_dir)
