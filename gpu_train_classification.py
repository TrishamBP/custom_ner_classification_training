from __future__ import annotations

"""GPU training entrypoint for energy intelligence classification.

Usage:
    uv run python gpu_train_classification.py
    uv run python gpu_train_classification.py --epochs 5 --batch-size 16

Lightning.ai setup:
1. Launch a T4 instance and open this project workspace.
2. Ensure `.env` contains `HF_TOKEN` (and optional Kaggle credentials).
3. Install dependencies: `uv sync`
4. Run training with one of the commands above.
"""

import argparse
import logging

from src.config import EPOCHS, EVAL_BATCH, LR, MAX_LENGTH, OUTPUT_DIR, TRAIN_BATCH
from src.training.train import run_training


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
    args = _parse_args()
    metrics = run_training(args)
    logging.getLogger(__name__).info("Training complete. Test metrics: %s", metrics)
