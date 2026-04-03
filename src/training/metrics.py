from __future__ import annotations

"""Metrics for multi-label sequence classification."""

from typing import Any

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    """Compute micro-averaged precision/recall/F1 at threshold=0.5."""
    logits, labels = eval_pred
    probs = _sigmoid(logits)
    preds = (probs >= 0.5).astype(int)
    labels_int = labels.astype(int)

    return {
        "f1": float(f1_score(labels_int, preds, average="micro", zero_division=0)),
        "precision": float(
            precision_score(labels_int, preds, average="micro", zero_division=0)
        ),
        "recall": float(
            recall_score(labels_int, preds, average="micro", zero_division=0)
        ),
    }


def compute_per_label_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    id2label: dict[int, str],
) -> dict[str, dict[str, float]]:
    """Compute per-label precision/recall/F1 at threshold=0.5."""
    probs = _sigmoid(logits)
    preds = (probs >= 0.5).astype(int)
    labels_int = labels.astype(int)

    results: dict[str, dict[str, float]] = {}
    for idx, label_name in id2label.items():
        y_true = labels_int[:, idx]
        y_pred = preds[:, idx]
        results[label_name] = {
            "f1": float(f1_score(y_true, y_pred, average="binary", zero_division=0)),
            "precision": float(
                precision_score(y_true, y_pred, average="binary", zero_division=0)
            ),
            "recall": float(
                recall_score(y_true, y_pred, average="binary", zero_division=0)
            ),
        }
    return results


if __name__ == "__main__":
    fake_logits = np.random.randn(8, 10)
    fake_labels = np.random.randint(0, 2, (8, 10)).astype(float)
    out: dict[str, Any] = compute_metrics((fake_logits, fake_labels))
    print(out)
