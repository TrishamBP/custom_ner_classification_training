from __future__ import annotations

"""Model loader for transfering NER encoder weights into classification."""

import logging

import torch
from transformers import AutoConfig, AutoModelForSequenceClassification

from src.config import (
    BASE_MODEL,
    FALLBACK_MODEL,
    ID2LABEL,
    LABEL2ID,
    NUM_LABELS,
)

log = logging.getLogger(__name__)


def _count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def load_classification_model(
    model_name: str = BASE_MODEL,
    num_labels: int = NUM_LABELS,
    id2label: dict[int, str] | None = None,
    label2id: dict[str, int] | None = None,
    device: str | None = None,
) -> tuple[AutoModelForSequenceClassification, str]:
    """Load sequence classifier using encoder weights from the NER model.

    The caller must authenticate to HuggingFace before calling this function.
    """
    id2label = id2label or ID2LABEL
    label2id = label2id or LABEL2ID
    device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")

    try:
        log.info("Loading classification model from %s", model_name)
        config = AutoConfig.from_pretrained(model_name)
        config.num_labels = num_labels
        config.problem_type = "multi_label_classification"
        config.id2label = id2label
        config.label2id = label2id
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            config=config,
            ignore_mismatched_sizes=True,
        )
    except Exception as exc:
        if model_name == FALLBACK_MODEL:
            raise
        log.warning(
            "Failed to load %s (%s). Falling back to %s",
            model_name,
            exc,
            FALLBACK_MODEL,
        )
        config = AutoConfig.from_pretrained(FALLBACK_MODEL)
        config.num_labels = num_labels
        config.problem_type = "multi_label_classification"
        config.id2label = id2label
        config.label2id = label2id
        model = AutoModelForSequenceClassification.from_pretrained(
            FALLBACK_MODEL,
            config=config,
            ignore_mismatched_sizes=True,
        )

    model.to(device_str)
    total, trainable = _count_parameters(model)
    log.info(
        "Model loaded on %s. Parameters: total=%s trainable=%s",
        device_str,
        f"{total:,}",
        f"{trainable:,}",
    )
    return model, device_str


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    print("Import OK")
