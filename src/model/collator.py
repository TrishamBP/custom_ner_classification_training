from __future__ import annotations

"""Custom collator for multi-label classification."""

import logging
from typing import Any

import torch
from transformers import DataCollatorWithPadding, PreTrainedTokenizerBase

log = logging.getLogger(__name__)


class MultiLabelCollator(DataCollatorWithPadding):
    """Data collator that guarantees float32 labels for BCEWithLogitsLoss."""

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """Pad token fields and stack labels as float32.

        Args:
            features: List of samples containing input_ids, attention_mask, labels.

        Returns:
            Batch dict ready for Trainer.
        """
        copied_features = [dict(sample) for sample in features]
        labels = [torch.as_tensor(sample.pop("labels")) for sample in copied_features]
        batch = super().__call__(copied_features)
        batch["labels"] = torch.stack(labels).to(torch.float32)
        return batch


def build_collator(tokenizer: PreTrainedTokenizerBase) -> MultiLabelCollator:
    """Build a MultiLabelCollator from a tokenizer."""
    log.info("Building MultiLabelCollator.")
    return MultiLabelCollator(tokenizer=tokenizer, padding=True)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    log.info("MultiLabelCollator module loaded.")
