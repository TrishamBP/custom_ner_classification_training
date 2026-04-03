from __future__ import annotations

"""Push a locally saved classifier model directory to the HuggingFace Hub."""

import argparse
import logging
import os

from dotenv import load_dotenv
from huggingface_hub import login
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import HF_PUSH_REPO, OUTPUT_DIR

log = logging.getLogger(__name__)


def push_model(model_dir: str, repo_id: str) -> None:
    """Push model and tokenizer to a Hub repository."""
    load_dotenv()
    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN is missing. Add it to .env before pushing.")

    login(token=token)
    log.info("Authenticated to HuggingFace.")

    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    model.push_to_hub(repo_id)
    tokenizer.push_to_hub(repo_id)
    log.info("Push successful: https://huggingface.co/%s", repo_id)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Push trained classifier to HuggingFace Hub.")
    parser.add_argument("--model-dir", type=str, default=OUTPUT_DIR, help="Directory with saved model.")
    parser.add_argument("--repo-id", type=str, default=HF_PUSH_REPO, help="Destination HF repo id.")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    cli_args = _parse_args()
    push_model(cli_args.model_dir, cli_args.repo_id)
