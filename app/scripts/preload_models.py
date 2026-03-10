"""
Brief: Preload gensim embedding models into the local cache directory.

Inputs:
- CLI args:
  - `--model-names`: One or more gensim model names to preload (defaults to `glove-wiki-gigaword-300`).
  - `--list`: Print all available model names and exit.
- Files/paths:
  - Uses local cache directory configured by `GENSIM_DATA_DIR` or default `.cache/gensim-data`.
- Env vars:
  - `LOG_LEVEL`: logging verbosity.
  - `GENSIM_DATA_DIR`: optional cache directory override.

Outputs:
- Downloads model files to local cache.
- Logs progress to stdout.

Usage (from project root):
- python -m app.scripts.preload_models --list
- python -m app.scripts.preload_models --model-names glove-wiki-gigaword-300
- python -m app.scripts.preload_models --model-names glove-wiki-gigaword-300 fasttext-wiki-news-subwords-300
"""

import argparse
import logging

from app.services.embedding_service import (
    DEFAULT_MODEL_NAME,
    GENSIM_DATA_DIR,
    get_available_model_names,
    preload_embedding_model,
)
from app.utils.logging_config import setup_logger

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for model preload operations."""
    parser = argparse.ArgumentParser(description="Preload gensim models into local cache.")
    parser.add_argument(
        "--model-names",
        nargs="+",
        default=[DEFAULT_MODEL_NAME],
        help=f"One or more model names to preload (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available model names and exit.",
    )
    return parser.parse_args()


def main() -> None:
    """Script entry point for listing and preloading models."""
    args = parse_args()
    available_models = get_available_model_names()

    if args.list:
        logger.info("Available models (%s):", len(available_models))
        for model_name in available_models:
            print(model_name)
        return

    invalid_models = [model_name for model_name in args.model_names if model_name not in available_models]
    if invalid_models:
        raise ValueError(f"Unknown model names: {invalid_models}")

    logger.info("Caching models in: %s", GENSIM_DATA_DIR)
    for model_name in args.model_names:
        logger.info("Preloading model: %s", model_name)
        preload_embedding_model(model_name)
    logger.info("Done preloading %s model(s).", len(args.model_names))


if __name__ == "__main__":
    setup_logger()
    main()
