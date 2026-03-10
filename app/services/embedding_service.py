"""Model loading and catalog utilities for pretrained embeddings."""

from functools import lru_cache
import logging
import os
from pathlib import Path

import gensim.downloader as api
from gensim.models import KeyedVectors

logger = logging.getLogger(__name__)
DEFAULT_MODEL_NAME = "glove-wiki-gigaword-300"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GENSIM_DATA_DIR = REPO_ROOT / ".cache" / "gensim-data"
GENSIM_DATA_DIR = Path(os.getenv("GENSIM_DATA_DIR", str(DEFAULT_GENSIM_DATA_DIR)))
GENSIM_DATA_DIR.mkdir(parents=True, exist_ok=True)
api.BASE_DIR = str(GENSIM_DATA_DIR)


@lru_cache(maxsize=4)
def load_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> KeyedVectors:
    """Load and cache a gensim keyed-vector model by name."""
    logger.info("Loading embedding model: %s", model_name)
    model = api.load(model_name)
    logger.info(
        "Loaded model '%s' with vocab_size=%s vector_size=%s",
        model_name,
        len(model.key_to_index),
        model.vector_size,
    )
    return model


@lru_cache(maxsize=1)
def get_available_model_names() -> list[str]:
    """Return all available gensim downloadable model names."""
    metadata = api.info()
    model_names = sorted(metadata["models"].keys())
    return model_names


def preload_embedding_model(model_name: str) -> None:
    """Download and cache a model locally if it is not cached yet."""
    load_embedding_model(model_name)
