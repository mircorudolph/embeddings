"""Model loading utilities for pretrained embeddings."""

from functools import lru_cache
import logging

import gensim.downloader as api
from gensim.models import KeyedVectors

logger = logging.getLogger(__name__)
DEFAULT_MODEL_NAME = "glove-wiki-gigaword-50"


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
