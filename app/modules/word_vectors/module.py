"""Core business logic for word-vector operations."""

import numpy as np
from gensim.models import KeyedVectors

from app.models import NeighborResult, SimilarityResult, WordMathResult, WordVectorResult
from app.modules.word_vectors.utils.parser import parse_expression


def round_vector_values(values: np.ndarray, decimals: int) -> list[float]:
    """Round vector values with Python float rounding for stable display."""
    return [round(float(value), decimals) for value in values]


def resolve_word(word: str, model: KeyedVectors) -> str:
    """Resolve user input into a known vocabulary token."""
    candidates = [word, word.strip(), word.lower(), word.strip().lower()]
    seen: set[str] = set()

    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        if candidate in model.key_to_index:
            return candidate

    raise ValueError(f"Word not found in vocabulary: '{word}'")


def get_word_vector(word: str, model: KeyedVectors, decimals: int = 4) -> WordVectorResult:
    """Return a rounded vector for one input word."""
    resolved_word = resolve_word(word, model)
    vector = round_vector_values(model[resolved_word], decimals)
    return WordVectorResult(input_word=word, resolved_word=resolved_word, vector=vector)


def cosine_similarity_words(word1: str, word2: str, model: KeyedVectors) -> SimilarityResult:
    """Compute cosine similarity between two words in the model space."""
    resolved_word1 = resolve_word(word1, model)
    resolved_word2 = resolve_word(word2, model)

    vector1 = model[resolved_word1]
    vector2 = model[resolved_word2]
    similarity = float(np.dot(vector1, vector2) / (np.linalg.norm(vector1) * np.linalg.norm(vector2)))

    return SimilarityResult(
        input_word1=word1,
        input_word2=word2,
        resolved_word1=resolved_word1,
        resolved_word2=resolved_word2,
        similarity=similarity,
    )


def word_math(
    positive_words: list[str],
    negative_words: list[str],
    model: KeyedVectors,
    expression: str,
    topn: int = 10,
    decimals: int = 4,
) -> WordMathResult:
    """Apply vector arithmetic and return the nearest neighbors."""
    resolved_positive = [resolve_word(word, model) for word in positive_words]
    resolved_negative = [resolve_word(word, model) for word in negative_words]

    positive_vector = (
        np.sum([model[word] for word in resolved_positive], axis=0)
        if resolved_positive
        else np.zeros(model.vector_size)
    )
    negative_vector = (
        np.sum([model[word] for word in resolved_negative], axis=0)
        if resolved_negative
        else np.zeros(model.vector_size)
    )
    result_vector = positive_vector - negative_vector

    raw_results = model.similar_by_vector(
        result_vector,
        topn=topn + len(resolved_positive) + len(resolved_negative),
    )
    excluded_words = set(resolved_positive + resolved_negative)
    neighbors = [
        NeighborResult(word=word, score=float(score))
        for word, score in raw_results
        if word not in excluded_words
    ][:topn]

    return WordMathResult(
        expression=expression,
        positive_words=resolved_positive,
        negative_words=resolved_negative,
        result_vector=round_vector_values(result_vector, decimals),
        neighbors=neighbors,
    )


def word_math_from_expression(
    expression: str,
    model: KeyedVectors,
    topn: int = 10,
    decimals: int = 4,
) -> WordMathResult:
    """Parse an expression and apply embedding arithmetic."""
    positive_words, negative_words = parse_expression(expression)
    return word_math(
        positive_words=positive_words,
        negative_words=negative_words,
        model=model,
        expression=expression,
        topn=topn,
        decimals=decimals,
    )
