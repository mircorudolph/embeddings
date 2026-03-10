"""Typed result models for embedding operations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class WordVectorResult:
    """Output model for a single word vector lookup."""

    input_word: str
    resolved_word: str
    vector: list[float]


@dataclass(frozen=True)
class SimilarityResult:
    """Output model for cosine similarity between two words."""

    input_word1: str
    input_word2: str
    resolved_word1: str
    resolved_word2: str
    similarity: float


@dataclass(frozen=True)
class NeighborResult:
    """A nearest-neighbor word and its cosine score."""

    word: str
    score: float


@dataclass(frozen=True)
class WordMathResult:
    """Output model for embedding arithmetic queries."""

    expression: str
    positive_words: list[str]
    negative_words: list[str]
    result_vector: list[float]
    neighbors: list[NeighborResult]
