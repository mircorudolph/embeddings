"""Tests for vector rounding behavior."""

import numpy as np

from app.modules.word_vectors.module import round_vector_values


def test_round_vector_values_uses_stable_python_rounding() -> None:
    """Float32 values should render with expected short decimals."""
    values = np.array([0.699999988079071, -0.6000000238418579], dtype=np.float32)
    rounded = round_vector_values(values, decimals=1)
    assert rounded == [0.7, -0.6]
