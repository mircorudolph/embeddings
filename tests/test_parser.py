"""Tests for expression parsing."""

import pytest

from app.modules.word_vectors.utils.parser import parse_expression


def test_parse_expression_positive_and_negative() -> None:
    """Expression should split into expected positive and negative terms."""
    positive, negative = parse_expression("king - man + woman")
    assert positive == ["king", "woman"]
    assert negative == ["man"]


def test_parse_expression_only_positive() -> None:
    """Expression without '-' should produce only positive words."""
    positive, negative = parse_expression("dog + house")
    assert positive == ["dog", "house"]
    assert negative == []


def test_parse_expression_empty_raises() -> None:
    """Empty input should raise a ValueError."""
    with pytest.raises(ValueError, match="Empty expression."):
        parse_expression("")
