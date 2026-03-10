"""Expression parsing utilities for word arithmetic."""


def parse_expression(expression: str) -> tuple[list[str], list[str]]:
    """Parse a +/- word expression into positive and negative terms."""
    tokens = expression.replace("+", " + ").replace("-", " - ").split()
    if not tokens:
        raise ValueError("Empty expression.")

    positive_words: list[str] = []
    negative_words: list[str] = []
    current_sign = "+"

    for token in tokens:
        if token in {"+", "-"}:
            current_sign = token
            continue
        if current_sign == "+":
            positive_words.append(token)
        else:
            negative_words.append(token)

    if not positive_words and not negative_words:
        raise ValueError("No words found in expression.")

    return positive_words, negative_words
