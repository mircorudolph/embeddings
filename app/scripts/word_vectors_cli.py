"""
Brief: CLI interface for querying pretrained word embeddings.

Inputs:
- CLI args:
  - `vector --word <text> [--decimals <int>] [--model-name <text>]`
  - `similarity --word1 <text> --word2 <text> [--model-name <text>]`
  - `math --expression "<w1 - w2 + w3>" [--topn <int>] [--decimals <int>] [--model-name <text>]`
- Files/paths: none.
- Env vars:
  - `LOG_LEVEL`: logging verbosity (defaults to `INFO`).

Outputs:
- Logs and result text printed to stdout.

Usage (from project root):
- python -m app.scripts.word_vectors_cli vector --word king
- python -m app.scripts.word_vectors_cli similarity --word1 king --word2 queen
- python -m app.scripts.word_vectors_cli math --expression "king - man + woman" --topn 5
"""

import argparse
import json
import logging

from app.modules.word_vectors.module import (
    cosine_similarity_words,
    get_word_vector,
    word_math_from_expression,
)
from app.services.embedding_service import DEFAULT_MODEL_NAME, load_embedding_model
from app.utils.logging_config import setup_logger

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Build and parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Word embedding CLI")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="gensim model name to load")

    subparsers = parser.add_subparsers(dest="command", required=True)

    parser_vector = subparsers.add_parser("vector", help="Show the vector for a word")
    parser_vector.add_argument("--word", required=True, help="Word to inspect")
    parser_vector.add_argument("--decimals", type=int, default=4, help="Rounding precision")

    parser_similarity = subparsers.add_parser(
        "similarity",
        help="Compute cosine similarity between two words",
    )
    parser_similarity.add_argument("--word1", required=True, help="First word")
    parser_similarity.add_argument("--word2", required=True, help="Second word")

    parser_math = subparsers.add_parser("math", help="Perform expression-based word arithmetic")
    parser_math.add_argument("--expression", required=True, help='Expression like "king - man + woman"')
    parser_math.add_argument("--topn", type=int, default=10, help="Number of nearest words to return")
    parser_math.add_argument("--decimals", type=int, default=4, help="Rounding precision")

    return parser.parse_args()


def main() -> None:
    """Script entry point."""
    args = parse_args()
    model = load_embedding_model(args.model_name)

    if args.command == "vector":
        result = get_word_vector(args.word, model=model, decimals=args.decimals)
        logger.info("Resolved '%s' to '%s'", args.word, result.resolved_word)
        print(json.dumps(result.__dict__, indent=2))
        return

    if args.command == "similarity":
        result = cosine_similarity_words(args.word1, args.word2, model=model)
        logger.info("Resolved words: '%s' and '%s'", result.resolved_word1, result.resolved_word2)
        print(json.dumps(result.__dict__, indent=2))
        return

    result = word_math_from_expression(
        expression=args.expression,
        model=model,
        topn=args.topn,
        decimals=args.decimals,
    )
    output = {
        "expression": result.expression,
        "positive_words": result.positive_words,
        "negative_words": result.negative_words,
        "result_vector": result.result_vector,
        "neighbors": [neighbor.__dict__ for neighbor in result.neighbors],
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    setup_logger()
    main()
