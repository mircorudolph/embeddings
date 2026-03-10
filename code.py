"""
Brief: Backwards-compatible entrypoint that forwards to the modular CLI.

Inputs:
- CLI args: same as `python -m app.scripts.word_vectors_cli ...`
- Files/paths: none.
- Env vars: same as CLI script (`LOG_LEVEL`).

Outputs:
- Same stdout output as `app.scripts.word_vectors_cli`.

Usage (from project root):
- python code.py vector --word king
- python code.py similarity --word1 king --word2 queen
- python code.py math --expression "king - man + woman"
"""

from app.scripts.word_vectors_cli import main


if __name__ == "__main__":
    main()