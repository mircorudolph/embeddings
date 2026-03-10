# Embeddings Demo

Modular word-embedding demo built on pretrained GloVe vectors, with both a CLI and a Streamlit frontend.

## Install

### With uv

```bash
uv sync
```

### With pip

```bash
python -m venv .venv
.\.venv\Scripts\activate.bat
pip install -e .
```

## Run

### Streamlit frontend

```bash
python -m streamlit run app/scripts/streamlit_app.py
```

Notes:
- The app shows a dropdown with all downloadable gensim models.
- Models are not all loaded at startup. Only the model you select is loaded.
- First load downloads the model; later runs use the local cache (`.cache/gensim-data` by default).

### CLI

Show a word vector:

```bash
python -m app.scripts.word_vectors_cli vector --word king
```

Cosine similarity:

```bash
python -m app.scripts.word_vectors_cli similarity --word1 king --word2 queen
```

Word math:

```bash
python -m app.scripts.word_vectors_cli math --expression "king - man + woman" --topn 5
```

Preload model(s) into cache:

```bash
python -m app.scripts.preload_models --model-names glove-wiki-gigaword-300
```

List available models:

```bash
python -m app.scripts.preload_models --list
```

## Docker

Build:

```bash
docker build -t embeddings-app .
```

Run:

```bash
docker run -it --rm -p 8501:8501 embeddings-app
```

## Common workflows

Run tests:

```bash
pytest
```
