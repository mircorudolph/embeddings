"""
Brief: Streamlit frontend for exploring pretrained word embeddings.

Inputs:
- CLI args: none (run through Streamlit).
- Files/paths: none.
- Env vars:
  - `LOG_LEVEL`: logging verbosity for backend logs.

Outputs:
- Interactive web UI with vector, similarity, and word-math results.

Usage (from project root):
- python -m streamlit run app/scripts/streamlit_app.py
"""

import logging

import streamlit as st

from app.modules.word_vectors.module import (
    cosine_similarity_words,
    get_word_vector,
    word_math_from_expression,
)
from app.services.embedding_service import (
    DEFAULT_MODEL_NAME,
    GENSIM_DATA_DIR,
    get_available_model_names,
    load_embedding_model,
)
from app.utils.logging_config import setup_logger

setup_logger()
logger = logging.getLogger(__name__)
DISPLAY_DECIMALS = 2


@st.cache_resource(show_spinner=False)
def get_model(model_name: str):
    """Load and cache the selected embedding model for the UI session."""
    return load_embedding_model(model_name)


@st.cache_data(show_spinner=False)
def get_model_options() -> list[str]:
    """Fetch available downloadable model names."""
    return get_available_model_names()


def render_word_vector_tab(model_name: str) -> None:
    """Render UI for single-word vector lookup."""
    st.subheader("Word Vector")
    word = st.text_input("Word", value="king", key="vector_word")
    st.caption(f"Vector values are displayed with fixed precision ({DISPLAY_DECIMALS} decimals).")

    if st.button("Show Vector", key="vector_button"):
        try:
            model = get_model(model_name)
            result = get_word_vector(word=word, model=model, decimals=DISPLAY_DECIMALS)
            st.success(f"Resolved to: {result.resolved_word}")
            st.write(f"Vector size: {len(result.vector)}")
            st.json(result.vector)
        except ValueError as error:
            st.error(str(error))


def render_similarity_tab(model_name: str) -> None:
    """Render UI for cosine similarity between two words."""
    st.subheader("Cosine Similarity")
    word1 = st.text_input("Word 1", value="king", key="sim_word1")
    word2 = st.text_input("Word 2", value="queen", key="sim_word2")

    if st.button("Compute Similarity", key="sim_button"):
        try:
            model = get_model(model_name)
            result = cosine_similarity_words(word1=word1, word2=word2, model=model)
            st.info(f"Resolved: {result.resolved_word1} vs {result.resolved_word2}")
            st.metric("Cosine similarity", f"{result.similarity:.4f}")
        except ValueError as error:
            st.error(str(error))


def render_word_math_tab(model_name: str) -> None:
    """Render UI for embedding arithmetic expressions."""
    st.subheader("Word Math")
    expression = st.text_input("Expression", value="king - man + woman", key="math_expression")
    topn = st.slider("Top N results", min_value=1, max_value=20, value=5, key="math_topn")
    st.caption(f"Result vector is displayed with fixed precision ({DISPLAY_DECIMALS} decimals).")

    if st.button("Run Word Math", key="math_button"):
        try:
            model = get_model(model_name)
            result = word_math_from_expression(
                expression=expression,
                model=model,
                topn=topn,
                decimals=DISPLAY_DECIMALS,
            )
            st.write("Positive words:", result.positive_words)
            st.write("Negative words:", result.negative_words)
            st.write("Result vector:")
            st.json(result.result_vector)

            if result.neighbors:
                st.write("Closest words:")
                st.table(
                    [{"word": item.word, "score": round(item.score, 4)} for item in result.neighbors]
                )
            else:
                st.warning("No nearest words found.")
        except ValueError as error:
            st.error(str(error))


def main() -> None:
    """Build and run the Streamlit app."""
    st.set_page_config(page_title="Word Embeddings Explorer", page_icon="🔎", layout="wide")
    st.title("Word Embeddings Explorer")
    st.caption("Explore vectors, similarity, and arithmetic with pretrained GloVe embeddings.")

    st.sidebar.header("Model")
    try:
        model_options = get_model_options()
    except Exception as error:  # noqa: BLE001
        logger.exception("Failed to fetch model catalog")
        st.sidebar.error(f"Could not fetch model list: {error}")
        st.stop()

    default_index = model_options.index(DEFAULT_MODEL_NAME) if DEFAULT_MODEL_NAME in model_options else 0
    model_name = st.sidebar.selectbox("Available models", options=model_options, index=default_index)
    st.sidebar.caption(f"Models are cached locally in `{GENSIM_DATA_DIR}`.")
    st.sidebar.caption("The selected model is downloaded the first time, then reused from cache.")

    try:
        model = get_model(model_name)
        st.sidebar.success("Model loaded")
        st.sidebar.write(f"Vocabulary size: {len(model.key_to_index):,}")
        st.sidebar.write(f"Vector size: {model.vector_size}")
    except Exception as error:  # noqa: BLE001
        logger.exception("Failed to load model")
        st.sidebar.error(f"Model load failed: {error}")
        st.stop()

    tab_vector, tab_similarity, tab_math = st.tabs(["Word Vector", "Similarity", "Word Math"])
    with tab_vector:
        render_word_vector_tab(model_name)
    with tab_similarity:
        render_similarity_tab(model_name)
    with tab_math:
        render_word_math_tab(model_name)


if __name__ == "__main__":
    main()
