from functools import lru_cache

from app.config import settings


MODEL_NAME = settings.dense_model


@lru_cache(maxsize=1)
def _get_model():
    """Load the dense embedding model only when first needed."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def embed_text(text: str) -> list[float]:
    """Convert one text string into a 384-dimensional embedding."""
    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    model = _get_model()

    vector = model.encode(
        text,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    return vector.tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Convert multiple texts into embedding vectors in one call."""
    if not texts:
        return []

    if any(not text.strip() for text in texts):
        raise ValueError("Texts cannot contain empty strings.")

    model = _get_model()

    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        batch_size=32,
        show_progress_bar=False,
    )

    return vectors.tolist()