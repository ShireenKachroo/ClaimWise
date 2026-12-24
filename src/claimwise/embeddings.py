"""Generate Gemini embeddings for structured ClaimWise chunks."""

from typing import Any

from google import genai
from google.genai import errors, types

from claimwise.config import (
    get_embedding_model,
    get_embedding_task_type,
    get_gemini_api_key,
)


DEFAULT_BATCH_SIZE = 100


class EmbeddingError(Exception):
    """Raised when embedding generation fails."""


class EmbeddingResponseError(EmbeddingError):
    """Raised when Gemini returns an invalid embedding response."""


def _validate_batch_size(batch_size: int) -> None:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer.")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")


def _chunk_texts(chunks: list[dict[str, Any]]) -> list[str]:
    texts = []
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise TypeError("Every chunk must be a dictionary.")
        text = chunk.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Every chunk must contain non-empty text.")
        texts.append(text)
    return texts


def _embedding_values(response: Any, expected_count: int) -> list[list[float]]:
    embeddings = getattr(response, "embeddings", None)
    if not isinstance(embeddings, list) or len(embeddings) != expected_count:
        raise EmbeddingResponseError(
            "Gemini returned an unexpected number of embeddings."
        )

    vectors = []
    for embedding in embeddings:
        values = getattr(embedding, "values", None)
        if not isinstance(values, list) or not values:
            raise EmbeddingResponseError(
                "Gemini returned an embedding without numeric values."
            )
        try:
            vector = [float(value) for value in values]
        except (TypeError, ValueError) as exc:
            raise EmbeddingResponseError(
                "Gemini returned non-numeric embedding values."
            ) from exc

        if any(value != value or value in (float("inf"), float("-inf")) for value in vector):
            raise EmbeddingResponseError(
                "Gemini returned a non-finite embedding value."
            )
        vectors.append(vector)

    return vectors


def generate_embeddings(
    chunks: list[dict[str, Any]],
    *,
    client: Any | None = None,
    model: str | None = None,
    task_type: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[float]]:
    """Generate document embeddings for structured chunks."""
    if not isinstance(chunks, list):
        raise TypeError("chunks must be a list.")
    if not chunks:
        return []

    _validate_batch_size(batch_size)
    texts = _chunk_texts(chunks)
    selected_model = model or get_embedding_model()
    selected_task_type = task_type or get_embedding_task_type()
    owns_client = client is None

    if owns_client:
        try:
            client = genai.Client(api_key=get_gemini_api_key())
        except ValueError as exc:
            raise EmbeddingError(
                "Gemini API key is not configured."
            ) from exc

    vectors = []
    try:
        config = types.EmbedContentConfig(task_type=selected_task_type)
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            try:
                response = client.models.embed_content(
                    model=selected_model,
                    contents=batch,
                    config=config,
                )
            except errors.APIError as exc:
                raise EmbeddingError(
                    f"Gemini embedding request failed with code {exc.code}."
                ) from exc
            vectors.extend(_embedding_values(response, len(batch)))
    finally:
        if owns_client:
            client.close()

    return vectors
