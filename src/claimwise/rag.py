"""Orchestrate retrieval and grounded answer generation."""

from typing import Any

from google import genai

from claimwise.config import get_gemini_api_key
from claimwise.generation import generate_answer
from claimwise.retrieval import DEFAULT_TOP_K, retrieve_relevant_chunks
from claimwise.schemas import AnswerResponse


def _failed_response(message: str) -> AnswerResponse:
    return AnswerResponse(
        answer="",
        citations=[],
        insufficient_evidence=True,
        limitations=[message],
        status="failed",
        errors=[message],
    )


def answer_question(
    question: str,
    document_id: str | None = None,
    *,
    top_k: int = DEFAULT_TOP_K,
    relevance_threshold: float | None = None,
    store: Any | None = None,
    gemini_client: Any | None = None,
    embedding_model: str | None = None,
    embedding_task_type: str | None = None,
    generation_model: str | None = None,
    persist_directory: str | None = None,
    collection_name: str | None = None,
) -> AnswerResponse:
    """Retrieve policy evidence and generate a grounded answer."""
    if not isinstance(question, str) or not question.strip():
        return _failed_response("question must be a non-empty string.")

    owns_client = gemini_client is None
    if owns_client:
        try:
            gemini_client = genai.Client(api_key=get_gemini_api_key())
        except ValueError as exc:
            return _failed_response(
                f"Gemini client setup failed: {exc}"
            )

    try:
        retrieval_result = retrieve_relevant_chunks(
            question,
            document_id=document_id,
            top_k=top_k,
            relevance_threshold=relevance_threshold,
            store=store,
            embedding_client=gemini_client,
            embedding_model=embedding_model,
            embedding_task_type=embedding_task_type,
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
        return generate_answer(
            question,
            retrieval_result,
            client=gemini_client,
            model=generation_model,
        )
    except Exception as exc:
        return _failed_response(
            f"RAG orchestration failed: {type(exc).__name__}: {exc}"
        )
    finally:
        if owns_client:
            gemini_client.close()
