"""Retrieve relevant ClaimWise chunks from persistent ChromaDB storage."""

import json
import math
from typing import Any

from claimwise.config import (
    get_embedding_model,
    get_query_embedding_task_type,
    get_relevance_threshold,
)
from claimwise.embeddings import EmbeddingError, generate_embeddings
from claimwise.vector_store import ChromaVectorStore


DEFAULT_TOP_K = 5


def _failed_result(
    *,
    query: str,
    document_id: str | None,
    code: str,
    message: str,
    top_k: int,
    threshold: float | None,
    distance_metric: str | None = None,
) -> dict[str, Any]:
    return {
        "query": query,
        "document_id": document_id,
        "status": "failed",
        "top_k": top_k,
        "relevance_threshold": threshold,
        "distance_metric": distance_metric,
        "chunks_retrieved": 0,
        "chunks": [],
        "warnings": [],
        "errors": [{"code": code, "message": message}],
    }


def _parse_metadata_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped or stripped[0] not in "[{":
        return value
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return value
    if isinstance(parsed, (dict, list)):
        return parsed
    return value


def _metadata_for_result(metadata: dict[str, Any]) -> dict[str, Any]:
    parsed = {
        key: _parse_metadata_value(value)
        for key, value in metadata.items()
    }
    parsed.setdefault("document_id", None)
    parsed.setdefault("page_refs", [])
    parsed.setdefault("source_block_ids", [])
    return parsed


def _clause_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "node_id",
        "parent_node_id",
        "node_kind",
        "section_number",
        "section_heading",
        "clause_number",
        "clause_heading",
        "heading_path",
        "hierarchy",
        "content_type",
        "content_types",
    )
    return {
        key: metadata.get(key)
        for key in keys
        if key in metadata
    }


def _distance_metric(store: Any) -> str:
    collection = getattr(store, "collection", None)
    configuration = getattr(collection, "configuration", None)
    if not isinstance(configuration, dict):
        return "l2"
    hnsw = configuration.get("hnsw")
    if not isinstance(hnsw, dict):
        return "l2"
    return hnsw.get("space", "l2")


def _stored_embedding_dimension(store: Any) -> int | None:
    collection = getattr(store, "collection", None)
    if collection is None:
        return None
    result = collection.get(limit=1, include=["embeddings"])
    embeddings = result.get("embeddings")
    if embeddings is None:
        return None
    try:
        if len(embeddings) == 0:
            return None
        return len(embeddings[0])
    except (TypeError, IndexError):
        return None


def _stored_embedding_model(store: Any) -> str | None:
    collection = getattr(store, "collection", None)
    if collection is None:
        return None
    result = collection.get(limit=1, include=["metadatas"])
    metadatas = result.get("metadatas")
    if not isinstance(metadatas, list) or not metadatas:
        return None
    metadata = metadatas[0]
    if not isinstance(metadata, dict):
        return None
    model = metadata.get("embedding_model")
    return model if isinstance(model, str) and model else None


def _validate_top_k(top_k: int) -> None:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be an integer.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")


def _validate_threshold(threshold: float) -> None:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("relevance_threshold must be a number.")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("relevance_threshold cannot be negative.")


def _query_result(
    *,
    query: str,
    document_id: str | None,
    top_k: int,
    threshold: float,
    distance_metric: str,
    raw_result: dict[str, Any],
) -> dict[str, Any]:
    ids = raw_result.get("ids", [[]])
    documents = raw_result.get("documents", [[]])
    metadatas = raw_result.get("metadatas", [[]])
    distances = raw_result.get("distances", [[]])

    id_row = ids[0] if ids else []
    document_row = documents[0] if documents else []
    metadata_row = metadatas[0] if metadatas else []
    distance_row = distances[0] if distances else []

    chunks = []
    for index, chunk_id in enumerate(id_row):
        if index >= len(document_row) or index >= len(metadata_row):
            continue
        if index >= len(distance_row):
            continue

        distance = distance_row[index]
        if not isinstance(distance, (int, float)):
            continue
        if distance > threshold:
            continue

        metadata = metadata_row[index]
        if not isinstance(metadata, dict):
            metadata = {}
        parsed_metadata = _metadata_for_result(metadata)
        chunks.append(
            {
                "chunk_id": chunk_id,
                "text": document_row[index],
                "document_id": parsed_metadata.get("document_id"),
                "page_refs": parsed_metadata.get("page_refs", []),
                "distance": float(distance),
                "distance_metric": distance_metric,
                "clause_metadata": _clause_metadata(parsed_metadata),
                "metadata": parsed_metadata,
            }
        )

    status = "completed" if chunks else "no_matches"
    return {
        "query": query,
        "document_id": document_id,
        "status": status,
        "top_k": top_k,
        "relevance_threshold": threshold,
        "distance_metric": distance_metric,
        "chunks_retrieved": len(chunks),
        "chunks": chunks,
        "warnings": [],
        "errors": [],
    }


def retrieve_relevant_chunks(
    query: str,
    *,
    document_id: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    relevance_threshold: float | None = None,
    store: Any | None = None,
    embedding_client: Any | None = None,
    embedding_model: str | None = None,
    embedding_task_type: str | None = None,
    persist_directory: str | None = None,
    collection_name: str | None = None,
) -> dict[str, Any]:
    """Retrieve relevant chunks for a query using Gemini and ChromaDB."""
    if not isinstance(query, str) or not query.strip():
        return _failed_result(
            query=query,
            document_id=document_id,
            code="invalid_query",
            message="query must be a non-empty string.",
            top_k=top_k,
            threshold=relevance_threshold,
        )

    try:
        _validate_top_k(top_k)
    except (TypeError, ValueError) as exc:
        return _failed_result(
            query=query,
            document_id=document_id,
            code="invalid_top_k",
            message=str(exc),
            top_k=top_k,
            threshold=relevance_threshold,
        )

    if document_id is not None and (
        not isinstance(document_id, str) or not document_id.strip()
    ):
        return _failed_result(
            query=query,
            document_id=document_id,
            code="invalid_document_id",
            message="document_id must be a non-empty string.",
            top_k=top_k,
            threshold=relevance_threshold,
        )

    try:
        if relevance_threshold is None:
            threshold = get_relevance_threshold()
        else:
            _validate_threshold(relevance_threshold)
            threshold = float(relevance_threshold)
        _validate_threshold(threshold)
    except (TypeError, ValueError) as exc:
        return _failed_result(
            query=query,
            document_id=document_id,
            code="invalid_threshold",
            message=str(exc),
            top_k=top_k,
            threshold=relevance_threshold,
        )

    selected_model = embedding_model or get_embedding_model()
    selected_task_type = (
        embedding_task_type or get_query_embedding_task_type()
    )

    try:
        query_embeddings = generate_embeddings(
            [{"text": query}],
            client=embedding_client,
            model=selected_model,
            task_type=selected_task_type,
        )
    except (EmbeddingError, TypeError, ValueError, RuntimeError, OSError) as exc:
        return _failed_result(
            query=query,
            document_id=document_id,
            code="embedding_failure",
            message=f"{type(exc).__name__}: {exc}",
            top_k=top_k,
            threshold=threshold,
        )

    if (
        not isinstance(query_embeddings, list)
        or len(query_embeddings) != 1
        or not query_embeddings[0]
    ):
        return _failed_result(
            query=query,
            document_id=document_id,
            code="invalid_embedding",
            message="Query embedding generation returned an invalid result.",
            top_k=top_k,
            threshold=threshold,
        )

    query_embedding = query_embeddings[0]
    owns_store = store is None
    try:
        vector_store = store or ChromaVectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
    except Exception as exc:
        return _failed_result(
            query=query,
            document_id=document_id,
            code="storage_failure",
            message=f"{type(exc).__name__}: {exc}",
            top_k=top_k,
            threshold=threshold,
        )

    try:
        distance_metric = _distance_metric(vector_store)
        if distance_metric not in ("l2", "cosine", "ip"):
            return _failed_result(
                query=query,
                document_id=document_id,
                code="unsupported_distance_metric",
                message=f"Unsupported ChromaDB distance metric: {distance_metric}",
                top_k=top_k,
                threshold=threshold,
                distance_metric=distance_metric,
            )

        stored_dimension = _stored_embedding_dimension(vector_store)
        if (
            stored_dimension is not None
            and stored_dimension != len(query_embedding)
        ):
            return _failed_result(
                query=query,
                document_id=document_id,
                code="dimension_mismatch",
                message=(
                    f"Query embedding dimension {len(query_embedding)} does "
                    f"not match stored dimension {stored_dimension}."
                ),
                top_k=top_k,
                threshold=threshold,
                distance_metric=distance_metric,
            )

        stored_model = _stored_embedding_model(vector_store)
        if stored_model and stored_model != selected_model:
            return _failed_result(
                query=query,
                document_id=document_id,
                code="model_mismatch",
                message=(
                    f"Query model {selected_model} does not match "
                    f"stored model {stored_model}."
                ),
                top_k=top_k,
                threshold=threshold,
                distance_metric=distance_metric,
            )

        where = (
            {"document_id": document_id}
            if document_id is not None
            else None
        )
        raw_result = vector_store.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        result = _query_result(
            query=query,
            document_id=document_id,
            top_k=top_k,
            threshold=threshold,
            distance_metric=distance_metric,
            raw_result=raw_result,
        )
    except Exception as exc:
        return _failed_result(
            query=query,
            document_id=document_id,
            code="retrieval_failure",
            message=f"{type(exc).__name__}: {exc}",
            top_k=top_k,
            threshold=threshold,
            distance_metric=_distance_metric(vector_store),
        )
    finally:
        if owns_store:
            vector_store.close()

    return result
