"""Persist ClaimWise chunks and embeddings in ChromaDB."""

import json
from typing import Any

import chromadb

from claimwise.config import (
    get_chroma_collection_name,
    get_chroma_persist_directory,
)


def _json_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _flatten_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    flattened = {}
    for key, value in metadata.items():
        if value is None or isinstance(value, (str, int, float, bool)):
            flattened[key] = value
        elif isinstance(value, list) and all(
            isinstance(item, (str, int, float, bool))
            for item in value
        ):
            flattened[key] = value if value else _json_value(value)
        elif isinstance(value, (dict, tuple, list)):
            flattened[key] = _json_value(value)
        else:
            flattened[key] = str(value)
    return flattened


def _chunk_document_id(chunk: dict[str, Any]) -> str:
    document_id = chunk.get("document_id")
    metadata = chunk.get("metadata")
    if not document_id and isinstance(metadata, dict):
        document_id = metadata.get("document_id")
    if not isinstance(document_id, str) or not document_id:
        raise ValueError("Every chunk must have a document_id.")
    return document_id


def _chunk_metadata(chunk: dict[str, Any]) -> dict[str, Any]:
    metadata = chunk.get("metadata")
    if not isinstance(metadata, dict):
        raise TypeError("Every chunk must contain a metadata dictionary.")
    metadata = dict(metadata)
    metadata["document_id"] = _chunk_document_id(chunk)
    return _flatten_metadata(metadata)


def _validate_embedding(embedding: list[float]) -> list[float]:
    if not isinstance(embedding, list) or not embedding:
        raise ValueError("Every embedding must be a non-empty list.")
    try:
        vector = [float(value) for value in embedding]
    except (TypeError, ValueError) as exc:
        raise ValueError("Every embedding must contain numeric values.") from exc
    if any(
        value != value or value in (float("inf"), float("-inf"))
        for value in vector
    ):
        raise ValueError("Every embedding must contain finite values.")
    return vector


class ChromaVectorStore:
    """Persist chunks and precomputed embeddings in a Chroma collection."""

    def __init__(
        self,
        *,
        persist_directory: str | None = None,
        collection_name: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.persist_directory = (
            persist_directory or get_chroma_persist_directory()
        )
        self.collection_name = (
            collection_name or get_chroma_collection_name()
        )
        self.client = client or chromadb.PersistentClient(
            path=self.persist_directory
        )
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=None,
        )

    def __enter__(self) -> "ChromaVectorStore":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the persistent Chroma client."""
        self.client.close()

    def index_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> dict[str, Any]:
        """Replace existing records for each document and add the new chunks."""
        if not isinstance(chunks, list) or not isinstance(embeddings, list):
            raise TypeError("chunks and embeddings must be lists.")
        if len(chunks) != len(embeddings):
            raise ValueError(
                "chunks and embeddings must contain the same number of items."
            )
        if not chunks:
            return {"indexed": 0, "document_ids": []}

        grouped: dict[str, list[tuple[dict[str, Any], list[float]]]] = {}
        seen_chunk_ids = set()

        for chunk, embedding in zip(chunks, embeddings):
            if not isinstance(chunk, dict):
                raise TypeError("Every chunk must be a dictionary.")
            embedding = _validate_embedding(embedding)

            chunk_id = chunk.get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id:
                raise ValueError("Every chunk must have a stable chunk_id.")
            if chunk_id in seen_chunk_ids:
                raise ValueError(f"Duplicate chunk_id: {chunk_id}")
            seen_chunk_ids.add(chunk_id)

            document_id = _chunk_document_id(chunk)
            grouped.setdefault(document_id, []).append((chunk, embedding))

        prepared = {}
        for document_id, document_chunks in grouped.items():
            ids = [chunk["chunk_id"] for chunk, _ in document_chunks]
            documents = [chunk.get("text") for chunk, _ in document_chunks]
            if any(not isinstance(text, str) or not text for text in documents):
                raise ValueError("Every chunk must contain non-empty text.")

            metadatas = [
                _chunk_metadata(chunk)
                for chunk, _ in document_chunks
            ]
            vectors = [embedding for _, embedding in document_chunks]
            prepared[document_id] = (ids, documents, metadatas, vectors)

        for document_id, prepared_document in prepared.items():
            ids, documents, metadatas, vectors = prepared_document
            self.collection.delete(where={"document_id": document_id})
            self.collection.upsert(
                ids=ids,
                embeddings=vectors,
                documents=documents,
                metadatas=metadatas,
            )

        return {
            "indexed": len(chunks),
            "document_ids": sorted(grouped),
        }

    def get_document_chunks(self, document_id: str) -> dict[str, Any]:
        """Return stored chunks for one document."""
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("document_id must be a non-empty string.")
        return self.collection.get(
            where={"document_id": document_id},
            include=["documents", "metadatas", "embeddings"],
        )

    def delete_document(self, document_id: str) -> None:
        """Delete all records belonging to one document."""
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("document_id must be a non-empty string.")
        self.collection.delete(where={"document_id": document_id})

    def count(self) -> int:
        return self.collection.count()
