"""Tests for Gemini query embedding and ChromaDB retrieval."""

import tempfile
import unittest
from unittest.mock import Mock, patch

from google.genai import errors

from claimwise.retrieval import retrieve_relevant_chunks
from claimwise.vector_store import ChromaVectorStore


def _embedding_client(vector: list[float] | None = None) -> Mock:
    client = Mock()
    response = Mock()
    response.embeddings = [
        Mock(values=vector or [0.0, 0.0])
    ]
    client.models.embed_content.return_value = response
    return client


def _chunk(
    chunk_id: str,
    document_id: str,
    text: str,
    *,
    page_refs: list[int] | None = None,
    section: str = "3",
    clause: str = "3.1",
) -> dict:
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "text": text,
        "metadata": {
            "document_id": document_id,
            "embedding_model": "gemini-embedding-001",
            "content_type": "clause",
            "content_types": ["section", "clause", "paragraph"],
            "chunk_index": 0,
            "chunk_order": 0,
            "node_id": f"node-{clause}",
            "parent_node_id": f"node-{section}",
            "node_kind": "clause",
            "section_number": section,
            "section_heading": "Base Coverage",
            "clause_number": clause,
            "clause_heading": "Hospitalization Expenses",
            "heading_path": ["Base Coverage", "Hospitalization Expenses"],
            "hierarchy": {
                "status": "explicit",
                "confidence": "high",
                "basis": ["numbering"],
            },
            "page_refs": page_refs or [1],
            "source_block_ids": ["p1-b1"],
        },
    }


class RetrieveRelevantChunksTests(unittest.TestCase):
    def test_successful_retrieval_preserves_text_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with ChromaVectorStore(
                persist_directory=directory,
                collection_name="claimwise_test",
            ) as store:
                chunk = _chunk(
                    "doc-chunk-0",
                    "doc",
                    "Original hospitalization text.",
                    page_refs=[1, 2],
                )
                store.index_chunks([chunk], [[0.0, 0.0]])
                client = _embedding_client([0.0, 0.0])

                result = retrieve_relevant_chunks(
                    "hospitalization",
                    document_id="doc",
                    top_k=1,
                    relevance_threshold=1.0,
                    store=store,
                    embedding_client=client,
                )

                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["chunks_retrieved"], 1)
                self.assertEqual(result["chunks"][0]["chunk_id"], "doc-chunk-0")
                self.assertEqual(
                    result["chunks"][0]["text"],
                    "Original hospitalization text.",
                )
                self.assertEqual(result["chunks"][0]["document_id"], "doc")
                self.assertEqual(result["chunks"][0]["page_refs"], [1, 2])
                self.assertEqual(
                    result["chunks"][0]["clause_metadata"]["clause_number"],
                    "3.1",
                )
                self.assertEqual(
                    result["chunks"][0]["distance_metric"],
                    "l2",
                )
                call = client.models.embed_content.call_args
                self.assertEqual(
                    call.kwargs["config"].task_type,
                    "RETRIEVAL_QUERY",
                )

    def test_top_k_and_document_filter_are_applied(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with ChromaVectorStore(
                persist_directory=directory,
                collection_name="claimwise_test",
            ) as store:
                chunks = [
                    _chunk("a-0", "doc-a", "A zero.", page_refs=[1]),
                    _chunk("a-1", "doc-a", "A one.", page_refs=[2]),
                    _chunk("b-0", "doc-b", "B zero.", page_refs=[3]),
                ]
                store.index_chunks(
                    chunks,
                    [[0.0, 0.0], [0.1, 0.0], [0.2, 0.0]],
                )

                result = retrieve_relevant_chunks(
                    "coverage",
                    document_id="doc-a",
                    top_k=2,
                    relevance_threshold=2.0,
                    store=store,
                    embedding_client=_embedding_client([0.0, 0.0]),
                )

                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["chunks_retrieved"], 2)
                self.assertEqual(
                    {chunk["document_id"] for chunk in result["chunks"]},
                    {"doc-a"},
                )
                self.assertEqual(result["top_k"], 2)

    def test_threshold_filters_less_relevant_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with ChromaVectorStore(
                persist_directory=directory,
                collection_name="claimwise_test",
            ) as store:
                chunks = [
                    _chunk("near", "doc", "Near."),
                    _chunk("far", "doc", "Far."),
                ]
                store.index_chunks(
                    chunks,
                    [[0.0, 0.0], [2.0, 0.0]],
                )

                result = retrieve_relevant_chunks(
                    "coverage",
                    relevance_threshold=0.5,
                    top_k=2,
                    store=store,
                    embedding_client=_embedding_client([0.0, 0.0]),
                )

                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["chunks_retrieved"], 1)
                self.assertEqual(result["chunks"][0]["chunk_id"], "near")
                self.assertLessEqual(result["chunks"][0]["distance"], 0.5)

    def test_empty_query_is_rejected_before_embedding(self) -> None:
        with patch("claimwise.retrieval.generate_embeddings") as embed:
            result = retrieve_relevant_chunks(
                "   ",
                store=Mock(),
            )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "invalid_query")
        embed.assert_not_called()

    def test_no_matches_returns_empty_completed_status(self) -> None:
        store = Mock()
        store.collection.configuration = {"hnsw": {"space": "l2"}}
        store.collection.get.side_effect = [
            {"embeddings": [[0.0, 0.0]]},
            {"metadatas": [{"embedding_model": "gemini-embedding-001"}]},
        ]
        store.collection.query.return_value = {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }

        result = retrieve_relevant_chunks(
            "coverage",
            relevance_threshold=1.0,
            store=store,
            embedding_client=_embedding_client([0.0, 0.0]),
        )

        self.assertEqual(result["status"], "no_matches")
        self.assertEqual(result["chunks_retrieved"], 0)
        self.assertEqual(result["chunks"], [])

    def test_embedding_api_failure_is_reported(self) -> None:
        client = Mock()
        client.models.embed_content.side_effect = errors.APIError(
            500,
            {"error": {"message": "test failure"}},
        )

        result = retrieve_relevant_chunks(
            "coverage",
            store=Mock(),
            embedding_client=client,
        )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "embedding_failure")

    def test_chroma_retrieval_failure_is_reported(self) -> None:
        store = Mock()
        store.collection.configuration = {"hnsw": {"space": "l2"}}
        store.collection.get.side_effect = [
            {"embeddings": [[0.0, 0.0]]},
            {"metadatas": [{"embedding_model": "gemini-embedding-001"}]},
        ]
        store.collection.query.side_effect = RuntimeError("query failed")

        result = retrieve_relevant_chunks(
            "coverage",
            store=store,
            embedding_client=_embedding_client([0.0, 0.0]),
        )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "retrieval_failure")

    def test_dimension_mismatch_is_reported(self) -> None:
        store = Mock()
        store.collection.configuration = {"hnsw": {"space": "l2"}}
        store.collection.get.return_value = {
            "embeddings": [[0.0, 0.0, 0.0]],
        }

        result = retrieve_relevant_chunks(
            "coverage",
            store=store,
            embedding_client=_embedding_client([0.0, 0.0]),
        )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "dimension_mismatch")

    def test_model_mismatch_is_reported(self) -> None:
        store = Mock()
        store.collection.configuration = {"hnsw": {"space": "l2"}}
        store.collection.get.side_effect = [
            {"embeddings": [[0.0, 0.0]]},
            {"metadatas": [{"embedding_model": "other-model"}]},
        ]

        result = retrieve_relevant_chunks(
            "coverage",
            store=store,
            embedding_client=_embedding_client([0.0, 0.0]),
        )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "model_mismatch")


if __name__ == "__main__":
    unittest.main()
