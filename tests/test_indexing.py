"""Tests for the end-to-end ClaimWise document indexing pipeline."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pymupdf

from claimwise.embeddings import EmbeddingError
from claimwise.indexing import index_document
from claimwise.vector_store import ChromaVectorStore


def _create_pdf(text: str = "1.\nCoverage\nCoverage text.") -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def _embedding_client() -> Mock:
    client = Mock()

    def embed_content(*, contents, **_kwargs) -> Mock:
        response = Mock()
        response.embeddings = [
            Mock(values=[0.1, 0.2])
            for _ in contents
        ]
        return response

    client.models.embed_content.side_effect = embed_content
    return client


def _extraction() -> dict:
    return {
        "status": "complete",
        "source_filename": "policy.pdf",
        "metadata": {
            "title": "Test Policy",
            "author": "Test Author",
            "subject": "Test Subject",
            "page_count": 1,
        },
        "pages": [
            {
                "page_index": 0,
                "physical_page_number": 1,
                "status": "extracted",
                "page_text": "Coverage",
                "text_blocks": [],
                "text_char_count": 8,
                "warnings": [],
            }
        ],
        "errors": [],
    }


def _structured() -> dict:
    return {
        "schema_version": "1",
        "status": "complete",
        "source": {
            "filename": "policy.pdf",
            "metadata": {
                "title": "Test Policy",
                "author": "Test Author",
                "subject": "Test Subject",
                "page_count": 1,
            },
            "extraction_status": "complete",
        },
        "source_blocks": [],
        "nodes": [],
        "unclassified": [],
        "cross_references": [],
        "warnings": [],
        "errors": [],
    }


def _chunk(chunk_id: str, document_id: str, text: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "text": text,
        "metadata": {
            "document_id": document_id,
            "content_type": "clause",
            "content_types": ["clause"],
            "chunk_index": 0,
            "chunk_order": 0,
            "page_refs": [1],
            "source_block_ids": [],
        },
    }


class IndexDocumentTests(unittest.TestCase):
    def test_successful_pipeline_saves_artifacts_and_indexes(self) -> None:
        pdf_bytes = _create_pdf()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = ChromaVectorStore(
                persist_directory=str(root / "chroma"),
                collection_name="claimwise_test",
            )
            try:
                result = index_document(
                    pdf_bytes,
                    "policy.pdf",
                    document_id="stable-document",
                    artifact_root=root / "artifacts",
                    store=store,
                    embedding_client=_embedding_client(),
                )

                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["document_id"], "stable-document")
                self.assertEqual(result["original_filename"], "policy.pdf")
                self.assertEqual(result["pages_processed"], 1)
                self.assertGreater(result["chunks_generated"], 0)
                self.assertEqual(
                    result["chunks_indexed"],
                    result["chunks_generated"],
                )
                self.assertEqual(result["errors"], [])

                for stage in ("extracted", "structured", "chunks"):
                    artifact_path = Path(result["artifacts"][stage])
                    self.assertTrue(artifact_path.is_file())
                    with artifact_path.open("r", encoding="utf-8") as artifact:
                        json.load(artifact)

                stored = store.get_document_chunks("stable-document")
                self.assertEqual(
                    len(stored["ids"]),
                    result["chunks_generated"],
                )
                self.assertEqual(
                    stored["metadatas"][0]["document_id"],
                    "stable-document",
                )
                self.assertEqual(
                    stored["metadatas"][0]["embedding_model"],
                    "gemini-embedding-001",
                )
            finally:
                store.close()

    def test_processing_stage_execution_order(self) -> None:
        call_order = []
        extraction = _extraction()
        structured = _structured()
        chunks = [_chunk("doc-chunk-0", "doc", "Coverage")]
        store = Mock()

        with patch(
            "claimwise.indexing.extract_pdf",
            side_effect=lambda *_args: (
                call_order.append("extract")
                or extraction
            ),
        ), patch(
            "claimwise.indexing.reconstruct_document",
            side_effect=lambda *_args: (
                call_order.append("structure")
                or structured
            ),
        ), patch(
            "claimwise.indexing.chunk_document",
            side_effect=lambda *_args, **_kwargs: (
                call_order.append("chunk")
                or chunks
            ),
        ), patch(
            "claimwise.indexing.generate_embeddings",
            side_effect=lambda *_args, **_kwargs: (
                call_order.append("embed")
                or [[0.1, 0.2]]
            ),
        ):
            store.index_chunks.side_effect = lambda *_args: (
                call_order.append("store")
                or {"indexed": 1, "document_ids": ["doc"]}
            )

            result = index_document(
                b"pdf bytes",
                "policy.pdf",
                document_id="doc",
                save_artifacts=False,
                store=store,
                embedding_client=Mock(),
            )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(
            call_order,
            ["extract", "structure", "chunk", "embed", "store"],
        )

    def test_invalid_pdf_returns_explicit_failure(self) -> None:
        store = Mock()

        result = index_document(
            b"not a PDF",
            "bad.pdf",
            save_artifacts=False,
            store=store,
        )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "invalid_pdf")
        store.index_chunks.assert_not_called()

    def test_empty_extraction_returns_explicit_failure(self) -> None:
        extraction = _extraction()
        extraction["pages"] = []
        store = Mock()

        with patch(
            "claimwise.indexing.extract_pdf",
            return_value=extraction,
        ):
            result = index_document(
                b"pdf bytes",
                "empty.pdf",
                document_id="empty",
                save_artifacts=False,
                store=store,
            )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "empty_extraction")
        store.index_chunks.assert_not_called()

    def test_embedding_failure_is_reported_without_storage(self) -> None:
        store = Mock()
        chunks = [_chunk("doc-chunk-0", "doc", "Coverage")]

        with patch(
            "claimwise.indexing.extract_pdf",
            return_value=_extraction(),
        ), patch(
            "claimwise.indexing.reconstruct_document",
            return_value=_structured(),
        ), patch(
            "claimwise.indexing.chunk_document",
            return_value=chunks,
        ), patch(
            "claimwise.indexing.generate_embeddings",
            side_effect=EmbeddingError("embedding failed"),
        ):
            result = index_document(
                b"pdf bytes",
                "policy.pdf",
                document_id="doc",
                save_artifacts=False,
                store=store,
            )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "embedding_failure")
        store.index_chunks.assert_not_called()

    def test_chroma_failure_is_reported_without_success_status(self) -> None:
        store = Mock()
        store.index_chunks.side_effect = RuntimeError("storage failed")
        chunks = [_chunk("doc-chunk-0", "doc", "Coverage")]

        with patch(
            "claimwise.indexing.extract_pdf",
            return_value=_extraction(),
        ), patch(
            "claimwise.indexing.reconstruct_document",
            return_value=_structured(),
        ), patch(
            "claimwise.indexing.chunk_document",
            return_value=chunks,
        ), patch(
            "claimwise.indexing.generate_embeddings",
            return_value=[[0.1, 0.2]],
        ):
            result = index_document(
                b"pdf bytes",
                "policy.pdf",
                document_id="doc",
                save_artifacts=False,
                store=store,
            )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "storage_failure")
        self.assertEqual(result["chunks_indexed"], 0)

    def test_chroma_client_construction_failure_is_reported(self) -> None:
        chunks = [_chunk("doc-chunk-0", "doc", "Coverage")]

        with patch(
            "claimwise.indexing.extract_pdf",
            return_value=_extraction(),
        ), patch(
            "claimwise.indexing.reconstruct_document",
            return_value=_structured(),
        ), patch(
            "claimwise.indexing.chunk_document",
            return_value=chunks,
        ), patch(
            "claimwise.indexing.generate_embeddings",
            return_value=[[0.1, 0.2]],
        ), patch(
            "claimwise.indexing.ChromaVectorStore",
            side_effect=RuntimeError("client failed"),
        ):
            result = index_document(
                b"pdf bytes",
                "policy.pdf",
                document_id="doc",
                save_artifacts=False,
            )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "storage_failure")

    def test_zero_chunks_returns_explicit_failure(self) -> None:
        store = Mock()

        with patch(
            "claimwise.indexing.extract_pdf",
            return_value=_extraction(),
        ), patch(
            "claimwise.indexing.reconstruct_document",
            return_value=_structured(),
        ), patch(
            "claimwise.indexing.chunk_document",
            return_value=[],
        ):
            result = index_document(
                b"pdf bytes",
                "policy.pdf",
                document_id="doc",
                save_artifacts=False,
                store=store,
            )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "zero_chunks")
        store.index_chunks.assert_not_called()

    def test_reindex_replaces_old_chunks_for_same_document(self) -> None:
        old_chunks = [
            _chunk("stable-chunk-0", "stable", "Old first."),
            _chunk("stable-chunk-1", "stable", "Old second."),
        ]
        new_chunks = [
            _chunk("stable-chunk-0", "stable", "New first.")
        ]

        with tempfile.TemporaryDirectory() as directory:
            store = ChromaVectorStore(
                persist_directory=directory,
                collection_name="claimwise_test",
            )
            try:
                with patch(
                    "claimwise.indexing.extract_pdf",
                    return_value=_extraction(),
                ), patch(
                    "claimwise.indexing.reconstruct_document",
                    return_value=_structured(),
                ), patch(
                    "claimwise.indexing.chunk_document",
                    side_effect=[old_chunks, new_chunks],
                ), patch(
                    "claimwise.indexing.generate_embeddings",
                    side_effect=[
                        [[0.1], [0.2]],
                        [[0.3]],
                    ],
                ):
                    first = index_document(
                        b"pdf bytes",
                        "policy.pdf",
                        document_id="stable",
                        save_artifacts=False,
                        store=store,
                    )
                    second = index_document(
                        b"pdf bytes",
                        "policy.pdf",
                        document_id="stable",
                        save_artifacts=False,
                        store=store,
                    )

                stored = store.get_document_chunks("stable")
                self.assertEqual(first["status"], "completed")
                self.assertEqual(second["status"], "completed")
                self.assertEqual(store.count(), 1)
                self.assertEqual(stored["ids"], ["stable-chunk-0"])
                self.assertEqual(stored["documents"], ["New first."])
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
