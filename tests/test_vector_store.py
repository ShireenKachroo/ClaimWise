"""Tests for persistent ChromaDB chunk storage."""

import json
import tempfile
import unittest

from claimwise.vector_store import ChromaVectorStore


def _chunk(
    chunk_id: str,
    document_id: str,
    text: str,
) -> dict:
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "text": text,
        "metadata": {
            "document_id": document_id,
            "source_filename": "policy.pdf",
            "document_metadata": {
                "title": "Test Policy",
                "author": "Test Author",
            },
            "content_type": "clause",
            "content_types": ["section", "clause", "paragraph"],
            "chunk_index": 0,
            "chunk_order": 0,
            "is_complete_clause": True,
            "split_part": None,
            "overlap_chars": 0,
            "node_id": "node-3.1",
            "parent_node_id": "node-3",
            "node_kind": "clause",
            "section_number": "3",
            "section_heading": "Base Coverage",
            "clause_number": "3.1",
            "clause_heading": "Hospitalization Expenses",
            "heading_path": ["Base Coverage", "Hospitalization Expenses"],
            "hierarchy": {
                "status": "explicit",
                "confidence": "high",
                "basis": ["numbering"],
            },
            "page_refs": [1, 2],
            "source_block_ids": ["p1-b1", "p2-b2"],
        },
    }


class ChromaVectorStoreTests(unittest.TestCase):
    def test_index_get_and_metadata_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with ChromaVectorStore(
                persist_directory=directory,
                collection_name="claimwise_test",
            ) as store:
                chunk = _chunk("doc-chunk-0", "doc", "Clause text.")

                result = store.index_chunks([chunk], [[0.1, 0.2]])
                stored = store.get_document_chunks("doc")

                self.assertEqual(result["indexed"], 1)
                self.assertEqual(stored["ids"], ["doc-chunk-0"])
                self.assertEqual(stored["documents"], ["Clause text."])
                self.assertEqual(
                    stored["metadatas"][0]["document_metadata"],
                    json.dumps(
                        {"author": "Test Author", "title": "Test Policy"},
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                )
                self.assertEqual(
                    stored["metadatas"][0]["hierarchy"],
                    json.dumps(
                        {
                            "basis": ["numbering"],
                            "confidence": "high",
                            "status": "explicit",
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                )
                self.assertEqual(stored["metadatas"][0]["page_refs"], [1, 2])

    def test_empty_metadata_list_is_serialized(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with ChromaVectorStore(
                persist_directory=directory,
                collection_name="claimwise_test",
            ) as store:
                chunk = _chunk("doc-chunk-0", "doc", "Clause text.")
                chunk["metadata"]["heading_path"] = []

                store.index_chunks([chunk], [[0.1, 0.2]])
                stored = store.get_document_chunks("doc")

                self.assertEqual(
                    stored["metadatas"][0]["heading_path"],
                    "[]",
                )

    def test_duplicate_indexing_replaces_without_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with ChromaVectorStore(
                persist_directory=directory,
                collection_name="claimwise_test",
            ) as store:
                chunk = _chunk("doc-chunk-0", "doc", "Clause text.")

                store.index_chunks([chunk], [[0.1, 0.2]])
                store.index_chunks([chunk], [[0.3, 0.4]])

                self.assertEqual(store.count(), 1)
                self.assertEqual(
                    store.get_document_chunks("doc")["ids"],
                    ["doc-chunk-0"],
                )

    def test_reindex_removes_stale_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with ChromaVectorStore(
                persist_directory=directory,
                collection_name="claimwise_test",
            ) as store:
                old_chunks = [
                    _chunk("doc-chunk-0", "doc", "Old first."),
                    _chunk("doc-chunk-1", "doc", "Old second."),
                ]
                new_chunk = _chunk("doc-chunk-0", "doc", "New first.")

                store.index_chunks(old_chunks, [[0.1], [0.2]])
                store.index_chunks([new_chunk], [[0.3]])
                stored = store.get_document_chunks("doc")

                self.assertEqual(stored["ids"], ["doc-chunk-0"])
                self.assertEqual(stored["documents"], ["New first."])

    def test_persistence_across_client_restart(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with ChromaVectorStore(
                persist_directory=directory,
                collection_name="claimwise_test",
            ) as first_store:
                chunk = _chunk("doc-chunk-0", "doc", "Persisted text.")
                first_store.index_chunks([chunk], [[0.1, 0.2]])

            with ChromaVectorStore(
                persist_directory=directory,
                collection_name="claimwise_test",
            ) as second_store:
                self.assertEqual(
                    second_store.get_document_chunks("doc")["documents"],
                    ["Persisted text."],
                )

    def test_document_isolation_and_delete_document(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with ChromaVectorStore(
                persist_directory=directory,
                collection_name="claimwise_test",
            ) as store:
                chunk_a = _chunk("a-chunk-0", "doc-a", "Document A.")
                chunk_b = _chunk("b-chunk-0", "doc-b", "Document B.")

                store.index_chunks(
                    [chunk_a, chunk_b],
                    [[0.1], [0.2]],
                )
                store.delete_document("doc-a")

                self.assertEqual(store.get_document_chunks("doc-a")["ids"], [])
                self.assertEqual(
                    store.get_document_chunks("doc-b")["ids"],
                    ["b-chunk-0"],
                )

    def test_indexing_result_is_json_serializable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with ChromaVectorStore(
                persist_directory=directory,
                collection_name="claimwise_test",
            ) as store:
                chunk = _chunk("doc-chunk-0", "doc", "Clause text.")

                result = store.index_chunks([chunk], [[0.1]])

                json.dumps(result)


if __name__ == "__main__":
    unittest.main()
