"""Tests for clause-aware document chunking."""

import json
import unittest

from claimwise.chunking import chunk_document


def _source_block(
    block_id: str,
    page_number: int,
) -> dict:
    return {
        "id": block_id,
        "page_index": page_number - 1,
        "physical_page_number": page_number,
        "block_order": 0,
        "text": "",
        "bbox": None,
        "spans": [],
    }


def _node(
    node_id: str,
    number: str | None,
    heading: str,
    kind: str,
    content: list[dict],
    *,
    parent_id: str | None = None,
    page_refs: list[int] | None = None,
    source_ids: list[str] | None = None,
) -> dict:
    return {
        "id": node_id,
        "kind": kind,
        "number": number,
        "heading_text": heading,
        "parent_id": parent_id,
        "hierarchy": {
            "status": "explicit" if number else "inferred",
            "confidence": "high" if number else "low",
            "basis": ["numbering"] if number else ["typography"],
        },
        "page_refs": page_refs or [1],
        "source_block_ids": source_ids or [f"{node_id}-heading"],
        "content": content,
    }


def _document(nodes: list[dict], unclassified: list[dict] | None = None) -> dict:
    source_ids = [
        source_id
        for node in nodes
        for source_id in node["source_block_ids"]
    ]
    source_ids.extend(
        source_id
        for item in (unclassified or [])
        for source_id in item.get("source_block_ids", [])
    )
    source_blocks = [
        _source_block(source_id, 1)
        for source_id in source_ids
    ]

    return {
        "schema_version": "1",
        "status": "complete",
        "source": {
            "filename": "test-policy.pdf",
            "metadata": {
                "title": "Test Policy",
                "author": "Test Author",
                "subject": "Test Subject",
                "page_count": 2,
            },
            "extraction_status": "complete",
        },
        "source_blocks": source_blocks,
        "nodes": nodes,
        "unclassified": unclassified or [],
        "cross_references": [],
        "warnings": [],
        "errors": [],
    }


class ChunkDocumentTests(unittest.TestCase):
    def test_basic_clause_chunk_preserves_hierarchy_metadata(self) -> None:
        section = _node(
            "node-3",
            "3",
            "Base Coverage",
            "section",
            [],
            source_ids=["section-heading"],
        )
        clause = _node(
            "node-3.1",
            "3.1",
            "Hospitalization Expenses",
            "clause",
            [
                {
                    "kind": "paragraph",
                    "text": "The company indemnifies hospitalization expenses.",
                    "page_refs": [1],
                    "source_block_ids": ["clause-paragraph"],
                }
            ],
            parent_id="node-3",
            page_refs=[1],
            source_ids=["clause-heading"],
        )
        document = _document([section, clause])

        chunks = chunk_document(document, chunk_size=500, chunk_overlap=50)

        clause_chunk = next(
            chunk
            for chunk in chunks
            if chunk["metadata"]["node_id"] == "node-3.1"
        )
        self.assertEqual(clause_chunk["metadata"]["section_number"], "3")
        self.assertEqual(
            clause_chunk["metadata"]["section_heading"],
            "Base Coverage",
        )
        self.assertEqual(clause_chunk["metadata"]["clause_number"], "3.1")
        self.assertEqual(
            clause_chunk["metadata"]["clause_heading"],
            "Hospitalization Expenses",
        )
        self.assertEqual(
            clause_chunk["metadata"]["heading_path"],
            ["Base Coverage", "Hospitalization Expenses"],
        )
        self.assertEqual(clause_chunk["metadata"]["page_refs"], [1])
        self.assertEqual(
            clause_chunk["metadata"]["source_block_ids"],
            ["section-heading", "clause-heading", "clause-paragraph"],
        )
        self.assertTrue(clause_chunk["metadata"]["is_complete_clause"])
        self.assertEqual(clause_chunk["metadata"]["chunk_type"], "complete_clause")

    def test_long_clause_splits_with_overlap_and_no_content_loss(self) -> None:
        clause = _node(
            "node-2.1",
            "2.1",
            "",
            "clause",
            [
                {
                    "kind": "paragraph",
                    "text": "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                    "page_refs": [1],
                    "source_block_ids": ["long-paragraph"],
                }
            ],
            source_ids=["long-heading"],
        )
        document = _document([clause])

        chunks = chunk_document(document, chunk_size=10, chunk_overlap=3)
        split_chunks = [
            chunk
            for chunk in chunks
            if chunk["metadata"]["chunk_type"] == "split_clause"
        ]

        self.assertGreater(len(split_chunks), 1)
        self.assertEqual(split_chunks[0]["text"][-3:], split_chunks[1]["text"][:3])
        self.assertEqual(
            split_chunks[0]["metadata"]["overlap_chars"],
            3,
        )
        self.assertEqual(
            split_chunks[0]["metadata"]["split_part"],
            1,
        )
        self.assertFalse(split_chunks[0]["metadata"]["is_complete_clause"])

        reconstructed = split_chunks[0]["text"]
        for chunk in split_chunks[1:]:
            reconstructed += chunk["text"][3:]
        self.assertEqual(
            reconstructed,
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        )

    def test_table_content_is_searchable_and_keeps_row_refs(self) -> None:
        clause = _node(
            "node-4",
            "4",
            "Benefits",
            "section",
            [
                {
                    "kind": "table",
                    "table_id": "table-p1-r1",
                    "page_refs": [1],
                    "source_block_ids": ["table-1", "table-2"],
                    "columns_reconstructed": False,
                    "rows": [
                        {
                            "text": "1 / Hospitalization / Covered",
                            "page_refs": [1],
                            "source_block_ids": ["table-1"],
                        },
                        {
                            "text": "2 / Ambulance / Covered",
                            "page_refs": [1],
                            "source_block_ids": ["table-2"],
                        },
                    ],
                }
            ],
            source_ids=["table-heading"],
        )
        document = _document([clause])

        chunks = chunk_document(document, chunk_size=500, chunk_overlap=50)
        chunk = chunks[0]

        self.assertIn("1 / Hospitalization / Covered", chunk["text"])
        self.assertIn("2 / Ambulance / Covered", chunk["text"])
        self.assertEqual(chunk["metadata"]["content_type"], "section")
        self.assertIn("table", chunk["metadata"]["content_types"])
        self.assertEqual(
            chunk["metadata"]["source_block_ids"],
            ["table-heading", "table-1", "table-2"],
        )

    def test_unclassified_content_is_preserved_separately(self) -> None:
        unclassified = {
            "kind": "disclaimer",
            "text": "Read the policy document carefully.",
            "reason": "detected_disclaimer",
            "page_refs": [2],
            "source_block_ids": ["disclaimer-block"],
            "candidate_parent_ids": [],
        }
        document = _document([], [unclassified])
        document["source_blocks"][0]["physical_page_number"] = 2

        chunks = chunk_document(document, chunk_size=500, chunk_overlap=50)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"], unclassified["text"])
        self.assertEqual(chunks[0]["metadata"]["content_type"], "disclaimer")
        self.assertEqual(chunks[0]["metadata"]["page_refs"], [2])
        self.assertEqual(
            chunks[0]["metadata"]["source_block_ids"],
            ["disclaimer-block"],
        )
        self.assertEqual(chunks[0]["metadata"]["chunk_type"], "unclassified")

    def test_empty_document_returns_empty_list(self) -> None:
        self.assertEqual(chunk_document(_document([])), [])

    def test_configurable_size_and_overlap_are_enforced(self) -> None:
        clause = _node(
            "node-1",
            "1",
            "",
            "section",
            [
                {
                    "kind": "paragraph",
                    "text": "A" * 40,
                    "page_refs": [1],
                    "source_block_ids": ["paragraph"],
                }
            ],
            source_ids=["heading"],
        )
        document = _document([clause])

        chunks = chunk_document(document, chunk_size=12, chunk_overlap=4)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(
            all(
                len(chunk["text"]) <= 12
                for chunk in chunks
            )
        )
        self.assertEqual(chunks[0]["text"][-4:], chunks[1]["text"][:4])

        with self.assertRaises(ValueError):
            chunk_document(document, chunk_size=10, chunk_overlap=10)

    def test_chunks_are_json_serializable_and_have_unique_ids(self) -> None:
        clause = _node(
            "node-1",
            "1",
            "Coverage",
            "section",
            [
                {
                    "kind": "paragraph",
                    "text": "Coverage text.",
                    "page_refs": [1],
                    "source_block_ids": ["coverage-text"],
                }
            ],
            source_ids=["coverage-heading"],
        )
        chunks = chunk_document(_document([clause]))

        json.dumps(chunks)
        chunk_ids = [chunk["chunk_id"] for chunk in chunks]
        self.assertEqual(len(chunk_ids), len(set(chunk_ids)))
        self.assertEqual(chunks[0]["metadata"]["chunk_index"], 0)
        self.assertEqual(chunks[0]["metadata"]["chunk_order"], 0)


if __name__ == "__main__":
    unittest.main()
