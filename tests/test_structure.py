"""Tests for deterministic document structure reconstruction."""

import json
import unittest
from pathlib import Path

from claimwise.documents import extract_pdf
from claimwise.structure import (
    document_to_json,
    reconstruct_document,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PDFS = (
    ("my-optima-secure-prospectus.pdf", 26),
    ("ReAssureBrochure2.0.pdf", 4),
)
SAMPLE_PDFS_AVAILABLE = all(
    (REPOSITORY_ROOT / "policy_docs" / filename).is_file()
    for filename, _ in SAMPLE_PDFS
)


def _span(text: str, font_size: float = 8.0, flags: int = 4) -> dict:
    return {
        "text": text,
        "font": "TestFont",
        "font_size": font_size,
        "flags": flags,
        "bbox": [10.0, 10.0, 100.0, 20.0],
    }


def _block(
    order: int,
    text: str,
    *,
    y: float = 10.0,
    font_size: float = 8.0,
    flags: int = 4,
) -> dict:
    return {
        "order": order,
        "text": text,
        "bbox": [10.0, y, 200.0, y + 10.0],
        "spans": [_span(text, font_size, flags)],
    }


def _page(page_index: int, blocks: list[dict]) -> dict:
    return {
        "page_index": page_index,
        "physical_page_number": page_index + 1,
        "status": "extracted",
        "page_text": "\n".join(block["text"] for block in blocks),
        "text_blocks": blocks,
        "text_char_count": sum(
            len(block["text"]) for block in blocks
        ),
        "warnings": [],
    }


def _extraction(pages: list[dict]) -> dict:
    return {
        "status": "complete",
        "source_filename": "test.pdf",
        "metadata": {
            "title": "Test Policy",
            "author": "Test Author",
            "subject": "Test Subject",
            "page_count": len(pages),
        },
        "pages": pages,
        "errors": [],
    }


class ReconstructDocumentTests(unittest.TestCase):
    def test_numbered_hierarchy_continuation_and_cross_reference(self) -> None:
        extraction = _extraction(
            [
                _page(
                    0,
                    [
                        _block(0, "Document introduction."),
                        _block(1, "1.\nEligibility", flags=20),
                        _block(2, "Eligibility paragraph."),
                        _block(3, "2.\nBase Coverage", flags=20),
                        _block(4, "Base paragraph."),
                        _block(5, "2.1.\tHospitalization", flags=20),
                        _block(6, "Subject to Clause 7.3."),
                    ],
                ),
                _page(
                    1,
                    [
                        _block(0, "Continuation text."),
                        _block(1, "2.1.1.\tSubclause", flags=20),
                        _block(2, "Subclause text."),
                        _block(3, "7.\nGeneral Terms", flags=20),
                        _block(4, "7.3.\tClaims", flags=20),
                    ],
                ),
            ]
        )

        document = reconstruct_document(extraction)

        nodes = {node["number"]: node for node in document["nodes"]}
        self.assertEqual(nodes["1"]["kind"], "section")
        self.assertEqual(nodes["2"]["kind"], "section")
        self.assertEqual(nodes["2.1"]["kind"], "clause")
        self.assertEqual(nodes["2.1"]["parent_id"], nodes["2"]["id"])
        self.assertEqual(nodes["2.1.1"]["kind"], "subclause")
        self.assertEqual(nodes["2.1.1"]["parent_id"], nodes["2.1"]["id"])
        self.assertEqual(nodes["2.1"]["page_refs"], [1, 2])
        self.assertEqual(
            nodes["2.1"]["content"][0]["text"],
            "Subject to Clause 7.3.",
        )
        self.assertEqual(
            nodes["2.1"]["content"][1]["text"],
            "Continuation text.",
        )

        reference = document["cross_references"][0]
        self.assertEqual(reference["kind"], "explicit")
        self.assertEqual(reference["target_label"], "7.3")
        self.assertEqual(reference["target_node_id"], nodes["7.3"]["id"])
        self.assertEqual(reference["status"], "resolved")
        self.assertEqual(document["unclassified"][0]["text"], "Document introduction.")

        json.dumps(document)
        json.loads(document_to_json(document))

    def test_table_rows_are_preserved_without_clause_hierarchy(self) -> None:
        rows = [
            _block(index, f"{index + 1} / Item {index + 1} / 100", y=20 + index * 14)
            for index in range(4)
        ]
        extraction = _extraction([_page(0, rows)])

        document = reconstruct_document(extraction)

        table_items = [
            item
            for item in document["unclassified"]
            if item["kind"] == "table"
        ]
        self.assertEqual(len(table_items), 1)
        self.assertEqual(len(table_items[0]["rows"]), 4)
        self.assertFalse(
            any(node["number"] for node in document["nodes"])
        )

    def test_failed_extraction_returns_explicit_error(self) -> None:
        document = reconstruct_document(
            {
                "status": "failed",
                "source_filename": "bad.pdf",
                "metadata": None,
                "pages": [],
                "errors": [{"code": "invalid_pdf", "message": "Bad PDF"}],
            }
        )

        self.assertEqual(document["status"], "failed")
        self.assertEqual(document["errors"][0]["code"], "extraction_failed")

    @unittest.skipUnless(
        SAMPLE_PDFS_AVAILABLE,
        "Sample PDFs are local fixtures and are not committed.",
    )
    def test_sample_pdfs_reconstruct_expected_structures(self) -> None:
        prospectus_path = REPOSITORY_ROOT / "policy_docs" / SAMPLE_PDFS[0][0]
        prospectus = extract_pdf(prospectus_path.read_bytes(), prospectus_path.name)
        prospectus_document = reconstruct_document(prospectus)
        prospectus_nodes = {
            node["number"]: node
            for node in prospectus_document["nodes"]
            if node["number"]
        }

        for number in ("3", "3.1", "3.1.1", "4.7", "4.7.1", "12", "12.1", "13", "13.1"):
            self.assertIn(number, prospectus_nodes)
        self.assertEqual(prospectus_nodes["3.1"]["page_refs"], [1, 2])
        self.assertTrue(
            any(
                reference["target_label"] == "3.1"
                and reference["status"] == "resolved"
                for reference in prospectus_document["cross_references"]
            )
        )
        json.dumps(prospectus_document)

        brochure_path = REPOSITORY_ROOT / "policy_docs" / SAMPLE_PDFS[1][0]
        brochure = extract_pdf(brochure_path.read_bytes(), brochure_path.name)
        brochure_document = reconstruct_document(brochure)
        brochure_numbers = {
            node["number"]
            for node in brochure_document["nodes"]
            if node["number"]
        }
        brochure_headings = {
            node["heading_text"]
            for node in brochure_document["nodes"]
            if node["kind"] == "heading"
        }

        self.assertNotIn("2.0", brochure_numbers)
        self.assertNotIn("10X", brochure_numbers)
        self.assertNotIn("3X", brochure_numbers)
        self.assertIn(
            "Product Beneﬁt Table (all limits in ` unless deﬁned as percentage)",
            brochure_headings,
        )
        self.assertIn("Niva Bupa\u2019s Assurance", brochure_headings)
        json.dumps(brochure_document)


if __name__ == "__main__":
    unittest.main()
