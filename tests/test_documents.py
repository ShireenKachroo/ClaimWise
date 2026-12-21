"""Tests for page-level PDF text extraction."""

import json
import unittest
from pathlib import Path

import pymupdf

from claimwise.documents import extract_pdf


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PDFS = (
    ("my-optima-secure-prospectus.pdf", 26),
    ("ReAssureBrochure2.0.pdf", 4),
)
SAMPLE_PDFS_AVAILABLE = all(
    (REPOSITORY_ROOT / "policy_docs" / filename).is_file()
    for filename, _ in SAMPLE_PDFS
)


def create_pdf(page_texts: list[str]) -> bytes:
    document = pymupdf.open()
    for page_text in page_texts:
        page = document.new_page()
        if page_text:
            page.insert_text((72, 72), page_text)
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


class ExtractPdfTests(unittest.TestCase):
    def test_missing_input_returns_explicit_error(self) -> None:
        result = extract_pdf(None)

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "missing_input")
        self.assertEqual(result["pages"], [])

    def test_invalid_pdf_returns_explicit_error(self) -> None:
        result = extract_pdf(b"not a PDF", "invalid.pdf")

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "invalid_pdf")
        self.assertEqual(result["source_filename"], "invalid.pdf")
        self.assertIsNone(result["metadata"])

    def test_empty_pdf_bytes_returns_invalid_pdf_error(self) -> None:
        result = extract_pdf(b"")

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "invalid_pdf")

    def test_empty_page_is_preserved_and_flagged(self) -> None:
        result = extract_pdf(create_pdf([""]))

        self.assertEqual(result["status"], "partial")
        self.assertEqual(len(result["pages"]), 1)
        self.assertEqual(result["pages"][0]["status"], "no_extractable_text")
        self.assertEqual(result["pages"][0]["text_blocks"], [])
        self.assertEqual(result["pages"][0]["physical_page_number"], 1)

    def test_insufficient_page_text_is_flagged(self) -> None:
        result = extract_pdf(create_pdf(["Short text"]))

        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["pages"][0]["status"], "insufficient_text")
        self.assertEqual(result["pages"][0]["page_text"], "Short text")

    def test_pages_keep_separate_text_and_physical_page_numbers(self) -> None:
        result = extract_pdf(
            create_pdf(
                ["First page has enough text.", "Second page has enough text."]
            )
        )

        self.assertEqual(result["status"], "complete")
        self.assertEqual(len(result["pages"]), 2)
        self.assertEqual(
            [page["page_index"] for page in result["pages"]],
            [0, 1],
        )
        self.assertEqual(
            [page["physical_page_number"] for page in result["pages"]],
            [1, 2],
        )
        self.assertEqual(
            result["pages"][0]["page_text"],
            "First page has enough text.",
        )
        self.assertEqual(
            result["pages"][1]["page_text"],
            "Second page has enough text.",
        )

    @unittest.skipUnless(
        SAMPLE_PDFS_AVAILABLE,
        "Sample PDFs are local fixtures and are not committed.",
    )
    def test_sample_pdfs_extract_all_pages_with_layout(self) -> None:
        for filename, expected_page_count in SAMPLE_PDFS:
            with self.subTest(filename=filename):
                pdf_path = REPOSITORY_ROOT / "policy_docs" / filename
                result = extract_pdf(pdf_path.read_bytes(), filename)

                self.assertEqual(result["status"], "complete")
                self.assertEqual(result["source_filename"], filename)
                self.assertEqual(result["metadata"]["page_count"], expected_page_count)
                self.assertIn("title", result["metadata"])
                self.assertIn("author", result["metadata"])
                self.assertIn("subject", result["metadata"])
                self.assertEqual(len(result["pages"]), expected_page_count)
                json.dumps(result)

                for page_index, page in enumerate(result["pages"]):
                    self.assertEqual(page["page_index"], page_index)
                    self.assertEqual(page["physical_page_number"], page_index + 1)
                    self.assertGreater(page["text_char_count"], 0)
                    self.assertTrue(page["page_text"])
                    self.assertTrue(page["text_blocks"])

                    for order, block in enumerate(page["text_blocks"]):
                        self.assertEqual(block["order"], order)
                        self.assertTrue(block["text"])
                        self.assertEqual(len(block["bbox"]), 4)
                        self.assertTrue(block["spans"])


if __name__ == "__main__":
    unittest.main()
