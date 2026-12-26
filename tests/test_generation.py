"""Tests for grounded Gemini answer generation."""

import unittest
from unittest.mock import Mock

from google.genai import errors

from claimwise.generation import generate_answer
from claimwise.schemas import AnswerResponse, Citation


def _retrieval_result(
    chunks: list[dict] | None = None,
) -> dict:
    return {
        "query": "Are hospitalization expenses covered?",
        "document_id": "policy-doc",
        "status": "completed",
        "top_k": 5,
        "relevance_threshold": 1.0,
        "distance_metric": "l2",
        "chunks_retrieved": len(chunks or []),
        "chunks": chunks or [],
        "warnings": [],
        "errors": [],
    }


def _chunk(
    chunk_id: str = "policy-doc-chunk-0",
    page_refs: list[int] | None = None,
) -> dict:
    return {
        "chunk_id": chunk_id,
        "text": "Hospitalization expenses are covered up to the Sum Insured.",
        "document_id": "policy-doc",
        "page_refs": page_refs or [1, 2],
        "distance": 0.1,
        "distance_metric": "l2",
        "clause_metadata": {
            "section_number": "3",
            "section_heading": "Base Coverage",
            "clause_number": "3.1",
            "clause_heading": "Hospitalization Expenses",
            "heading_path": [
                "Base Coverage",
                "Hospitalization Expenses",
            ],
        },
        "metadata": {
            "document_id": "policy-doc",
            "page_refs": page_refs or [1, 2],
            "source_block_ids": ["p1-b1"],
        },
    }


def _model_response(answer: AnswerResponse) -> Mock:
    response = Mock()
    response.parsed = answer
    response.text = None
    return response


class GenerateAnswerTests(unittest.TestCase):
    def test_successful_grounded_answer_uses_retrieved_context(self) -> None:
        client = Mock()
        client.models.generate_content.return_value = _model_response(
            AnswerResponse(
                answer="The policy covers hospitalization expenses.",
                citations=[
                    Citation(
                        chunk_id="policy-doc-chunk-0",
                        page_refs=[1, 2],
                    )
                ],
                insufficient_evidence=False,
                limitations=[],
                status="completed",
            )
        )

        response = generate_answer(
            "Are hospitalization expenses covered?",
            _retrieval_result([_chunk()]),
            client=client,
        )

        self.assertEqual(response.status, "completed")
        self.assertFalse(response.insufficient_evidence)
        self.assertEqual(
            response.citations[0].chunk_id,
            "policy-doc-chunk-0",
        )
        self.assertEqual(response.citations[0].page_refs, [1, 2])
        call = client.models.generate_content.call_args
        self.assertIn(
            "Hospitalization expenses are covered",
            call.kwargs["contents"],
        )
        self.assertIn(
            "policy-doc-chunk-0",
            call.kwargs["contents"],
        )
        self.assertEqual(
            call.kwargs["config"].response_schema,
            AnswerResponse,
        )
        self.assertEqual(
            call.kwargs["config"].response_mime_type,
            "application/json",
        )

    def test_empty_context_returns_insufficient_evidence(self) -> None:
        client = Mock()

        response = generate_answer(
            "Are hospitalization expenses covered?",
            _retrieval_result([]),
            client=client,
        )

        self.assertEqual(response.status, "insufficient_evidence")
        self.assertTrue(response.insufficient_evidence)
        client.models.generate_content.assert_not_called()

    def test_empty_question_returns_failed_response(self) -> None:
        response = generate_answer(
            " ",
            _retrieval_result([_chunk()]),
            client=Mock(),
        )

        self.assertEqual(response.status, "failed")
        self.assertIn("question", response.limitations[0])

    def test_invalid_retrieval_structure_returns_failed_response(self) -> None:
        response = generate_answer(
            "Are hospitalization expenses covered?",
            {"status": "completed", "chunks": "not a list"},
            client=Mock(),
        )

        self.assertEqual(response.status, "failed")
        self.assertTrue(response.insufficient_evidence)

    def test_failed_retrieval_status_returns_failed_response(self) -> None:
        response = generate_answer(
            "Are hospitalization expenses covered?",
            {
                "status": "failed",
                "chunks": [_chunk()],
                "errors": [{"code": "retrieval_failure"}],
            },
            client=Mock(),
        )

        self.assertEqual(response.status, "failed")
        self.assertTrue(response.insufficient_evidence)

    def test_unknown_citation_is_removed_and_flagged(self) -> None:
        client = Mock()
        client.models.generate_content.return_value = _model_response(
            AnswerResponse(
                answer="The policy covers hospitalization.",
                citations=[
                    Citation(
                        chunk_id="invented-chunk",
                        page_refs=[99],
                    )
                ],
                insufficient_evidence=False,
                limitations=[],
                status="completed",
            )
        )

        response = generate_answer(
            "Are hospitalization expenses covered?",
            _retrieval_result([_chunk()]),
            client=client,
        )

        self.assertEqual(response.status, "completed_with_caveat")
        self.assertTrue(response.insufficient_evidence)
        self.assertEqual(response.citations, [])
        self.assertTrue(
            any("Unknown citation removed" in item for item in response.limitations)
        )

    def test_answer_without_citations_is_flagged(self) -> None:
        client = Mock()
        client.models.generate_content.return_value = _model_response(
            AnswerResponse(
                answer="The policy covers hospitalization.",
                citations=[],
                insufficient_evidence=False,
                limitations=[],
                status="completed",
            )
        )

        response = generate_answer(
            "Are hospitalization expenses covered?",
            _retrieval_result([_chunk()]),
            client=client,
        )

        self.assertEqual(response.status, "completed_with_caveat")
        self.assertTrue(response.insufficient_evidence)
        self.assertTrue(
            any("No valid citations" in item for item in response.limitations)
        )

    def test_invalid_page_references_are_removed_and_actual_pages_used(self) -> None:
        client = Mock()
        client.models.generate_content.return_value = _model_response(
            AnswerResponse(
                answer="The policy covers hospitalization.",
                citations=[
                    Citation(
                        chunk_id="policy-doc-chunk-0",
                        page_refs=[99],
                    )
                ],
                insufficient_evidence=False,
                limitations=[],
                status="completed",
            )
        )

        response = generate_answer(
            "Are hospitalization expenses covered?",
            _retrieval_result([_chunk()]),
            client=client,
        )

        self.assertEqual(response.citations[0].page_refs, [1, 2])
        self.assertTrue(
            any("Invalid page references removed" in item for item in response.limitations)
        )

    def test_malformed_model_output_returns_failed_response(self) -> None:
        client = Mock()
        response = Mock()
        response.parsed = None
        response.text = "{not valid json"
        client.models.generate_content.return_value = response

        result = generate_answer(
            "Are hospitalization expenses covered?",
            _retrieval_result([_chunk()]),
            client=client,
        )

        self.assertEqual(result.status, "failed")
        self.assertTrue(result.insufficient_evidence)
        self.assertTrue(result.errors)

    def test_gemini_api_failure_returns_failed_response(self) -> None:
        client = Mock()
        client.models.generate_content.side_effect = errors.APIError(
            500,
            {"error": {"message": "test failure"}},
        )

        result = generate_answer(
            "Are hospitalization expenses covered?",
            _retrieval_result([_chunk()]),
            client=client,
        )

        self.assertEqual(result.status, "failed")
        self.assertTrue(result.errors)


if __name__ == "__main__":
    unittest.main()
