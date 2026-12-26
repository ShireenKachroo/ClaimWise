"""End-to-end tests for retrieval-to-generation RAG orchestration."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from google.genai import errors

from claimwise.rag import answer_question
from claimwise.schemas import AnswerResponse, Citation
from claimwise.vector_store import ChromaVectorStore


def _embedding_client(vector: list[float] | None = None) -> Mock:
    client = Mock()
    response = Mock()
    response.embeddings = [
        Mock(values=vector or [0.0, 0.0])
    ]
    client.models.embed_content.return_value = response
    return client


def _generation_client(answer: AnswerResponse) -> Mock:
    client = Mock()
    response = Mock()
    response.parsed = answer
    response.text = None
    client.models.generate_content.return_value = response
    return client


def _chunk(
    chunk_id: str,
    document_id: str,
    text: str,
    page_refs: list[int],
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
            "section_number": "3",
            "section_heading": "Base Coverage",
            "clause_number": "3.1",
            "clause_heading": "Hospitalization Expenses",
            "heading_path": [
                "Base Coverage",
                "Hospitalization Expenses",
            ],
            "page_refs": page_refs,
            "source_block_ids": ["p1-b1"],
        },
    }


def _answer(
    *,
    citations: list[Citation] | None = None,
) -> AnswerResponse:
    return AnswerResponse(
        answer="The policy covers hospitalization expenses.",
        citations=citations or [
            Citation(
                chunk_id="doc-a-chunk-0",
                page_refs=[1, 2],
            )
        ],
        insufficient_evidence=False,
        limitations=[],
        status="completed",
    )


class AnswerQuestionTests(unittest.TestCase):
    def test_successful_end_to_end_flow_with_document_filter(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with ChromaVectorStore(
                persist_directory=directory,
                collection_name="claimwise_test",
            ) as store:
                chunks = [
                    _chunk(
                        "doc-a-chunk-0",
                        "doc-a",
                        "Hospitalization expenses are covered.",
                        [1, 2],
                    ),
                    _chunk(
                        "doc-b-chunk-0",
                        "doc-b",
                        "A different policy exclusion.",
                        [7],
                    ),
                ]
                store.index_chunks(
                    chunks,
                    [[0.0, 0.0], [0.2, 0.0]],
                )

                client = _embedding_client([0.0, 0.0])
                client.models.generate_content.return_value = (
                    _generation_client(_answer()).models.generate_content.return_value
                )

                result = answer_question(
                    "Are hospitalization expenses covered?",
                    document_id="doc-a",
                    top_k=1,
                    relevance_threshold=1.0,
                    store=store,
                    gemini_client=client,
                )

                self.assertEqual(result.status, "completed")
                self.assertEqual(
                    result.citations[0].chunk_id,
                    "doc-a-chunk-0",
                )
                prompt = client.models.generate_content.call_args.kwargs["contents"]
                self.assertIn(
                    "Hospitalization expenses are covered.",
                    prompt,
                )
                self.assertNotIn(
                    "A different policy exclusion.",
                    prompt,
                )

    def test_retrieval_then_generation_execution_order(self) -> None:
        call_order = []
        retrieval_result = {
            "status": "completed",
            "chunks": [
                {
                    "chunk_id": "doc-chunk-0",
                    "text": "Covered.",
                    "document_id": "doc",
                    "page_refs": [1],
                    "metadata": {"page_refs": [1]},
                }
            ],
        }
        answer = _answer(
            citations=[
                Citation(chunk_id="doc-chunk-0", page_refs=[1])
            ]
        )

        with patch(
            "claimwise.rag.retrieve_relevant_chunks",
            side_effect=lambda *_args, **_kwargs: (
                call_order.append("retrieval")
                or retrieval_result
            ),
        ), patch(
            "claimwise.rag.generate_answer",
            side_effect=lambda *_args, **_kwargs: (
                call_order.append("generation")
                or answer
            ),
        ):
            result = answer_question(
                "Is coverage available?",
                document_id="doc",
                gemini_client=Mock(),
            )

        self.assertEqual(result.status, "completed")
        self.assertEqual(call_order, ["retrieval", "generation"])

    def test_no_relevant_chunks_skips_gemini_generation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with ChromaVectorStore(
                persist_directory=directory,
                collection_name="claimwise_test",
            ) as store:
                store.index_chunks(
                    [
                        _chunk(
                            "doc-chunk-0",
                            "doc",
                            "Far away content.",
                            [1],
                        )
                    ],
                    [[2.0, 0.0]],
                )
                client = _embedding_client([0.0, 0.0])

                result = answer_question(
                    "unrelated question",
                    relevance_threshold=0.1,
                    top_k=1,
                    store=store,
                    gemini_client=client,
                )

                self.assertEqual(result.status, "insufficient_evidence")
                client.models.generate_content.assert_not_called()

    def test_retrieval_failure_is_returned_without_generation_call(self) -> None:
        client = Mock()
        failed_retrieval = {
            "status": "failed",
            "chunks": [],
            "errors": [{"code": "retrieval_failure"}],
        }

        with patch(
            "claimwise.rag.retrieve_relevant_chunks",
            return_value=failed_retrieval,
        ):
            result = answer_question(
                "coverage",
                gemini_client=client,
            )

        self.assertEqual(result.status, "failed")
        client.models.generate_content.assert_not_called()

    def test_generation_failure_is_returned(self) -> None:
        client = _embedding_client([0.0, 0.0])
        client.models.generate_content.side_effect = errors.APIError(
            500,
            {"error": {"message": "test failure"}},
        )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            with ChromaVectorStore(
                persist_directory=directory,
                collection_name="claimwise_test",
            ) as store:
                store.index_chunks(
                    [
                        _chunk(
                            "doc-chunk-0",
                            "doc",
                            "Coverage text.",
                            [1],
                        )
                    ],
                    [[0.0, 0.0]],
                )

                result = answer_question(
                    "coverage",
                    store=store,
                    gemini_client=client,
                )

        self.assertEqual(result.status, "failed")
        self.assertTrue(result.errors)

    def test_invalid_citation_is_flagged(self) -> None:
        client = _embedding_client([0.0, 0.0])
        client.models.generate_content.return_value = (
            _generation_client(
                _answer(
                    citations=[
                        Citation(
                            chunk_id="invented-chunk",
                            page_refs=[99],
                        )
                    ]
                )
            ).models.generate_content.return_value
        )

        with tempfile.TemporaryDirectory() as directory:
            with ChromaVectorStore(
                persist_directory=directory,
                collection_name="claimwise_test",
            ) as store:
                store.index_chunks(
                    [
                        _chunk(
                            "doc-chunk-0",
                            "doc",
                            "Coverage text.",
                            [1],
                        )
                    ],
                    [[0.0, 0.0]],
                )

                result = answer_question(
                    "coverage",
                    store=store,
                    gemini_client=client,
                )

        self.assertEqual(result.status, "completed_with_caveat")
        self.assertTrue(result.insufficient_evidence)

    def test_empty_question_is_rejected_before_pipeline(self) -> None:
        with patch(
            "claimwise.rag.retrieve_relevant_chunks"
        ) as retrieve, patch(
            "claimwise.rag.generate_answer"
        ) as generate:
            result = answer_question(
                " ",
                gemini_client=Mock(),
            )

        self.assertEqual(result.status, "failed")
        retrieve.assert_not_called()
        generate.assert_not_called()

    def test_non_string_question_is_rejected_before_pipeline(self) -> None:
        with patch(
            "claimwise.rag.retrieve_relevant_chunks"
        ) as retrieve, patch(
            "claimwise.rag.generate_answer"
        ) as generate:
            result = answer_question(
                None,
                gemini_client=Mock(),
            )

        self.assertEqual(result.status, "failed")
        retrieve.assert_not_called()
        generate.assert_not_called()

    def test_evaluation_dataset_is_well_formed(self) -> None:
        dataset_path = (
            Path(__file__).resolve().parent
            / "evaluation"
            / "rag_evaluation.json"
        )
        with dataset_path.open("r", encoding="utf-8") as dataset_file:
            dataset = json.load(dataset_file)

        self.assertEqual(len(dataset), 6)
        self.assertEqual(
            {item["category"] for item in dataset},
            {
                "explicit_coverage",
                "waiting_period",
                "exclusion",
                "multiple_clauses",
                "unavailable_information",
                "unrelated",
            },
        )
        for item in dataset:
            self.assertIn("question", item)
            self.assertIn("expected_behavior", item)
            self.assertIn("evaluation_type", item)


if __name__ == "__main__":
    unittest.main()
