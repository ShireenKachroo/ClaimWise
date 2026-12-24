"""Tests for Gemini embedding generation."""

import unittest
from unittest.mock import Mock

from google.genai import errors

from claimwise.embeddings import (
    EmbeddingError,
    EmbeddingResponseError,
    generate_embeddings,
)


def _response(*vectors: list[float]) -> Mock:
    response = Mock()
    response.embeddings = [
        Mock(values=vector)
        for vector in vectors
    ]
    return response


class GenerateEmbeddingsTests(unittest.TestCase):
    def test_empty_chunks_returns_empty_list_without_api_call(self) -> None:
        client = Mock()

        result = generate_embeddings([], client=client)

        self.assertEqual(result, [])
        client.models.embed_content.assert_not_called()

    def test_batches_text_and_returns_vectors_in_order(self) -> None:
        client = Mock()
        client.models.embed_content.side_effect = [
            _response([0.1, 0.2], [0.3, 0.4]),
            _response([0.5, 0.6]),
        ]
        chunks = [
            {"text": "first"},
            {"text": "second"},
            {"text": "third"},
        ]

        vectors = generate_embeddings(
            chunks,
            client=client,
            model="gemini-embedding-001",
            task_type="RETRIEVAL_DOCUMENT",
            batch_size=2,
        )

        self.assertEqual(
            vectors,
            [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        )
        self.assertEqual(client.models.embed_content.call_count, 2)
        first_call = client.models.embed_content.call_args_list[0]
        self.assertEqual(first_call.kwargs["contents"], ["first", "second"])
        self.assertEqual(
            first_call.kwargs["config"].task_type,
            "RETRIEVAL_DOCUMENT",
        )

    def test_invalid_response_count_raises_clear_error(self) -> None:
        client = Mock()
        client.models.embed_content.return_value = _response([0.1])

        with self.assertRaises(EmbeddingResponseError):
            generate_embeddings(
                [{"text": "first"}, {"text": "second"}],
                client=client,
            )

    def test_api_failure_is_wrapped_as_embedding_error(self) -> None:
        client = Mock()
        client.models.embed_content.side_effect = errors.APIError(
            500,
            {"error": {"message": "test failure"}},
        )

        with self.assertRaises(EmbeddingError):
            generate_embeddings(
                [{"text": "first"}],
                client=client,
            )

    def test_empty_chunk_text_is_rejected_before_api_call(self) -> None:
        client = Mock()

        with self.assertRaises(ValueError):
            generate_embeddings(
                [{"text": "   "}],
                client=client,
            )

        client.models.embed_content.assert_not_called()

    def test_missing_api_key_is_wrapped_as_embedding_error(self) -> None:
        with unittest.mock.patch(
            "claimwise.embeddings.get_gemini_api_key",
            return_value=None,
        ), unittest.mock.patch(
            "claimwise.embeddings.genai.Client",
            side_effect=ValueError("No API key"),
        ):
            with self.assertRaises(EmbeddingError):
                generate_embeddings([{"text": "first"}])


if __name__ == "__main__":
    unittest.main()
