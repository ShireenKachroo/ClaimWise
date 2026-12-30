"""Shared fixtures. No test calls the live Gemini API."""

import json
import logging
from unittest.mock import Mock

import pytest

from claimwise.storage import Database
from claimwise.vector_store import ChromaVectorStore


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path, monkeypatch):
    """Keep every test away from real data, logs and keys."""
    monkeypatch.setenv("CLAIMWISE_DB_PATH", str(tmp_path / "claimwise.db"))
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path / "chroma"))
    monkeypatch.setenv("CLAIMWISE_LOG_FILE", "")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    monkeypatch.setenv("CLAIMWISE_RELEVANCE_THRESHOLD", "1.0")
    logger = logging.getLogger("claimwise")
    saved, logger.handlers = logger.handlers, []
    yield
    logger.handlers = saved


@pytest.fixture
def database(tmp_path):
    return Database(str(tmp_path / "chat.db"))


@pytest.fixture
def store(tmp_path):
    with ChromaVectorStore(
        persist_directory=str(tmp_path / "vectors"), collection_name="test_chunks"
    ) as vector_store:
        yield vector_store


def embed_content(**kwargs):
    return Mock(embeddings=[Mock(values=[0.0, 0.0]) for _ in kwargs["contents"]])


def stream_parts(payload, size=7, finish_reason="STOP"):
    """Split a model reply into stream chunks of ``size`` characters."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    pieces = [text[i : i + size] for i in range(0, len(text), size)]
    parts = [Mock(text=piece, candidates=[]) for piece in pieces]
    candidate = Mock()
    candidate.finish_reason.name = finish_reason
    parts.append(Mock(text="", candidates=[candidate]))
    return parts


def model_reply(**overrides):
    reply = {
        "answer": "Room rent is covered up to INR 5,000 per day.",
        "key_points": ["Daily limit of INR 5,000"],
        "citations": [{"evidence_id": "E1", "page_refs": [3]}],
        "insufficient_evidence": False,
        "limitations": [],
    }
    return {**reply, **overrides}


@pytest.fixture
def client():
    fake = Mock()
    fake.models.embed_content.side_effect = embed_content
    fake.models.generate_content_stream.side_effect = (
        lambda **_kwargs: iter(stream_parts(model_reply()))
    )
    return fake


@pytest.fixture
def policy_chunk():
    return {
        "chunk_id": "doc-chunk-0",
        "document_id": "doc",
        "text": "Room Rent is covered up to INR 5,000 per day of hospitalisation.",
        "metadata": {
            "document_id": "doc",
            "embedding_model": "gemini-embedding-001",
            "clause_number": "3.1",
            "clause_heading": "Room Rent",
            "page_refs": [3],
        },
    }


@pytest.fixture
def indexed_store(store, policy_chunk):
    store.index_chunks([policy_chunk], [[0.0, 0.0]])
    return store