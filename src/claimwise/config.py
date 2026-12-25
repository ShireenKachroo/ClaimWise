"""Application settings and environment configuration."""

import os

from dotenv import load_dotenv


load_dotenv()


DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_EMBEDDING_TASK_TYPE = "RETRIEVAL_DOCUMENT"
DEFAULT_CHROMA_PERSIST_DIRECTORY = "chroma_db"
DEFAULT_CHROMA_COLLECTION_NAME = "claimwise_chunks"


def get_gemini_api_key() -> str | None:
    """Return the configured Gemini API key without exposing it."""
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def get_embedding_model() -> str:
    return os.getenv(
        "GEMINI_EMBEDDING_MODEL",
        DEFAULT_EMBEDDING_MODEL,
    )


def get_embedding_task_type() -> str:
    return os.getenv(
        "GEMINI_EMBEDDING_TASK_TYPE",
        DEFAULT_EMBEDDING_TASK_TYPE,
    )


def get_chroma_persist_directory() -> str:
    return os.getenv(
        "CHROMA_PERSIST_DIRECTORY",
        DEFAULT_CHROMA_PERSIST_DIRECTORY,
    )


def get_chroma_collection_name() -> str:
    return os.getenv(
        "CHROMA_COLLECTION_NAME",
        DEFAULT_CHROMA_COLLECTION_NAME,
    )
