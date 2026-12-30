"""Validate an upload, detect duplicates and run the existing indexing pipeline."""

import hashlib
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

from google.genai import errors

from claimwise.config import get_max_upload_mb
from claimwise.indexing import index_document
from claimwise.observability import log_event, new_request_id
from claimwise.storage import Database


_EMBED_BATCH_SIZE = 50
_RETRY_DELAYS = (5, 20, 45)
_STAGES = {
    "extracting": (0.10, "Extracting text"),
    "structuring": (0.20, "Structuring sections and clauses"),
    "chunking": (0.30, "Chunking"),
    "embedding": (0.35, "Generating embeddings"),
    "storing": (0.92, "Storing vectors"),
}
_MESSAGES = {
    "invalid_pdf": "This file is not a readable PDF.",
    "password_required": "This PDF is password protected. Upload an unlocked copy.",
    "no_pages": "This PDF has no pages.",
    "zero_chunks": (
        "No readable text was found. Scanned or image-only PDFs need OCR, "
        "which ClaimWise does not perform."
    ),
    "embedding_failure": (
        "Embedding generation failed. Check your Gemini API key and quota, "
        "then try again."
    ),
    "storage_failure": "The policy could not be saved to the vector database.",
}

ProgressCallback = Callable[[float, str], None]


@dataclass
class IngestResult:
    status: str  # "indexed", "duplicate" or "failed"
    message: str
    document_id: str | None = None
    detail: str = ""


class _ProgressModels:
    """Report each real embedding batch and retry rate-limited requests."""

    def __init__(self, models: Any, total: int, on_progress: ProgressCallback) -> None:
        self._models = models
        self.total = total
        self.done = 0
        self._on_progress = on_progress

    def embed_content(self, **kwargs: Any) -> Any:
        for delay in (*_RETRY_DELAYS, None):
            try:
                response = self._models.embed_content(**kwargs)
                break
            except errors.APIError as exc:
                if delay is None or exc.code not in (429, 500, 503):
                    raise
                log_event(
                    "embedding_retry", level=logging.WARNING,
                    code=exc.code, wait_seconds=delay,
                )
                self._on_progress(
                    self._fraction(),
                    f"Gemini is busy (code {exc.code}). Retrying in {delay}s",
                )
                time.sleep(delay)
        self.done += len(kwargs["contents"])
        self._on_progress(
            self._fraction(),
            f"Generating embeddings: {self.done} of {self.total}",
        )
        return response

    def _fraction(self) -> float:
        return 0.35 + 0.55 * min(self.done / max(self.total, 1), 1.0)


class _ProgressClient:
    def __init__(self, models: _ProgressModels) -> None:
        self.models = models


def is_indexed(store: Any, document_id: str) -> bool:
    result = store.collection.get(
        where={"document_id": document_id}, limit=1, include=["metadatas"]
    )
    return bool(result.get("ids"))


def ingest_pdf(
    pdf_bytes: bytes,
    filename: str,
    *,
    database: Database,
    store: Any,
    client: Any,
    on_progress: ProgressCallback = lambda _fraction, _label: None,
) -> IngestResult:
    """Index one uploaded PDF and record it only if every stage succeeds."""
    request_id = new_request_id()
    started = time.monotonic()
    on_progress(0.02, "Uploading")

    def fail(code: str, message: str, detail: str = "") -> IngestResult:
        log_event(
            "indexing_failed", level=logging.ERROR,
            request_id=request_id, code=code,
        )
        return IngestResult("failed", message, detail=detail or code)

    if not pdf_bytes:
        return fail("empty_file", "The file is empty.")
    limit = get_max_upload_mb()
    if len(pdf_bytes) > limit * 1024 * 1024:
        return fail("too_large", f"The file is larger than the {limit} MB limit.")
    if b"%PDF" not in pdf_bytes[:1024]:
        return fail("invalid_pdf", _MESSAGES["invalid_pdf"])

    document_id = hashlib.sha256(pdf_bytes).hexdigest()
    try:
        if database.get_document(document_id) and is_indexed(store, document_id):
            log_event(
                "indexing_duplicate",
                request_id=request_id, document_id=document_id[:12],
            )
            return IngestResult(
                "duplicate",
                "This policy is already indexed, so it was not processed again.",
                document_id,
            )

        embedding_models = _ProgressModels(client.models, 0, on_progress)

        def stage(name: str, details: dict[str, Any]) -> None:
            embedding_models.total = details.get("chunks", embedding_models.total)
            log_event(
                "indexing_stage", request_id=request_id,
                stage=name, document_id=document_id[:12],
            )
            on_progress(*_STAGES[name])

        result = index_document(
            pdf_bytes,
            filename,
            save_artifacts=False,
            store=store,
            embedding_client=_ProgressClient(embedding_models),
            embedding_batch_size=_EMBED_BATCH_SIZE,
            progress_callback=stage,
        )
        if result["status"] != "completed":
            error = result["errors"][0]
            return fail(
                error["code"],
                _MESSAGES.get(error["code"], "The policy could not be indexed."),
                f"{error['code']}: {error['message']}",
            )
        database.save_document(
            document_id,
            filename,
            pages=result["pages_processed"],
            chunks=result["chunks_indexed"],
            size_bytes=len(pdf_bytes),
            warnings=len(result["warnings"]),
        )
    except Exception as exc:
        return fail(
            "unexpected_error",
            "Indexing failed unexpectedly. Please try again.",
            type(exc).__name__,
        )

    on_progress(1.0, "Indexing complete")
    log_event(
        "indexing_completed",
        request_id=request_id,
        document_id=document_id[:12],
        pages=result["pages_processed"],
        chunks=result["chunks_indexed"],
        latency_ms=round((time.monotonic() - started) * 1000),
    )
    return IngestResult("indexed", f"{filename} is ready for questions.", document_id)