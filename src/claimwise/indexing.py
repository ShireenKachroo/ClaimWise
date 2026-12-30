"""Orchestrate PDF extraction through persistent vector indexing."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable

from claimwise.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_document,
)
from claimwise.config import get_embedding_model
from claimwise.documents import extract_pdf
from claimwise.embeddings import (
    DEFAULT_BATCH_SIZE,
    EmbeddingError,
    generate_embeddings,
)
from claimwise.structure import reconstruct_document
from claimwise.vector_store import ChromaVectorStore


def _safe_artifact_name(document_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]+", "-", document_id).strip("-")
    if not safe:
        safe = "document"
    if safe != document_id:
        digest = hashlib.sha256(document_id.encode("utf-8")).hexdigest()[:12]
        safe = f"{safe[:80]}-{digest}"
    return safe


def _save_artifact(
    artifact_root: str | Path,
    stage: str,
    document_id: str,
    data: Any,
) -> str:
    artifact_path = (
        Path(artifact_root)
        / stage
        / f"{_safe_artifact_name(document_id)}.json"
    )
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    with artifact_path.open("w", encoding="utf-8") as artifact_file:
        json.dump(
            data,
            artifact_file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    return str(artifact_path)


def _document_id(pdf_bytes: bytes, document_id: str | None) -> str:
    if document_id is not None:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be a non-empty string.")
        return document_id.strip()
    return hashlib.sha256(pdf_bytes).hexdigest()


def _page_warnings(extraction: dict[str, Any]) -> list[dict[str, Any]]:
    warnings = []
    pages = extraction.get("pages")
    if not isinstance(pages, list):
        return warnings

    for page in pages:
        if not isinstance(page, dict):
            continue
        for warning in page.get("warnings", []):
            warnings.append(
                {
                    "stage": "extraction",
                    "physical_page_number": page.get(
                        "physical_page_number"
                    ),
                    "message": warning,
                }
            )
    return warnings


def _structured_warnings(structured: dict[str, Any]) -> list[dict[str, Any]]:
    warnings = []
    for warning in structured.get("warnings", []):
        if isinstance(warning, dict):
            warnings.append({"stage": "structure", **warning})
        else:
            warnings.append(
                {
                    "stage": "structure",
                    "message": str(warning),
                }
            )
    return warnings


def _notify(
    progress_callback: Callable[[str, dict[str, Any]], None] | None,
    stage: str,
    **details: Any,
) -> None:
    """Report that a pipeline stage is about to start."""
    if progress_callback is not None:
        progress_callback(stage, details)


def _error(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


def _failed_result(
    *,
    document_id: str | None,
    original_filename: str,
    error: dict[str, str],
    pages_processed: int = 0,
    chunks_generated: int = 0,
    chunks_indexed: int = 0,
    warnings: list[dict[str, Any]] | None = None,
    artifacts: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "document_id": document_id,
        "original_filename": original_filename,
        "status": "failed",
        "pages_processed": pages_processed,
        "chunks_generated": chunks_generated,
        "chunks_indexed": chunks_indexed,
        "warnings": warnings or [],
        "errors": [error],
        "artifacts": artifacts or {},
    }


def index_document(
    pdf_bytes: bytes,
    original_filename: str,
    *,
    document_id: str | None = None,
    save_artifacts: bool = True,
    artifact_root: str | Path = "data",
    store: Any | None = None,
    persist_directory: str | None = None,
    collection_name: str | None = None,
    embedding_client: Any | None = None,
    embedding_model: str | None = None,
    embedding_task_type: str | None = None,
    embedding_batch_size: int = DEFAULT_BATCH_SIZE,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    progress_callback: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Extract, structure, chunk, embed, and persist one uploaded PDF."""
    if not isinstance(pdf_bytes, bytes):
        return _failed_result(
            document_id=document_id,
            original_filename=original_filename,
            error=_error(
                "invalid_input",
                "pdf_bytes must be bytes.",
            ),
        )
    if not isinstance(original_filename, str) or not original_filename.strip():
        return _failed_result(
            document_id=document_id,
            original_filename=original_filename,
            error=_error(
                "invalid_filename",
                "original_filename must be a non-empty string.",
            ),
        )
    if not isinstance(save_artifacts, bool):
        return _failed_result(
            document_id=document_id,
            original_filename=original_filename,
            error=_error(
                "invalid_artifact_setting",
                "save_artifacts must be a boolean.",
            ),
        )

    try:
        stable_document_id = _document_id(pdf_bytes, document_id)
    except ValueError as exc:
        return _failed_result(
            document_id=document_id,
            original_filename=original_filename,
            error=_error("invalid_document_id", str(exc)),
        )

    artifacts: dict[str, str] = {}
    warnings: list[dict[str, Any]] = []

    _notify(progress_callback, "extracting")
    try:
        extraction = extract_pdf(pdf_bytes, original_filename)
    except Exception as exc:
        return _failed_result(
            document_id=stable_document_id,
            original_filename=original_filename,
            error=_error(
                "extraction_failure",
                f"{type(exc).__name__}: {exc}",
            ),
        )

    if not isinstance(extraction, dict):
        return _failed_result(
            document_id=stable_document_id,
            original_filename=original_filename,
            error=_error(
                "invalid_extraction",
                "PDF extraction did not return a dictionary.",
            ),
        )
    if extraction.get("status") == "failed":
        extraction_errors = extraction.get("errors", [])
        error = (
            extraction_errors[0]
            if extraction_errors
            else _error("extraction_failed", "PDF extraction failed.")
        )
        return _failed_result(
            document_id=stable_document_id,
            original_filename=original_filename,
            error=error,
            warnings=_page_warnings(extraction),
        )

    pages = extraction.get("pages")
    if not isinstance(pages, list) or not pages:
        return _failed_result(
            document_id=stable_document_id,
            original_filename=original_filename,
            error=_error(
                "empty_extraction",
                "PDF extraction returned no pages.",
            ),
            warnings=_page_warnings(extraction),
        )

    pages_processed = len(pages)
    warnings.extend(_page_warnings(extraction))

    if save_artifacts:
        try:
            artifacts["extracted"] = _save_artifact(
                artifact_root,
                "extracted",
                stable_document_id,
                extraction,
            )
        except (OSError, TypeError, ValueError) as exc:
            return _failed_result(
                document_id=stable_document_id,
                original_filename=original_filename,
                error=_error(
                    "artifact_write_failure",
                    f"Could not save extracted artifact: {exc}",
                ),
                pages_processed=pages_processed,
                warnings=warnings,
                artifacts=artifacts,
            )

    _notify(progress_callback, "structuring", pages=pages_processed)
    try:
        structured = reconstruct_document(extraction)
    except Exception as exc:
        return _failed_result(
            document_id=stable_document_id,
            original_filename=original_filename,
            error=_error(
                "structure_failure",
                f"{type(exc).__name__}: {exc}",
            ),
            pages_processed=pages_processed,
            warnings=warnings,
            artifacts=artifacts,
        )

    if not isinstance(structured, dict):
        return _failed_result(
            document_id=stable_document_id,
            original_filename=original_filename,
            error=_error(
                "invalid_structure",
                "Document reconstruction did not return a dictionary.",
            ),
            pages_processed=pages_processed,
            warnings=warnings,
            artifacts=artifacts,
        )
    if structured.get("status") == "failed":
        structure_errors = structured.get("errors", [])
        error = (
            structure_errors[0]
            if structure_errors
            else _error("structure_failed", "Document reconstruction failed.")
        )
        return _failed_result(
            document_id=stable_document_id,
            original_filename=original_filename,
            error=error,
            pages_processed=pages_processed,
            warnings=warnings,
            artifacts=artifacts,
        )

    warnings.extend(_structured_warnings(structured))
    structured["document_id"] = stable_document_id

    if save_artifacts:
        try:
            artifacts["structured"] = _save_artifact(
                artifact_root,
                "structured",
                stable_document_id,
                structured,
            )
        except (OSError, TypeError, ValueError) as exc:
            return _failed_result(
                document_id=stable_document_id,
                original_filename=original_filename,
                error=_error(
                    "artifact_write_failure",
                    f"Could not save structured artifact: {exc}",
                ),
                pages_processed=pages_processed,
                warnings=warnings,
                artifacts=artifacts,
            )

    _notify(progress_callback, "chunking")
    try:
        chunks = chunk_document(
            structured,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except Exception as exc:
        return _failed_result(
            document_id=stable_document_id,
            original_filename=original_filename,
            error=_error(
                "chunking_failure",
                f"{type(exc).__name__}: {exc}",
            ),
            pages_processed=pages_processed,
            warnings=warnings,
            artifacts=artifacts,
        )

    if not isinstance(chunks, list):
        return _failed_result(
            document_id=stable_document_id,
            original_filename=original_filename,
            error=_error(
                "invalid_chunks",
                "Chunking did not return a list.",
            ),
            pages_processed=pages_processed,
            warnings=warnings,
            artifacts=artifacts,
        )
    if not chunks:
        return _failed_result(
            document_id=stable_document_id,
            original_filename=original_filename,
            error=_error(
                "zero_chunks",
                "Chunking produced no chunks.",
            ),
            pages_processed=pages_processed,
            warnings=warnings,
            artifacts=artifacts,
        )

    if save_artifacts:
        try:
            artifacts["chunks"] = _save_artifact(
                artifact_root,
                "chunks",
                stable_document_id,
                chunks,
            )
        except (OSError, TypeError, ValueError) as exc:
            return _failed_result(
                document_id=stable_document_id,
                original_filename=original_filename,
                error=_error(
                    "artifact_write_failure",
                    f"Could not save chunks artifact: {exc}",
                ),
                pages_processed=pages_processed,
                chunks_generated=len(chunks),
                warnings=warnings,
                artifacts=artifacts,
            )

    selected_embedding_model = embedding_model or get_embedding_model()

    _notify(progress_callback, "embedding", chunks=len(chunks))
    try:
        embeddings = generate_embeddings(
            chunks,
            client=embedding_client,
            model=selected_embedding_model,
            task_type=embedding_task_type,
            batch_size=embedding_batch_size,
        )
    except (EmbeddingError, TypeError, ValueError, RuntimeError, OSError) as exc:
        return _failed_result(
            document_id=stable_document_id,
            original_filename=original_filename,
            error=_error(
                "embedding_failure",
                f"{type(exc).__name__}: {exc}",
            ),
            pages_processed=pages_processed,
            chunks_generated=len(chunks),
            warnings=warnings,
            artifacts=artifacts,
        )

    for chunk in chunks:
        if isinstance(chunk, dict) and isinstance(chunk.get("metadata"), dict):
            chunk["metadata"]["embedding_model"] = selected_embedding_model

    if not isinstance(embeddings, list) or len(embeddings) != len(chunks):
        return _failed_result(
            document_id=stable_document_id,
            original_filename=original_filename,
            error=_error(
                "invalid_embeddings",
                "Embedding generation returned an unexpected result.",
            ),
            pages_processed=pages_processed,
            chunks_generated=len(chunks),
            warnings=warnings,
            artifacts=artifacts,
        )

    _notify(progress_callback, "storing", chunks=len(chunks))
    owns_store = store is None
    try:
        vector_store = store or ChromaVectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
    except Exception as exc:
        return _failed_result(
            document_id=stable_document_id,
            original_filename=original_filename,
            error=_error(
                "storage_failure",
                f"{type(exc).__name__}: {exc}",
            ),
            pages_processed=pages_processed,
            chunks_generated=len(chunks),
            warnings=warnings,
            artifacts=artifacts,
        )

    try:
        storage_result = vector_store.index_chunks(chunks, embeddings)
    except Exception as exc:
        return _failed_result(
            document_id=stable_document_id,
            original_filename=original_filename,
            error=_error(
                "storage_failure",
                f"{type(exc).__name__}: {exc}",
            ),
            pages_processed=pages_processed,
            chunks_generated=len(chunks),
            warnings=warnings,
            artifacts=artifacts,
        )
    finally:
        if owns_store:
            vector_store.close()

    if not isinstance(storage_result, dict):
        return _failed_result(
            document_id=stable_document_id,
            original_filename=original_filename,
            error=_error(
                "invalid_storage_result",
                "ChromaDB indexing did not return a dictionary.",
            ),
            pages_processed=pages_processed,
            chunks_generated=len(chunks),
            warnings=warnings,
            artifacts=artifacts,
        )

    chunks_indexed = storage_result.get("indexed")
    if not isinstance(chunks_indexed, int) or chunks_indexed != len(chunks):
        return _failed_result(
            document_id=stable_document_id,
            original_filename=original_filename,
            error=_error(
                "storage_count_mismatch",
                "ChromaDB did not index the expected number of chunks.",
            ),
            pages_processed=pages_processed,
            chunks_generated=len(chunks),
            warnings=warnings,
            artifacts=artifacts,
        )

    return {
        "document_id": stable_document_id,
        "original_filename": original_filename,
        "status": "completed",
        "pages_processed": pages_processed,
        "chunks_generated": len(chunks),
        "chunks_indexed": chunks_indexed,
        "warnings": warnings,
        "errors": [],
        "artifacts": artifacts,
    }