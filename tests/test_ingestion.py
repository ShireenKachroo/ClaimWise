"""Upload validation, real progress stages and duplicate detection."""

import pymupdf

from claimwise.ingestion import ingest_pdf


def _pdf(text="1.\nCoverage\nHospitalisation expenses are covered by this policy."):
    with pymupdf.open() as document:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
        return document.tobytes()


def _ingest(data, database, store, client, name="policy.pdf"):
    labels = []
    result = ingest_pdf(
        data, name, database=database, store=store, client=client,
        on_progress=lambda _fraction, label: labels.append(label),
    )
    return result, labels


def test_indexes_with_stages_and_detects_duplicates(database, store, client):
    data = _pdf()
    result, labels = _ingest(data, database, store, client)
    assert result.status == "indexed"
    order = [
        "Uploading", "Extracting text", "Structuring sections and clauses",
        "Chunking", "Generating embeddings", "Storing vectors", "Indexing complete",
    ]
    assert [label for label in labels if label in order] == order
    assert database.get_document(result.document_id)["pages"] == 1

    calls = client.models.embed_content.call_count
    again, _ = _ingest(data, database, store, client)
    assert again.status == "duplicate"
    assert client.models.embed_content.call_count == calls


def test_bad_files_fail_without_being_recorded(database, store, client):
    for data in (b"", b"not a pdf", b"%PDF-1.7 broken", _pdf(text="")):
        result, labels = _ingest(data, database, store, client)
        assert result.status == "failed"
        assert "Indexing complete" not in labels
    assert database.list_documents() == []


def test_embedding_failure_is_not_reported_as_success(database, store, client):
    client.models.embed_content.side_effect = RuntimeError("offline")
    result, _ = _ingest(_pdf(), database, store, client)
    assert result.status == "failed"
    assert database.list_documents() == []