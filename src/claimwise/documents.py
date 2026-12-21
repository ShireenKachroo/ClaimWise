"""Extract page-level text and layout information from uploaded PDF data."""

from typing import Any
import pymupdf


_MINIMUM_TEXT_CHARACTERS = 20


def _failed_result(
    source_filename: str | None,
    error_code: str,
    message: str,
) -> dict[str, Any]:
    return {
        "status": "failed",
        "source_filename": source_filename,
        "metadata": None,
        "pages": [],
        "errors": [{"code": error_code, "message": message}],
    }


def _json_bbox(bbox: Any) -> list[float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    return [float(value) for value in bbox]


def _extract_page(page: pymupdf.Page, page_index: int) -> dict[str, Any]:
    layout = page.get_text("dict", sort=True)
    text_blocks = []

    for block in layout.get("blocks", []):
        if block.get("type") != 0:
            continue

        lines = []
        spans = []
        for line in block.get("lines", []):
            line_text = []
            for span in line.get("spans", []):
                span_text = span.get("text")
                if not isinstance(span_text, str) or not span_text:
                    continue

                line_text.append(span_text)
                spans.append(
                    {
                        "text": span_text,
                        "font": span.get("font"),
                        "font_size": (
                            float(span["size"]) if span.get("size") is not None else None
                        ),
                        "flags": span.get("flags"),
                        "bbox": _json_bbox(span.get("bbox")),
                    }
                )
            lines.append("".join(line_text))

        block_text = "\n".join(lines).strip()
        if not block_text:
            continue

        text_blocks.append(
            {
                "order": len(text_blocks),
                "text": block_text,
                "bbox": _json_bbox(block.get("bbox")),
                "spans": spans,
            }
        )

    page_text = "\n".join(block["text"] for block in text_blocks)
    text_char_count = sum(not character.isspace() for character in page_text)

    if text_char_count == 0:
        status = "no_extractable_text"
        warnings = ["No native text was extracted from this page."]
    elif text_char_count < _MINIMUM_TEXT_CHARACTERS:
        status = "insufficient_text"
        warnings = [
            "Fewer than "
            f"{_MINIMUM_TEXT_CHARACTERS} non-whitespace characters were extracted."
        ]
    else:
        status = "extracted"
        warnings = []

    return {
        "page_index": page_index,
        "physical_page_number": page_index + 1,
        "status": status,
        "page_text": page_text,
        "text_blocks": text_blocks,
        "text_char_count": text_char_count,
        "warnings": warnings,
    }


def extract_pdf(
    pdf_bytes: bytes | None,
    source_filename: str | None = None,
) -> dict[str, Any]:
    """Extract native text and layout from PDF bytes without performing OCR."""
    if pdf_bytes is None:
        return _failed_result(
            source_filename,
            "missing_input",
            "No PDF data was provided.",
        )
    if not isinstance(pdf_bytes, bytes):
        return _failed_result(
            source_filename,
            "invalid_input",
            "PDF data must be provided as bytes.",
        )

    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except pymupdf.FileDataError:
        return _failed_result(
            source_filename,
            "invalid_pdf",
            "The provided data is not a readable PDF.",
        )

    with document:
        if document.needs_pass:
            return _failed_result(
                source_filename,
                "password_required",
                "The PDF requires a password and could not be extracted.",
            )

        page_count = document.page_count
        if page_count == 0:
            return _failed_result(
                source_filename,
                "no_pages",
                "The PDF contains no pages to extract.",
            )

        pdf_metadata = document.metadata or {}
        metadata = {
            "title": pdf_metadata.get("title"),
            "author": pdf_metadata.get("author"),
            "subject": pdf_metadata.get("subject"),
            "page_count": page_count,
        }
        pages = [
            _extract_page(page, page_index)
            for page_index, page in enumerate(document)
        ]

    status = (
        "complete"
        if all(page["status"] == "extracted" for page in pages)
        else "partial"
    )
    return {
        "status": status,
        "source_filename": source_filename,
        "metadata": metadata,
        "pages": pages,
        "errors": [],
    }
