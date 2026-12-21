"""Reconstruct document structure from page-level PDF extraction data."""

import json
import re
import statistics
from collections import Counter
from typing import Any


_NUMBERED_HEADING_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)*)(?:\.)?\s*(.*)$",
    re.DOTALL,
)
_BODY_MARKER_RE = re.compile(
    r"^\s*(?:(?:[a-z]|[ivxlcdm]+)[.)]|[0-9]+[.)])\s*",
    re.IGNORECASE,
)
_REFERENCE_RE = re.compile(
    r"\b(?:subject\s+to\s+|pursuant\s+to\s+|refer(?:red)?\s+to\s+"
    r"|in\s+accordance\s+with\s+|as\s+per\s+)?"
    r"(?:clause|section)s?\s+([0-9]+(?:\.[0-9]+)*)",
    re.IGNORECASE,
)
_PROMOTIONAL_RE = re.compile(
    r"^(?:\d+(?:\.\d+)?(?:x|hrs?|mins?|%|lakhs?|crores?)?|"
    r"\d+(?:\.\d+)?\s*(?:x|hrs?|mins?|%|lakhs?|crores?))$",
    re.IGNORECASE,
)


def _source_block_id(page_index: int, block_order: int) -> str:
    return f"p{page_index + 1}-b{block_order}"


def _source_block(page: dict[str, Any], block: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": _source_block_id(page["page_index"], block["order"]),
        "page_index": page["page_index"],
        "physical_page_number": page["physical_page_number"],
        "block_order": block["order"],
        "text": block["text"],
        "bbox": block.get("bbox"),
        "spans": block.get("spans", []),
    }


def _page_ref(page: dict[str, Any]) -> int:
    return page["physical_page_number"]


def _ordered_blocks(page: dict[str, Any]) -> list[dict[str, Any]]:
    """Return a conservative reading order for pages with two columns."""
    blocks = page["text_blocks"]
    valid_boxes = [
        block["bbox"]
        for block in blocks
        if isinstance(block.get("bbox"), list)
        and len(block["bbox"]) == 4
    ]
    if not valid_boxes:
        return blocks

    page_width = max(bbox[2] for bbox in valid_boxes)
    page_height = max(bbox[3] for bbox in valid_boxes)
    column_threshold = page_width * 0.55
    top_full = []
    left_column = []
    right_column = []
    bottom_full = []

    for block in blocks:
        bbox = block.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            left_column.append(block)
            continue

        block_width = bbox[2] - bbox[0]
        if block_width >= column_threshold:
            target = (
                top_full
                if bbox[1] < page_height * 0.25
                else bottom_full
            )
            target.append(block)
        elif bbox[0] < page_width * 0.5:
            left_column.append(block)
        else:
            right_column.append(block)

    def sort_key(block: dict[str, Any]) -> tuple[float, float, int]:
        bbox = block.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            return (float("inf"), float("inf"), block["order"])
        return (bbox[1], bbox[0], block["order"])
    top_full.sort(key=sort_key)
    left_column.sort(key=sort_key)
    right_column.sort(key=sort_key)
    bottom_full.sort(key=sort_key)
    return top_full + left_column + right_column + bottom_full


def _content_item(
    kind: str,
    text: str,
    page: dict[str, Any],
    block: dict[str, Any],
) -> dict[str, Any]:
    return {
        "kind": kind,
        "text": text,
        "page_refs": [_page_ref(page)],
        "source_block_ids": [
            _source_block_id(page["page_index"], block["order"])
        ],
    }


def _page_font_sizes(page: dict[str, Any]) -> list[float]:
    sizes = []
    for block in page["text_blocks"]:
        sizes.extend(
            span["font_size"]
            for span in block.get("spans", [])
            if span.get("font_size") is not None
        )
    return sizes


def _is_bold(block: dict[str, Any]) -> bool:
    return any(
        (span.get("flags") or 0) & 16
        for span in block.get("spans", [])
    )


def _looks_like_table_row(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False

    slash_count = stripped.count("/")
    line_count = len([line for line in stripped.splitlines() if line.strip()])
    digit_count = sum(character.isdigit() for character in stripped)
    return (
        slash_count >= 2
        or (line_count >= 3 and digit_count >= 3)
        or (digit_count >= 8 and stripped.count("\n") >= 2)
    )


def _detect_table_blocks(
    pages: list[dict[str, Any]],
) -> dict[tuple[int, int], str]:
    table_map: dict[tuple[int, int], str] = {}

    for page in pages:
        blocks = page["text_blocks"]
        candidates: set[tuple[int, int]] = set()

        for block in blocks:
            key = (page["page_index"], block["order"])
            if _looks_like_table_row(block["text"]):
                candidates.add(key)

        geometry_run: list[dict[str, Any]] = []
        geometry_runs: list[list[dict[str, Any]]] = []
        previous: dict[str, Any] | None = None

        for block in blocks:
            bbox = block.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                geometry_run = []
                previous = None
                continue

            if previous is not None:
                previous_bbox = previous.get("bbox")
                if isinstance(previous_bbox, list) and len(previous_bbox) == 4:
                    x_close = abs(bbox[0] - previous_bbox[0]) <= 5
                    y_gap = bbox[1] - previous_bbox[3]
                    same_column = x_close and 8 <= y_gap <= 30
                    if same_column:
                        geometry_run.append(block)
                    else:
                        if len(geometry_run) >= 4:
                            geometry_runs.append(geometry_run)
                        geometry_run = [block]
                else:
                    geometry_run = [block]
            else:
                geometry_run = [block]
            previous = block

        if len(geometry_run) >= 4:
            geometry_runs.append(geometry_run)

        for run in geometry_runs:
            candidates.update(
                (page["page_index"], block["order"]) for block in run
            )

        ordered_candidates = sorted(
            candidates,
            key=lambda key: key[1],
        )
        table_number = 0
        current_group: list[tuple[int, int]] = []

        def save_group() -> None:
            nonlocal table_number
            if len(current_group) < 2:
                current_group.clear()
                return
            table_number += 1
            table_id = (
                f"table-p{page['physical_page_number']}-r{table_number}"
            )
            for key in current_group:
                table_map[key] = table_id
            current_group.clear()

        previous_order = -2
        for key in ordered_candidates:
            if key[1] > previous_order + 1:
                save_group()
            current_group.append(key)
            previous_order = key[1]
        save_group()

    return table_map


def _parse_numbered_heading(
    block_text: str,
) -> dict[str, Any] | None:
    match = _NUMBERED_HEADING_RE.match(block_text)
    if match is None:
        return None

    number = match.group(1)
    remainder = match.group(2).strip()
    lines = [line.strip() for line in remainder.splitlines() if line.strip()]
    if not lines:
        return None

    heading_text = lines[0]
    body_lines = []
    body_start = 1

    if (
        len(lines) > 1
        and lines[1].startswith("(")
        and lines[1].endswith(")")
    ):
        heading_text = f"{heading_text} {lines[1]}"
        body_start = 2

    for index, line in enumerate(lines[body_start:], start=body_start):
        if _BODY_MARKER_RE.match(line):
            body_lines = lines[index:]
            break

    if len(heading_text) > 100 or not heading_text:
        return None

    return {
        "number": number,
        "heading_text": heading_text,
        "body_text": "\n".join(body_lines),
    }


def _detect_unnumbered_heading(
    page: dict[str, Any],
    block: dict[str, Any],
    table_map: dict[tuple[int, int], str],
) -> bool:
    key = (page["page_index"], block["order"])
    if key in table_map:
        return False

    text = block["text"].strip()
    if not text or len(text) > 100 or len(text.splitlines()) > 3:
        return False
    if _PROMOTIONAL_RE.match(text.replace(" ", "")):
        return False
    lowered = text.lower()
    if any(
        marker in lowered
        for marker in (
            "10x",
            "3x",
            "2.0",
            "30min",
            "2hrs",
            "unlimited",
            "forever",
            "carry forward",
            "fixed entry age",
            "win-win",
            "don’t lose",
            "what you",
        )
    ):
        return False
    if _BODY_MARKER_RE.match(text):
        return False

    font_sizes = _page_font_sizes(page)
    if not font_sizes:
        return False
    max_font_size = max(font_sizes)
    block_font_size = max(
        (
            span["font_size"]
            for span in block.get("spans", [])
            if span.get("font_size") is not None
        ),
        default=0,
    )
    block_order = block["order"]
    first_block = block_order == min(
        item["order"] for item in page["text_blocks"]
    )

    if block_font_size >= 24 and not text[0].isdigit():
        return True
    if (
        block_font_size >= 18
        and block_font_size >= max_font_size - 0.1
        and not text[0].isdigit()
    ):
        return True
    if first_block and _is_bold(block) and len(text) <= 80:
        return True
    return False


def _classify_special_block(
    page: dict[str, Any],
    block: dict[str, Any],
    repeated_headers: set[str],
) -> str | None:
    text = block["text"].strip()
    bbox = block.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None

    page_y_max = max(
        (
            item["bbox"][3]
            for item in page["text_blocks"]
            if isinstance(item.get("bbox"), list)
            and len(item["bbox"]) == 4
        ),
        default=bbox[3],
    )

    if (
        text in repeated_headers
        and (
            "Insurance Company" in text
            or "Prospectus" in text
        )
    ):
        return "header"

    if any(
        marker in text.lower()
        for marker in (
            "irdai",
            "registered & corporate",
            "read the policy",
            "product name:",
            "product uin:",
            "for your health insurance",
            "call:",
        )
    ):
        return "disclaimer"

    if page_y_max > 60 and bbox[3] >= page_y_max - 20:
        if text.isdigit():
            return "page_number"
        return "footer"
    return None


def _repeated_headers(pages: list[dict[str, Any]]) -> set[str]:
    top_text_counts = Counter()
    for page in pages:
        for block in _ordered_blocks(page):
            bbox = block.get("bbox")
            if (
                isinstance(bbox, list)
                and len(bbox) == 4
                and bbox[1] < 60
            ):
                top_text_counts[block["text"].strip()] += 1
    return {
        text
        for text, count in top_text_counts.items()
        if count >= 2
    }


def _new_node(
    node_id: str,
    kind: str,
    number: str | None,
    heading_text: str,
    source_block_id: str,
    page_number: int,
) -> dict[str, Any]:
    return {
        "id": node_id,
        "kind": kind,
        "number": number,
        "heading_text": heading_text,
        "parent_id": None,
        "hierarchy": {
            "status": "explicit" if number else "inferred",
            "confidence": "high" if number else "low",
            "basis": ["numbering"] if number else ["typography"],
        },
        "page_refs": [page_number],
        "source_block_ids": [source_block_id],
        "content": [],
    }


def _node_id(
    number: str | None,
    page: dict[str, Any],
    block: dict[str, Any],
    number_counts: Counter[str],
    unnumbered_counter: int,
) -> str:
    if number is None:
        return f"node-u-{unnumbered_counter}"
    number_counts[number] += 1
    if number_counts[number] == 1:
        return f"node-{number}"
    return (
        f"node-{number}-p{page['physical_page_number']}"
        f"-b{block['order']}"
    )


def _resolve_parent_ids(nodes: list[dict[str, Any]]) -> None:
    numbered_nodes: dict[str, list[dict[str, Any]]] = {}
    for node in nodes:
        if node["number"]:
            numbered_nodes.setdefault(node["number"], []).append(node)

    for node in nodes:
        number = node["number"]
        if number is None:
            continue
        parts = number.split(".")
        if len(parts) == 1:
            continue
        parent_number = ".".join(parts[:-1])
        candidates = numbered_nodes.get(parent_number, [])
        if candidates:
            node["parent_id"] = candidates[0]["id"]
            node["hierarchy"] = {
                "status": "explicit",
                "confidence": "high",
                "basis": ["numbering"],
            }
        else:
            node["hierarchy"] = {
                "status": "uncertain",
                "confidence": "low",
                "basis": ["numbering"],
            }


def _update_page_refs(node: dict[str, Any], page_number: int) -> None:
    if page_number not in node["page_refs"]:
        node["page_refs"].append(page_number)


def _append_content(
    node: dict[str, Any],
    item: dict[str, Any],
    page_number: int,
) -> None:
    node["content"].append(item)
    _update_page_refs(node, page_number)


def _table_item(table_id: str) -> dict[str, Any]:
    return {
        "kind": "table",
        "table_id": table_id,
        "page_refs": [],
        "source_block_ids": [],
        "columns_reconstructed": False,
        "rows": [],
    }


def _append_table_row(
    table: dict[str, Any],
    page: dict[str, Any],
    block: dict[str, Any],
) -> None:
    page_number = _page_ref(page)
    source_block_id = _source_block_id(page["page_index"], block["order"])
    table["rows"].append(
        {
            "text": block["text"],
            "page_refs": [page_number],
            "source_block_ids": [source_block_id],
        }
    )
    if page_number not in table["page_refs"]:
        table["page_refs"].append(page_number)
    if source_block_id not in table["source_block_ids"]:
        table["source_block_ids"].append(source_block_id)


def _failed_document(
    extraction: dict[str, Any],
    error_code: str,
    message: str,
) -> dict[str, Any]:
    return {
        "schema_version": "1",
        "status": "failed",
        "source": {
            "filename": extraction.get("source_filename"),
            "metadata": extraction.get("metadata"),
            "extraction_status": extraction.get("status"),
        },
        "source_blocks": [],
        "nodes": [],
        "unclassified": [],
        "cross_references": [],
        "warnings": [],
        "errors": [{"code": error_code, "message": message}],
    }


def reconstruct_document(extraction: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct hierarchy and relationships from ``extract_pdf()`` output."""
    if not isinstance(extraction, dict):
        return _failed_document(
            {},
            "invalid_extraction",
            "Extraction output must be a dictionary.",
        )
    if extraction.get("status") == "failed":
        return _failed_document(
            extraction,
            "extraction_failed",
            "The PDF extraction failed.",
        )
    if not isinstance(extraction.get("pages"), list):
        return _failed_document(
            extraction,
            "missing_pages",
            "Extraction output contains no page list.",
        )

    pages = extraction["pages"]
    source_blocks = [
        _source_block(page, block)
        for page in pages
        for block in page["text_blocks"]
    ]
    table_map = _detect_table_blocks(pages)
    repeated_headers = _repeated_headers(pages)

    nodes: list[dict[str, Any]] = []
    unclassified: list[dict[str, Any]] = []
    number_counts: Counter[str] = Counter()
    unnumbered_counter = 0
    current_node: dict[str, Any] | None = None
    table_objects: dict[str, dict[str, Any]] = {}
    block_to_node: dict[tuple[int, int], str | None] = {}

    for page in pages:
        for block in _ordered_blocks(page):
            block_key = (page["page_index"], block["order"])
            source_block_id = _source_block_id(
                page["page_index"], block["order"]
            )
            page_number = _page_ref(page)

            special_kind = _classify_special_block(
                page,
                block,
                repeated_headers,
            )
            if special_kind and block_key not in table_map:
                unclassified.append(
                    {
                        "kind": special_kind,
                        "text": block["text"],
                        "reason": f"detected_{special_kind}",
                        "page_refs": [page_number],
                        "source_block_ids": [source_block_id],
                        "candidate_parent_ids": (
                            [current_node["id"]] if current_node else []
                        ),
                    }
                )
                block_to_node[block_key] = None
                continue

            heading = _parse_numbered_heading(block["text"])
            if heading and block_key not in table_map:
                number = heading["number"]
                node_id = _node_id(
                    number,
                    page,
                    block,
                    number_counts,
                    unnumbered_counter,
                )
                kind = (
                    "section"
                    if number.count(".") == 0
                    else "clause"
                    if number.count(".") == 1
                    else "subclause"
                )
                node = _new_node(
                    node_id,
                    kind,
                    number,
                    heading["heading_text"],
                    source_block_id,
                    page_number,
                )
                nodes.append(node)
                current_node = node
                block_to_node[block_key] = node_id
                if heading["body_text"]:
                    _append_content(
                        node,
                        _content_item(
                            "paragraph",
                            heading["body_text"],
                            page,
                            block,
                        ),
                        page_number,
                    )
                continue

            if _detect_unnumbered_heading(
                page,
                block,
                table_map,
            ):
                unnumbered_counter += 1
                node_id = _node_id(
                    None,
                    page,
                    block,
                    number_counts,
                    unnumbered_counter,
                )
                node = _new_node(
                    node_id,
                    "heading",
                    None,
                    block["text"].strip(),
                    source_block_id,
                    page_number,
                )
                nodes.append(node)
                current_node = node
                block_to_node[block_key] = node_id
                continue

            table_id = table_map.get(block_key)
            if table_id:
                table = table_objects.get(table_id)
                if table is None:
                    table = _table_item(table_id)
                    table_objects[table_id] = table
                    attach_to_node = (
                        current_node is not None
                        and current_node["page_refs"][0] == page_number
                    )
                    if attach_to_node:
                        current_node["content"].append(table)
                    else:
                        table["candidate_parent_ids"] = (
                            [current_node["id"]] if current_node else []
                        )
                        table["reason"] = "uncertain_table_attachment"
                        unclassified.append(table)
                _append_table_row(table, page, block)
                block_to_node[block_key] = (
                    current_node["id"] if current_node else None
                )
                continue

            if current_node:
                _append_content(
                    current_node,
                    _content_item(
                        "paragraph",
                        block["text"],
                        page,
                        block,
                    ),
                    page_number,
                )
                block_to_node[block_key] = current_node["id"]
            else:
                unclassified.append(
                    {
                        "kind": "unclassified",
                        "text": block["text"],
                        "reason": "no_confident_parent",
                        "page_refs": [page_number],
                        "source_block_ids": [source_block_id],
                        "candidate_parent_ids": [],
                    }
                )
                block_to_node[block_key] = None

    _resolve_parent_ids(nodes)

    number_to_nodes: dict[str, list[dict[str, Any]]] = {}
    for node in nodes:
        if node["number"]:
            number_to_nodes.setdefault(node["number"], []).append(node)

    cross_references = []
    for page in pages:
        for block in page["text_blocks"]:
            block_key = (page["page_index"], block["order"])
            source_node_id = block_to_node.get(block_key)
            for match in _REFERENCE_RE.finditer(block["text"]):
                target_label = match.group(1)
                target_nodes = number_to_nodes.get(target_label, [])
                target_node_id = target_nodes[0]["id"] if target_nodes else None
                cross_references.append(
                    {
                        "kind": "explicit",
                        "source_node_id": source_node_id,
                        "source_block_id": _source_block_id(
                            page["page_index"], block["order"]
                        ),
                        "text": match.group(0),
                        "target_label": target_label,
                        "target_node_id": target_node_id,
                        "status": "resolved" if target_node_id else "unresolved",
                    }
                )

    warnings = [
        {
            "page_index": page["page_index"],
            "physical_page_number": page["physical_page_number"],
            "message": warning,
        }
        for page in pages
        for warning in page.get("warnings", [])
    ]

    return {
        "schema_version": "1",
        "status": "complete" if extraction.get("status") == "complete" else "partial",
        "source": {
            "filename": extraction.get("source_filename"),
            "metadata": extraction.get("metadata"),
            "extraction_status": extraction.get("status"),
        },
        "source_blocks": source_blocks,
        "nodes": nodes,
        "unclassified": unclassified,
        "cross_references": cross_references,
        "warnings": warnings,
        "errors": extraction.get("errors", []),
    }


def document_to_json(document: dict[str, Any], indent: int = 2) -> str:
    """Convert a reconstructed document to JSON text."""
    return json.dumps(document, indent=indent, ensure_ascii=False)


def reconstruct_document_json(
    extraction: dict[str, Any],
    indent: int = 2,
) -> str:
    """Reconstruct a document and immediately convert it to JSON text."""
    return document_to_json(reconstruct_document(extraction), indent=indent)
