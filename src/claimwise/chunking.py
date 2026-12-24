"""Create clause-aware, JSON-serializable chunks from reconstructed documents."""

from typing import Any


DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 150


def _validate_settings(chunk_size: int, chunk_overlap: int) -> None:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer.")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
        raise TypeError("chunk_overlap must be an integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")


def _document_id(document: dict[str, Any]) -> str:
    existing_id = document.get("document_id")
    if existing_id:
        return str(existing_id)

    source = document.get("source")
    if isinstance(source, dict):
        filename = source.get("filename")
        if filename:
            return str(filename)

        metadata = source.get("metadata")
        if isinstance(metadata, dict) and metadata.get("title"):
            return str(metadata["title"])

    return "document"


def _source_block_map(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    source_blocks = document.get("source_blocks")
    if not isinstance(source_blocks, list):
        return {}
    return {
        block["id"]: block
        for block in source_blocks
        if isinstance(block, dict) and block.get("id")
    }


def _deduplicate(values: list[Any]) -> list[Any]:
    result = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


def _page_refs_for_source_ids(
    source_ids: list[str],
    source_blocks: dict[str, dict[str, Any]],
) -> list[int]:
    page_refs = []
    for source_id in source_ids:
        block = source_blocks.get(source_id)
        if not isinstance(block, dict):
            continue
        page_number = block.get("physical_page_number")
        if isinstance(page_number, int) and page_number not in page_refs:
            page_refs.append(page_number)
    return page_refs


def _heading_chain(
    node: dict[str, Any],
    node_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    chain = []
    current = node
    visited = set()

    while isinstance(current, dict):
        node_id = current.get("id")
        if node_id in visited:
            break
        if node_id:
            visited.add(node_id)
        chain.append(current)
        parent_id = current.get("parent_id")
        if not parent_id:
            break
        current = node_map.get(parent_id)

    chain.reverse()
    return chain


def _node_metadata(
    node: dict[str, Any],
    node_map: dict[str, dict[str, Any]],
    source_blocks: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    heading_chain = _heading_chain(node, node_map)
    section_node = next(
        (
            item
            for item in heading_chain
            if item.get("kind") == "section"
        ),
        None,
    )
    node_kind = node.get("kind")
    clause_number = (
        node.get("number")
        if node_kind in ("clause", "subclause")
        else None
    )
    clause_heading = (
        node.get("heading_text")
        if node_kind in ("clause", "subclause")
        else None
    )

    context_source_ids = []
    for heading_node in heading_chain:
        context_source_ids.extend(heading_node.get("source_block_ids", []))

    context_source_ids = _deduplicate(context_source_ids)
    context_page_refs = _page_refs_for_source_ids(
        context_source_ids,
        source_blocks,
    )

    return {
        "node_id": node.get("id"),
        "parent_node_id": node.get("parent_id"),
        "node_kind": node_kind,
        "section_number": (
            section_node.get("number") if section_node else None
        ),
        "section_heading": (
            section_node.get("heading_text") if section_node else None
        ),
        "clause_number": clause_number,
        "clause_heading": clause_heading,
        "heading_path": [
            item.get("heading_text")
            for item in heading_chain
            if item.get("heading_text")
        ],
        "hierarchy": node.get("hierarchy"),
        "context_source_block_ids": context_source_ids,
        "context_page_refs": context_page_refs,
    }


def _content_units(node: dict[str, Any]) -> list[dict[str, Any]]:
    units = []
    content = node.get("content")
    if not isinstance(content, list):
        return units

    for item in content:
        if not isinstance(item, dict):
            continue

        kind = item.get("kind", "paragraph")
        if kind == "table":
            rows = item.get("rows")
            if isinstance(rows, list) and rows:
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    text = row.get("text")
                    if not isinstance(text, str) or not text:
                        continue
                    units.append(
                        {
                            "text": text,
                            "kind": "table_row",
                            "page_refs": row.get("page_refs", []),
                            "source_block_ids": row.get(
                                "source_block_ids", []
                            ),
                        }
                    )
                continue

        text = item.get("text")
        if not isinstance(text, str) or not text:
            continue
        units.append(
            {
                "text": text,
                "kind": kind,
                "page_refs": item.get("page_refs", []),
                "source_block_ids": item.get("source_block_ids", []),
            }
        )

    return units


def _join_units(units: list[dict[str, Any]]) -> tuple[
    str,
    list[tuple[int, int, dict[str, Any]]],
]:
    text_parts = []
    spans = []
    position = 0
    previous_kind = None

    for unit in units:
        kind = unit["kind"]
        if not text_parts:
            separator = ""
        elif kind == "table_row" and previous_kind == "table_row":
            separator = "\n"
        else:
            separator = "\n\n"

        text_parts.append(separator)
        position += len(separator)
        start = position
        text_parts.append(unit["text"])
        position += len(unit["text"])
        spans.append((start, position, unit))
        previous_kind = kind

    return "".join(text_parts), spans


def _split_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind("\n", start + 1, end)
            if boundary <= start:
                boundary = text.rfind(" ", start + 1, end)
            if boundary > start:
                end = boundary

        chunks.append(text[start:end])
        if end == len(text):
            break

        start = max(end - chunk_overlap, start + 1)

    return chunks


def _source_refs_for_span(
    spans: list[tuple[int, int, dict[str, Any]]],
    start: int,
    end: int,
) -> tuple[list[int], list[str]]:
    page_refs = []
    source_ids = []

    for unit_start, unit_end, unit in spans:
        if max(start, unit_start) >= min(end, unit_end):
            continue
        for page_number in unit.get("page_refs", []):
            if (
                isinstance(page_number, int)
                and page_number not in page_refs
            ):
                page_refs.append(page_number)
        source_ids.extend(unit.get("source_block_ids", []))

    return page_refs, _deduplicate(source_ids)


def _metadata_page_refs(
    page_refs: list[Any],
    source_ids: list[str],
    source_blocks: dict[str, dict[str, Any]],
) -> list[int]:
    result = [
        page_number
        for page_number in page_refs
        if isinstance(page_number, int)
    ]
    result.extend(_page_refs_for_source_ids(source_ids, source_blocks))
    return _deduplicate(result)


def _base_chunk_metadata(
    document: dict[str, Any],
    document_id: str,
    content_type: str,
    content_types: list[str],
) -> dict[str, Any]:
    source = document.get("source")
    source = source if isinstance(source, dict) else {}
    metadata = source.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}

    return {
        "document_id": document_id,
        "source_filename": source.get("filename"),
        "document_metadata": metadata,
        "content_type": content_type,
        "content_types": content_types,
        "chunk_index": None,
        "chunk_order": None,
        "is_complete_clause": False,
        "split_part": None,
        "overlap_chars": 0,
        "node_id": None,
        "parent_node_id": None,
        "node_kind": None,
        "section_number": None,
        "section_heading": None,
        "clause_number": None,
        "clause_heading": None,
        "heading_path": [],
        "page_refs": [],
        "source_block_ids": [],
    }


def _make_chunk(
    document_id: str,
    text: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "chunk_id": "",
        "document_id": document_id,
        "text": text,
        "metadata": metadata,
    }


def _chunk_node(
    document: dict[str, Any],
    node: dict[str, Any],
    node_map: dict[str, dict[str, Any]],
    source_blocks: dict[str, dict[str, Any]],
    document_id: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[dict[str, Any]]:
    node_metadata = _node_metadata(node, node_map, source_blocks)
    content_types = [node.get("kind", "clause")]
    content = node.get("content")
    if isinstance(content, list):
        content_types.extend(
            item.get("kind", "paragraph")
            for item in content
            if isinstance(item, dict)
        )
    content_types.extend(
        item["kind"]
        for item in _content_units(node)
    )
    content_types = _deduplicate(content_types)

    context_text = "\n".join(node_metadata["heading_path"])
    context_source_ids = node_metadata["context_source_block_ids"]
    context_page_refs = node_metadata["context_page_refs"]

    units = _content_units(node)
    body_text, spans = _join_units(units)
    body_source_ids = _deduplicate(
        source_id
        for unit in units
        for source_id in unit.get("source_block_ids", [])
    )
    body_page_refs = _metadata_page_refs(
        [
            page_number
            for unit in units
            for page_number in unit.get("page_refs", [])
        ],
        body_source_ids,
        source_blocks,
    )

    base_metadata = _base_chunk_metadata(
        document,
        document_id,
        node.get("kind", "clause"),
        content_types,
    )
    base_metadata.update(node_metadata)

    chunks = []
    if not body_text:
        if len(context_text) <= chunk_size:
            text = context_text
            metadata = dict(base_metadata)
            metadata["is_complete_clause"] = True
            metadata["chunk_type"] = "complete_clause"
            metadata["page_refs"] = context_page_refs
            metadata["source_block_ids"] = context_source_ids
            chunks.append(_make_chunk(document_id, text, metadata))
        else:
            for part, text in enumerate(
                _split_text(context_text, chunk_size, chunk_overlap),
                start=1,
            ):
                metadata = dict(base_metadata)
                metadata["chunk_type"] = "split_clause"
                metadata["split_part"] = part
                metadata["overlap_chars"] = chunk_overlap
                metadata["page_refs"] = context_page_refs
                metadata["source_block_ids"] = context_source_ids
                chunks.append(
                    _make_chunk(
                        document_id,
                        text,
                        metadata,
                    )
                )
        return chunks

    if len(body_text) <= chunk_size:
        text = (
            f"{context_text}\n\n{body_text}"
            if context_text
            else body_text
        )
        metadata = dict(base_metadata)
        metadata["is_complete_clause"] = True
        metadata["chunk_type"] = "complete_clause"
        metadata["page_refs"] = _deduplicate(
            context_page_refs + body_page_refs
        )
        metadata["source_block_ids"] = _deduplicate(
            context_source_ids + body_source_ids
        )
        chunks.append(_make_chunk(document_id, text, metadata))
        return chunks

    body_chunks = _split_text(body_text, chunk_size, chunk_overlap)
    body_position = 0
    for part, body_chunk in enumerate(body_chunks, start=1):
        start = body_text.find(body_chunk, body_position)
        if start < 0:
            start = body_position
        end = start + len(body_chunk)
        body_position = end - chunk_overlap

        chunk_page_refs, chunk_source_ids = _source_refs_for_span(
            spans,
            start,
            end,
        )
        text = (
            f"{context_text}\n\n{body_chunk}"
            if context_text
            else body_chunk
        )
        metadata = dict(base_metadata)
        metadata["chunk_type"] = "split_clause"
        metadata["split_part"] = part
        metadata["overlap_chars"] = chunk_overlap
        metadata["page_refs"] = _metadata_page_refs(
            context_page_refs + chunk_page_refs,
            context_source_ids + chunk_source_ids,
            source_blocks,
        )
        metadata["source_block_ids"] = _deduplicate(
            context_source_ids + chunk_source_ids
        )
        chunks.append(_make_chunk(document_id, text, metadata))

    return chunks


def _chunk_unclassified(
    document: dict[str, Any],
    item: dict[str, Any],
    source_blocks: dict[str, dict[str, Any]],
    document_id: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[dict[str, Any]]:
    kind = item.get("kind", "unclassified")
    content_types = [kind]
    units = []

    if kind == "table":
        rows = item.get("rows")
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                text = row.get("text")
                if not isinstance(text, str) or not text:
                    continue
                units.append(
                    {
                        "text": text,
                        "kind": "table_row",
                        "page_refs": row.get("page_refs", []),
                        "source_block_ids": row.get(
                            "source_block_ids", []
                        ),
                    }
                )

    if not units:
        text = item.get("text")
        if isinstance(text, str) and text:
            units.append(
                {
                    "text": text,
                    "kind": kind,
                    "page_refs": item.get("page_refs", []),
                    "source_block_ids": item.get("source_block_ids", []),
                }
            )

    body_text, spans = _join_units(units)
    if not body_text:
        return []

    base_metadata = _base_chunk_metadata(
        document,
        document_id,
        kind,
        content_types,
    )
    base_metadata["candidate_parent_ids"] = item.get(
        "candidate_parent_ids", []
    )
    base_metadata["reason"] = item.get("reason")
    base_metadata["table_id"] = item.get("table_id")

    chunks = []
    body_chunks = _split_text(body_text, chunk_size, chunk_overlap)
    body_position = 0
    for part, body_chunk in enumerate(body_chunks, start=1):
        start = body_text.find(body_chunk, body_position)
        if start < 0:
            start = body_position
        end = start + len(body_chunk)
        body_position = end - chunk_overlap

        chunk_page_refs, chunk_source_ids = _source_refs_for_span(
            spans,
            start,
            end,
        )
        metadata = dict(base_metadata)
        metadata["chunk_type"] = (
            "split_unclassified"
            if len(body_chunks) > 1
            else "unclassified"
        )
        metadata["split_part"] = part if len(body_chunks) > 1 else None
        metadata["overlap_chars"] = (
            chunk_overlap if len(body_chunks) > 1 else 0
        )
        metadata["page_refs"] = _metadata_page_refs(
            chunk_page_refs,
            chunk_source_ids,
            source_blocks,
        )
        metadata["source_block_ids"] = chunk_source_ids
        chunks.append(_make_chunk(document_id, body_chunk, metadata))

    return chunks


def chunk_document(
    document: dict[str, Any],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Convert reconstructed document data into structured chunks."""
    _validate_settings(chunk_size, chunk_overlap)
    if not isinstance(document, dict):
        raise TypeError("document must be a dictionary.")

    nodes = document.get("nodes")
    unclassified = document.get("unclassified")
    if not isinstance(nodes, list):
        nodes = []
    if not isinstance(unclassified, list):
        unclassified = []

    document_id = _document_id(document)
    source_blocks = _source_block_map(document)
    node_map = {
        node["id"]: node
        for node in nodes
        if isinstance(node, dict) and node.get("id")
    }

    chunks = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        chunks.extend(
            _chunk_node(
                document,
                node,
                node_map,
                source_blocks,
                document_id,
                chunk_size,
                chunk_overlap,
            )
        )

    for item in unclassified:
        if not isinstance(item, dict):
            continue
        chunks.extend(
            _chunk_unclassified(
                document,
                item,
                source_blocks,
                document_id,
                chunk_size,
                chunk_overlap,
            )
        )

    for index, chunk in enumerate(chunks):
        chunk["chunk_id"] = f"{document_id}-chunk-{index}"
        chunk["metadata"]["chunk_index"] = index
        chunk["metadata"]["chunk_order"] = index

    return chunks
