"""Structured LLM parsing and canonical citation grounding."""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Sequence

from .retriever import RetrievedChunk
from .text_utils import (
    ensure_terminal_punctuation,
    extract_citations,
    format_citation,
    split_sentences,
    strip_inline_citations,
    truncate_text,
    unique_preserving_order,
)


def parse_json_object(raw: str) -> dict[str, Any]:
    """Extract the first JSON object from a model response."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object found in model response")
    data, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(data, dict):
        raise ValueError("Model response JSON must be an object")
    return data


def collect_source_ids(value: Any) -> list[str]:
    """Normalize source identifiers such as S1, S2, or [\"S1\", \"S3\"]."""
    if value is None:
        return []
    if isinstance(value, str):
        values: Iterable[Any] = [value]
    elif isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = [value]

    found: list[str] = []
    for item in values:
        for match in re.findall(r"\bS(\d+)\b", str(item), flags=re.IGNORECASE):
            found.append(f"S{int(match)}")
    return unique_preserving_order(found)


def normalize_llm_items(
    data: dict[str, Any],
) -> tuple[bool, list[dict[str, Any]]]:
    """Accept the documented JSON schema plus a few common model variants."""
    if bool(data.get("insufficient")):
        return True, []

    top_level_ids = collect_source_ids(
        data.get("source_ids") or data.get("sources") or []
    )
    raw_items = data.get("sentences")
    if raw_items is None:
        raw_items = data.get("claims")
    if raw_items is None:
        raw_items = data.get("answer")

    if isinstance(raw_items, str):
        raw_items = [raw_items]
    if not isinstance(raw_items, list):
        raw_items = []

    items: list[dict[str, Any]] = []
    for item in raw_items:
        if isinstance(item, str):
            text = item
            ids = collect_source_ids(text) or top_level_ids
        elif isinstance(item, dict):
            text = str(
                item.get("text")
                or item.get("sentence")
                or item.get("claim")
                or item.get("answer")
                or ""
            )
            ids = collect_source_ids(
                item.get("source_ids")
                or item.get("sources")
                or item.get("citations")
                or []
            )
            ids = ids or collect_source_ids(text) or top_level_ids
        else:
            continue
        items.append({"text": text, "source_ids": ids})
    return False, items


def format_structured_items(
    items: Sequence[dict[str, Any]],
    chunks: Sequence[RetrievedChunk],
) -> list[str]:
    """Convert model sentences into canonical, fully cited output lines."""
    allowed = {f"S{index}": chunk for index, chunk in enumerate(chunks, start=1)}
    citation_to_source: dict[tuple[str, int], str] = {}
    for source_id, chunk in allowed.items():
        metadata = chunk.metadata
        file_name = str(metadata.get("file_name") or "unknown")
        page_number = int(metadata.get("page_number") or 1)
        citation_to_source[(file_name, page_number)] = source_id

    lines: list[str] = []
    seen: set[str] = set()
    for item in items:
        raw_text = str(item.get("text") or "").strip()
        if not raw_text:
            continue
        item_ids = [
            source_id
            for source_id in collect_source_ids(item.get("source_ids") or [])
            if source_id in allowed
        ]
        for sentence in split_sentences(raw_text):
            inline_ids = [
                citation_to_source[(file_name, page_number)]
                for file_name, page_number in extract_citations(sentence)
                if (file_name, page_number) in citation_to_source
            ]
            source_ids = unique_preserving_order(item_ids or inline_ids)[:4]
            clean_sentence = strip_inline_citations(sentence).strip()
            if not clean_sentence or not source_ids:
                continue
            clean_sentence = ensure_terminal_punctuation(clean_sentence)
            citations = "".join(
                format_citation(
                    str(allowed[source_id].metadata.get("file_name") or "unknown"),
                    int(allowed[source_id].metadata.get("page_number") or 1),
                )
                for source_id in source_ids
            )
            line = f"{clean_sentence} {citations}".strip()
            if line not in seen:
                seen.add(line)
                lines.append(line)
            if len(lines) >= 12:
                return lines
    return lines


def format_plain_text(
    raw: str,
    chunks: Sequence[RetrievedChunk],
) -> list[str]:
    """Accept plain text only when every kept sentence has a valid citation."""
    items = [
        {"text": sentence, "source_ids": []}
        for line in raw.splitlines()
        for sentence in split_sentences(line)
    ]
    return format_structured_items(items, chunks)


def source_payload(chunks: Sequence[RetrievedChunk]) -> list[dict[str, Any]]:
    """Build the public source list returned by the API and CLI."""
    payload: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.metadata
        file_name = str(metadata.get("file_name") or "unknown")
        page_number = int(metadata.get("page_number") or 1)
        payload.append(
            {
                "source_id": f"S{index}",
                "chunk_id": chunk.chunk_id,
                "file_name": file_name,
                "page_number": page_number,
                "source_path": str(metadata.get("source_path") or ""),
                "citation": format_citation(file_name, page_number),
                "similarity": round(chunk.semantic_similarity, 4),
                "fusion_score": round(chunk.fusion_score, 4),
                "excerpt": truncate_text(chunk.text, 700),
            }
        )
    return payload
