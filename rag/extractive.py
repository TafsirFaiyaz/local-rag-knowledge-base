"""Deterministic extractive answer selection with canonical citations."""

from __future__ import annotations

import re
from typing import Sequence

from .retriever import RetrievedChunk
from .text_utils import (
    ensure_terminal_punctuation,
    format_citation,
    normalize_text,
    split_sentences,
    stem_token,
    strip_inline_citations,
    tokenize,
    truncate_text,
)


def build_extractive_lines(
    question: str,
    chunks: Sequence[RetrievedChunk],
) -> list[str]:
    """Select the best supporting sentences and append source citations."""
    query_tokens = [stem_token(token) for token in tokenize(question)]
    query_terms = set(query_tokens)
    query_bigrams = {
        (query_tokens[index], query_tokens[index + 1])
        for index in range(len(query_tokens) - 1)
    }
    scored: list[tuple[float, int, str, RetrievedChunk]] = []

    for chunk_rank, chunk in enumerate(chunks):
        readable_text = re.sub(
            r"(?m)^\s{0,3}#{1,6}\s+.*$", "", chunk.text
        )
        readable_text = re.sub(
            r"(?m)^\s*(?:[-*+]|\d+\.)\s+", "", readable_text
        )
        readable_text = re.sub(r"[*_`]+", "", readable_text)
        for sentence in split_sentences(readable_text):
            clean_sentence = strip_inline_citations(sentence).strip()
            if len(clean_sentence) < 40:
                continue
            sentence_tokens = [
                stem_token(token) for token in tokenize(clean_sentence)
            ]
            sentence_terms = set(sentence_tokens)
            if not sentence_terms:
                continue
            overlap = len(query_terms & sentence_terms) / max(
                1, len(query_terms)
            )
            sentence_bigrams = {
                (sentence_tokens[index], sentence_tokens[index + 1])
                for index in range(len(sentence_tokens) - 1)
            }
            phrase_overlap = len(query_bigrams & sentence_bigrams) / max(
                1, len(query_bigrams)
            )
            score = (
                0.25 * chunk.semantic_similarity
                + 0.55 * overlap
                + 0.20 * phrase_overlap
                + 0.02 / (chunk_rank + 1)
            )
            scored.append((score, chunk_rank, clean_sentence, chunk))

    selected: list[tuple[float, int, str, RetrievedChunk]] = []
    seen: set[str] = set()
    if scored:
        scored.sort(key=lambda item: (-item[0], item[1]))
        per_chunk: dict[str, int] = {}
        for candidate in scored:
            if len(selected) >= 5:
                break
            _score, _chunk_rank, sentence, chunk = candidate
            if per_chunk.get(chunk.chunk_id, 0) >= 2:
                continue
            fingerprint = normalize_text(sentence).lower()
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            per_chunk[chunk.chunk_id] = per_chunk.get(chunk.chunk_id, 0) + 1
            selected.append(candidate)

        best_score = selected[0][0]
        selected = [
            candidate
            for candidate in selected
            if candidate[0] >= best_score * 0.60
        ][:3]

    if not selected:
        for chunk in chunks[:1]:
            excerpt = truncate_text(strip_inline_citations(chunk.text), 360)
            if excerpt:
                selected.append((0.0, 0, excerpt, chunk))

    lines: list[str] = []
    for _score, _rank, sentence, chunk in selected:
        sentence = ensure_terminal_punctuation(
            truncate_text(sentence, 450)
        )
        metadata = chunk.metadata
        citation = format_citation(
            str(metadata.get("file_name") or "unknown"),
            int(metadata.get("page_number") or 1),
        )
        line = f"{sentence} {citation}".strip()
        if line not in lines:
            lines.append(line)
    return lines
