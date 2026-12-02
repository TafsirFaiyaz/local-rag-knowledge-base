"""Sentence-boundary, token-aware chunking with stable metadata."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

import tiktoken
from llama_index.core.node_parser import SentenceSplitter

from .loader import LoadedDocument

_ENCODING: tiktoken.Encoding | None = None


def _encoding() -> tiktoken.Encoding:
    global _ENCODING
    if _ENCODING is None:
        _ENCODING = tiktoken.get_encoding("cl100k_base")
    return _ENCODING


def count_tokens(text: str) -> int:
    return len(_encoding().encode(text))


def _tokenize(text: str) -> list[int]:
    return _encoding().encode(text)


@lru_cache(maxsize=8)
def _get_splitter(chunk_size: int, chunk_overlap: int) -> SentenceSplitter:
    return SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        tokenizer=_tokenize,
    )


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]


def _document_id(relative_path: str) -> str:
    return hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:16]


def build_chunks(
    document: LoadedDocument,
    *,
    chunk_size: int,
    chunk_overlap: int,
    ingested_at: str | None = None,
) -> list[Chunk]:
    """Split a document on sentence boundaries, page by page.

    Each chunk carries the metadata required for idempotent re-indexing,
    provenance, and citations. ``chunk_id`` is deterministic for a given
    source path/page/position, which keeps Chroma IDs stable across runs.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    splitter = _get_splitter(chunk_size, chunk_overlap)
    doc_id = _document_id(document.relative_path)
    timestamp = ingested_at or datetime.now(timezone.utc).isoformat()
    chunks: list[Chunk] = []

    for page in document.pages:
        pieces = [piece.strip() for piece in splitter.split_text(page.text)]
        pieces = [piece for piece in pieces if piece]
        if not pieces and page.text.strip():
            pieces = [page.text.strip()]

        for piece in pieces:
            index = len(chunks)
            chunk_id = f"{doc_id}:p{page.page_number}:c{index}"
            metadata: dict[str, Any] = {
                "chunk_id": chunk_id,
                "chunk_index": index,
                "file_name": document.file_name,
                "page_number": int(page.page_number),
                "source_path": document.relative_path,
                "file_type": document.file_type,
                "doc_hash": document.sha256,
                "token_count": count_tokens(piece),
                "char_count": len(piece),
                "ingested_at": timestamp,
                "doc_chunk_count": 0,
            }
            chunks.append(Chunk(chunk_id=chunk_id, text=piece, metadata=metadata))

    for chunk in chunks:
        chunk.metadata["doc_chunk_count"] = len(chunks)

    return chunks
