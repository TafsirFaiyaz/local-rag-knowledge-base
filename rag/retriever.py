"""Hybrid dense and BM25 retrieval fused with reciprocal rank fusion."""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from config import Settings
from .bm25 import BM25Index
from .embeddings import Embedder
from .indexing import IndexManager
from .text_utils import normalize_text


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    semantic_similarity: float
    bm25_score: float
    fusion_score: float


class HybridRetriever:
    """Combine semantic and lexical candidates, then fuse their rankings.

    The BM25 index is rebuilt lazily whenever the underlying Chroma collection
    generation changes, so uploads, re-indexing, and deletions are visible
    without restarting the server.
    """

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        index: IndexManager,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.index = index
        self._bm25: BM25Index | None = None
        self._bm25_generation = -1
        self._bm25_lock = threading.RLock()

    def refresh(self) -> None:
        """Invalidate the cached BM25 index after ingestion."""
        with self._bm25_lock:
            self._bm25 = None
            self._bm25_generation = -1

    def _bm25_index(self) -> BM25Index:
        with self._bm25_lock:
            if (
                self._bm25 is None
                or self._bm25_generation != self.index.generation
            ):
                records = [
                    (chunk_id, text)
                    for chunk_id, text, _metadata in self.index.all_chunks()
                ]
                self._bm25 = BM25Index(records)
                self._bm25_generation = self.index.generation
            return self._bm25

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> list[RetrievedChunk]:
        question = question.strip()
        if len(question) < 2:
            raise ValueError("Question must contain at least two characters")
        if len(question) > 4000:
            raise ValueError("Question must be 4000 characters or fewer")

        requested_k = top_k if top_k is not None else self.settings.top_k
        if not 1 <= requested_k <= 50:
            raise ValueError("top_k must be between 1 and 50")

        threshold = (
            self.settings.min_similarity
            if min_similarity is None
            else float(min_similarity)
        )
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("min_similarity must be between 0.0 and 1.0")

        query_vector = np.asarray(
            self.embedder.embed_query(question), dtype=np.float32
        )
        query_norm = float(np.linalg.norm(query_vector))
        if query_norm > 0:
            query_vector = query_vector / query_norm

        semantic_hits = self.index.semantic_search(
            query_vector,
            max(self.settings.candidate_k, requested_k * 4),
        )
        similarity_by_id: dict[str, float] = {}
        text_by_id: dict[str, str] = {}
        metadata_by_id: dict[str, dict[str, Any]] = {}
        semantic_rank: dict[str, int] = {}

        for rank, hit in enumerate(semantic_hits):
            similarity_by_id[hit.chunk_id] = hit.similarity
            text_by_id[hit.chunk_id] = hit.text
            metadata_by_id[hit.chunk_id] = hit.metadata
            if hit.similarity >= threshold:
                semantic_rank[hit.chunk_id] = rank

        keyword_hits = self._bm25_index().search(
            question, self.settings.keyword_k
        )
        keyword_rank = {hit.chunk_id: hit.rank for hit in keyword_hits}
        keyword_score = {hit.chunk_id: hit.score for hit in keyword_hits}

        # BM25 can surface chunks outside the semantic candidate window. Compute
        # their cosine similarity so the 0.65 evidence gate applies to every hit.
        missing_similarity = [
            chunk_id
            for chunk_id in keyword_rank
            if chunk_id not in similarity_by_id
        ]
        if missing_similarity:
            for chunk_id, vector in self.index.embeddings_for(
                missing_similarity
            ).items():
                vector_norm = float(np.linalg.norm(vector))
                if vector_norm > 0:
                    similarity_by_id[chunk_id] = float(
                        np.dot(query_vector, vector / vector_norm)
                    )

        missing_chunks = [
            chunk_id
            for chunk_id in keyword_rank
            if chunk_id not in text_by_id
        ]
        if missing_chunks:
            for chunk_id, (text, metadata) in self.index.chunks_by_ids(
                missing_chunks
            ).items():
                text_by_id[chunk_id] = text
                metadata_by_id[chunk_id] = metadata

        candidates: list[RetrievedChunk] = []
        for chunk_id in set(semantic_rank) | set(keyword_rank):
            similarity = similarity_by_id.get(chunk_id)
            if similarity is None or similarity < threshold:
                continue
            text = text_by_id.get(chunk_id, "")
            metadata = metadata_by_id.get(chunk_id)
            if not text or not metadata:
                continue

            rank_semantic = semantic_rank.get(chunk_id)
            rank_keyword = keyword_rank.get(chunk_id)
            fusion_score = 0.0
            if rank_semantic is not None:
                fusion_score += 1.0 / (self.settings.rrf_k + rank_semantic)
            if rank_keyword is not None:
                fusion_score += 1.0 / (self.settings.rrf_k + rank_keyword)

            candidates.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=text,
                    metadata=metadata,
                    semantic_similarity=float(similarity),
                    bm25_score=float(keyword_score.get(chunk_id, 0.0)),
                    fusion_score=fusion_score,
                )
            )

        candidates.sort(
            key=lambda chunk: (
                -chunk.fusion_score,
                -chunk.semantic_similarity,
                chunk.chunk_id,
            )
        )

        deduped: list[RetrievedChunk] = []
        seen_text: set[str] = set()
        for chunk in candidates:
            fingerprint = hashlib.sha256(
                normalize_text(chunk.text).lower().encode("utf-8")
            ).hexdigest()
            if fingerprint in seen_text:
                continue
            seen_text.add(fingerprint)
            deduped.append(chunk)
            if len(deduped) >= requested_k:
                break
        return deduped
