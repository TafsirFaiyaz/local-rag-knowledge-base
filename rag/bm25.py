"""In-memory BM25 keyword index used by the hybrid retriever."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from rank_bm25 import BM25Okapi

from .text_utils import tokenize


@dataclass(frozen=True, slots=True)
class BM25Hit:
    chunk_id: str
    score: float
    rank: int


class BM25Index:
    """BM25Okapi over the indexed chunks, rebuilt when the vector store changes."""

    def __init__(self, records: Sequence[tuple[str, str]]) -> None:
        self._ids: list[str] = []
        corpus: list[list[str]] = []

        for chunk_id, text in records:
            tokens = tokenize(text)
            if not tokens:
                continue
            self._ids.append(chunk_id)
            corpus.append(tokens)

        self._bm25: BM25Okapi | None = None
        if corpus:
            self._bm25 = BM25Okapi(corpus, k1=1.5, b=0.75)

    def __len__(self) -> int:
        return len(self._ids)

    def search(self, query: str, k: int) -> list[BM25Hit]:
        if self._bm25 is None or k < 1:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            zip(self._ids, scores),
            key=lambda item: (-float(item[1]), item[0]),
        )

        hits: list[BM25Hit] = []
        for chunk_id, score in ranked:
            numeric_score = float(score)
            if numeric_score <= 0.0:
                continue
            hits.append(
                BM25Hit(
                    chunk_id=chunk_id,
                    score=numeric_score,
                    rank=len(hits),
                )
            )
            if len(hits) >= k:
                break
        return hits
