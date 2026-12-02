"""Hybrid semantic + keyword retrieval with a citation-enforced answer contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from config import Settings, get_settings
from rag.bm25 import BM25Index
from rag.embeddings import Embedder, SentenceTransformerEmbedder
from rag.indexing import IndexManager
from rag.llm import LLMClient, LLMError, build_llm
from rag.text_utils import (
    citation_contract_ok,
    ensure_terminal_punctuation,
    extract_citations,
    format_citation,
    normalize_text,
    split_sentences,
    stem_token,
    strip_inline_citations,
    tokenize,
    truncate_text,
    unique_preserving_order,
)

logger = logging.getLogger(__name__)

INSUFFICIENT_EVIDENCE = "Insufficient evidence in indexed documents"

_SYSTEM_PROMPT = """You are a strict retrieval-grounded research assistant.

You will receive numbered SOURCE blocks and one QUESTION. Answer only with facts
that are explicitly stated in those sources. Never use outside knowledge.

Return ONLY a JSON object with this exact shape:
{
  "insufficient": false,
  "sentences": [
    {"text": "one factual sentence", "source_ids": ["S1"]},
    {"text": "another factual sentence", "source_ids": ["S2", "S3"]}
  ]
}

Rules:
1. Each item in "sentences" must contain exactly one self-contained sentence.
2. Every sentence must list at least one source_id from the supplied SOURCE blocks.
3. Do not write citation markers such as [file, p. 1] inside "text"; the system
   adds canonical citations from your source_ids.
4. Do not cite a source that does not directly support the sentence.
5. Do not speculate, infer beyond the text, or merge unrelated sources.
6. If the sources do not contain enough evidence to answer, return:
   {"insufficient": true, "sentences": []}
7. Prefer concise, direct answers. Do not add a preamble or conclusion.
"""


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    semantic_similarity: float
    bm25_score: float
    fusion_score: float


@dataclass(slots=True)
class RAGAnswer:
    question: str
    answer: str
    sources: list[dict[str, Any]]
    mode: str
    retrieved: int
    threshold: float
    latency_ms: float

    @property
    def insufficient(self) -> bool:
        return self.answer == INSUFFICIENT_EVIDENCE

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "insufficient": self.insufficient,
            "mode": self.mode,
            "retrieved": self.retrieved,
            "threshold": self.threshold,
            "latency_ms": round(self.latency_ms, 2),
            "sources": self.sources,
        }


def _load_json_object(raw: str) -> dict[str, Any]:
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


def _collect_source_ids(value: Any) -> list[str]:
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


def _normalize_llm_items(data: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    if bool(data.get("insufficient")):
        return True, []

    top_level_ids = _collect_source_ids(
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
            ids = _collect_source_ids(text) or top_level_ids
        elif isinstance(item, dict):
            text = str(
                item.get("text")
                or item.get("sentence")
                or item.get("claim")
                or item.get("answer")
                or ""
            )
            ids = _collect_source_ids(
                item.get("source_ids")
                or item.get("sources")
                or item.get("citations")
                or []
            )
            ids = ids or _collect_source_ids(text) or top_level_ids
        else:
            continue
        items.append({"text": text, "source_ids": ids})
    return False, items


def _format_structured_items(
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
            for source_id in _collect_source_ids(item.get("source_ids") or [])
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


def _format_plain_text(raw: str, chunks: Sequence[RetrievedChunk]) -> list[str]:
    """Accept a plain-text response only if every kept sentence has a valid citation."""
    items = [
        {"text": sentence, "source_ids": []}
        for line in raw.splitlines()
        for sentence in split_sentences(line)
    ]
    return _format_structured_items(items, chunks)


def _source_payload(chunks: Sequence[RetrievedChunk]) -> list[dict[str, Any]]:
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


class RAGEngine:
    """Hybrid retriever plus grounded, citation-enforcing answer generator."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: Embedder | None = None,
        index: IndexManager | None = None,
        llm_client: LLMClient | None = None,
        enable_llm: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self.embedder = embedder or SentenceTransformerEmbedder(
            self.settings.embedding_model,
            device=self.settings.embedding_device,
            batch_size=self.settings.embedding_batch_size,
        )
        self.index = index or IndexManager(self.settings, self.embedder)
        if not enable_llm:
            self.llm: LLMClient | None = None
        elif llm_client is not None:
            self.llm = llm_client
        else:
            self.llm = build_llm(self.settings)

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

    def _build_context(
        self, chunks: Sequence[RetrievedChunk]
    ) -> tuple[str, dict[str, RetrievedChunk]]:
        blocks: list[str] = []
        source_map: dict[str, RetrievedChunk] = {}
        total_chars = 0

        for index, chunk in enumerate(chunks, start=1):
            metadata = chunk.metadata
            text = truncate_text(chunk.text, 1800)
            block = (
                f"[SOURCE S{index}]\n"
                f"file_name: {metadata.get('file_name', 'unknown')}\n"
                f"page_number: {int(metadata.get('page_number') or 1)}\n"
                f"chunk_id: {chunk.chunk_id}\n"
                f"text:\n{text}\n"
            )
            if (
                blocks
                and total_chars + len(block) > self.settings.max_context_chars
            ):
                break
            blocks.append(block)
            source_map[f"S{index}"] = chunk
            total_chars += len(block)

        return "\n".join(blocks), source_map

    def _build_user_prompt(
        self, question: str, chunks: Sequence[RetrievedChunk]
    ) -> str:
        context, _source_map = self._build_context(chunks)
        return (
            "SOURCES (the only evidence you may use):\n\n"
            f"{context}\n\n"
            f"QUESTION:\n{question}\n\n"
            "Return the JSON object now."
        )

    def _extractive_answer(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        *,
        started: float,
        threshold: float,
    ) -> RAGAnswer:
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
                scored.append(
                    (score, chunk_rank, clean_sentence, chunk)
                )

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

        if not lines:
            return self._insufficient_answer(
                question, chunks, started=started, threshold=threshold
            )

        answer = "\n".join(lines)
        if not citation_contract_ok(answer):
            return self._insufficient_answer(
                question, chunks, started=started, threshold=threshold
            )

        return RAGAnswer(
            question=question,
            answer=answer,
            sources=_source_payload(chunks),
            mode="extractive",
            retrieved=len(chunks),
            threshold=threshold,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    def _insufficient_answer(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        *,
        started: float,
        threshold: float,
    ) -> RAGAnswer:
        return RAGAnswer(
            question=question,
            answer=INSUFFICIENT_EVIDENCE,
            sources=_source_payload(chunks) if chunks else [],
            mode="insufficient",
            retrieved=len(chunks),
            threshold=threshold,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_similarity: float | None = None,
        use_llm: bool = True,
    ) -> RAGAnswer:
        started = time.perf_counter()
        threshold = (
            self.settings.min_similarity
            if min_similarity is None
            else float(min_similarity)
        )
        chunks = self.retrieve(
            question, top_k=top_k, min_similarity=threshold
        )
        if not chunks:
            return self._insufficient_answer(
                question, [], started=started, threshold=threshold
            )

        if not use_llm or self.llm is None:
            if self.settings.allow_extractive_fallback:
                return self._extractive_answer(
                    question,
                    chunks,
                    started=started,
                    threshold=threshold,
                )
            return self._insufficient_answer(
                question, chunks, started=started, threshold=threshold
            )

        raw_response = ""
        try:
            raw_response = self.llm.generate(
                _SYSTEM_PROMPT,
                self._build_user_prompt(question, chunks),
            )
            payload = _load_json_object(raw_response)
            insufficient, items = _normalize_llm_items(payload)
            if insufficient:
                return self._insufficient_answer(
                    question, chunks, started=started, threshold=threshold
                )
            lines = _format_structured_items(items, chunks)
            if lines:
                answer = "\n".join(lines)
                if citation_contract_ok(answer):
                    return RAGAnswer(
                        question=question,
                        answer=answer,
                        sources=_source_payload(chunks),
                        mode="llm",
                        retrieved=len(chunks),
                        threshold=threshold,
                        latency_ms=(time.perf_counter() - started) * 1000.0,
                    )
                logger.warning("Structured answer failed citation validation")
        except (LLMError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("LLM generation failed: %s", exc)
        except Exception:
            logger.exception("Unexpected LLM generation error")

        # Some models follow the citation format but ignore the JSON schema.
        if raw_response:
            try:
                lines = _format_plain_text(raw_response, chunks)
                if lines:
                    answer = "\n".join(lines)
                    if citation_contract_ok(answer):
                        return RAGAnswer(
                            question=question,
                            answer=answer,
                            sources=_source_payload(chunks),
                            mode="llm_text",
                            retrieved=len(chunks),
                            threshold=threshold,
                            latency_ms=(time.perf_counter() - started) * 1000.0,
                        )
            except Exception:
                logger.exception("Failed to validate plain-text LLM response")

        if self.settings.allow_extractive_fallback:
            return self._extractive_answer(
                question,
                chunks,
                started=started,
                threshold=threshold,
            )
        return self._insufficient_answer(
            question, chunks, started=started, threshold=threshold
        )

    def health(self) -> dict[str, Any]:
        return {
            "index": self.index.stats(),
            "llm": (
                self.llm.health()
                if self.llm is not None
                else {
                    "ok": True,
                    "provider": "none",
                    "model": None,
                    "detail": "LLM disabled; cited extractive answers only",
                }
            ),
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ask cited questions against the local Chroma knowledge base."
    )
    parser.add_argument("--question", "-q", help="Question to answer")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-similarity", type=float, default=None)
    parser.add_argument("--persist-dir", type=Path, default=None)
    parser.add_argument("--collection", default=None)
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Use cited extractive answers without calling an LLM",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON")
    return parser


def _print_answer(result: RAGAnswer) -> None:
    print(result.answer)
    if result.sources:
        print("\nSources")
        for source in result.sources:
            print(
                f"  {source['source_id']} {source['citation']} "
                f"similarity={source['similarity']:.3f} "
                f"fusion={source['fusion_score']:.4f}"
            )
    print(
        f"\n[mode={result.mode} retrieved={result.retrieved} "
        f"threshold={result.threshold:.2f} latency={result.latency_ms:.0f}ms]"
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    settings = get_settings()
    updates: dict[str, Any] = {}
    if args.persist_dir is not None:
        updates["persist_dir"] = args.persist_dir.expanduser().resolve()
    if args.collection:
        updates["collection_name"] = args.collection
    if args.no_llm:
        updates["llm_provider"] = "none"
    if updates:
        settings = replace(settings, **updates)

    engine = RAGEngine(settings)
    top_k = args.top_k
    min_similarity = args.min_similarity

    if args.question:
        result = engine.answer(
            args.question,
            top_k=top_k,
            min_similarity=min_similarity,
            use_llm=not args.no_llm,
        )
        if args.json:
            print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        else:
            _print_answer(result)
        return 0

    print("Local RAG query engine. Type a question, or 'exit' to quit.")
    if engine.llm is None:
        print("LLM backend disabled: answers are cited extractive excerpts.")
    while True:
        try:
            question = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        try:
            result = engine.answer(
                question,
                top_k=top_k,
                min_similarity=min_similarity,
                use_llm=not args.no_llm,
            )
            _print_answer(result)
        except ValueError as exc:
            print(f"Error: {exc}")
        except Exception:
            logger.exception("Query failed")
            print("Query failed; see logs for details.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
