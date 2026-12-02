"""Hybrid retrieval with a citation-enforced answer contract and CLI."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

from config import Settings, get_settings
from rag.citations import (
    format_plain_text,
    format_structured_items,
    normalize_llm_items,
    parse_json_object,
    source_payload,
)
from rag.embeddings import Embedder, SentenceTransformerEmbedder
from rag.extractive import build_extractive_lines
from rag.indexing import IndexManager
from rag.llm import LLMClient, LLMError, build_llm
from rag.retriever import HybridRetriever, RetrievedChunk
from rag.text_utils import citation_contract_ok, truncate_text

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


class RAGEngine:
    """Retriever plus grounded, citation-enforcing answer generation."""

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

        self.retriever = HybridRetriever(
            self.settings, self.embedder, self.index
        )

    def refresh(self) -> None:
        """Invalidate the cached lexical index after ingestion."""
        self.retriever.refresh()

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> list[RetrievedChunk]:
        return self.retriever.retrieve(
            question,
            top_k=top_k,
            min_similarity=min_similarity,
        )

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
        lines = build_extractive_lines(question, chunks)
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
            sources=source_payload(chunks),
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
            sources=source_payload(chunks) if chunks else [],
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
            payload = parse_json_object(raw_response)
            insufficient, items = normalize_llm_items(payload)
            if insufficient:
                return self._insufficient_answer(
                    question, chunks, started=started, threshold=threshold
                )
            lines = format_structured_items(items, chunks)
            if lines:
                answer = "\n".join(lines)
                if citation_contract_ok(answer):
                    return RAGAnswer(
                        question=question,
                        answer=answer,
                        sources=source_payload(chunks),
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
                lines = format_plain_text(raw_response, chunks)
                if lines:
                    answer = "\n".join(lines)
                    if citation_contract_ok(answer):
                        return RAGAnswer(
                            question=question,
                            answer=answer,
                            sources=source_payload(chunks),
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
