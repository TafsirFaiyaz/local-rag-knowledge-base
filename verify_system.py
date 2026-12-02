"""End-to-end smoke test for the local RAG system.

Runs against the real sample docs, real embedding model, and local ChromaDB.
Uses LLM_PROVIDER=none so Ollama is not required.

Usage:
    .venv\Scripts\python.exe verify_system.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

# Force extractive mode for a deterministic, no-Ollama verification.
os.environ.setdefault("LLM_PROVIDER", "none")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import get_settings  # noqa: E402
from rag.embeddings import SentenceTransformerEmbedder  # noqa: E402
from rag.indexing import IndexManager  # noqa: E402
from query_engine import INSUFFICIENT_EVIDENCE, RAGEngine  # noqa: E402


def main() -> int:
    settings = get_settings()
    docs_dir = settings.docs_dir
    if not docs_dir.exists() or not any(docs_dir.iterdir()):
        print(f"FAIL: docs directory is empty: {docs_dir}")
        return 1

    with tempfile.TemporaryDirectory(prefix="rag_verify_") as temp_dir:
        verify_settings = replace(
            settings,
            persist_dir=Path(temp_dir),
            collection_name="verify_system",
        )
        embedder = SentenceTransformerEmbedder(
            verify_settings.embedding_model,
            device=verify_settings.embedding_device,
            batch_size=verify_settings.embedding_batch_size,
        )
        index = IndexManager(verify_settings, embedder)

        try:
            print("== Ingestion ==")
            report = index.sync()
            print(report.to_dict())
            if report.errors:
                print("FAIL: ingestion errors")
                return 1
            if report.indexed_files < 1:
                print("FAIL: no files indexed")
                return 1

            report2 = index.sync()
            if (
                report2.indexed_files != 0
                or report2.skipped_files != report.scanned_files
            ):
                print("FAIL: ingestion is not idempotent")
                print(report2.to_dict())
                return 1
            print("Idempotency OK")

            engine = RAGEngine(
                verify_settings,
                embedder=embedder,
                index=index,
                enable_llm=False,
            )

            print("\n== Cited retrieval ==")
            result = engine.answer(
                "What chunk size and overlap does the ingestion pipeline use?"
            )
            print(result.to_dict())
            if result.insufficient:
                print("FAIL: expected a grounded answer")
                return 1
            if "[rag_architecture.md, p. 1]" not in result.answer:
                print("FAIL: expected citation [rag_architecture.md, p. 1]")
                return 1

            print("\n== Threshold guardrail ==")
            refusal = engine.answer(
                "Who won the 2026 World Cup final?", min_similarity=0.99
            )
            print(refusal.to_dict())
            if refusal.answer != INSUFFICIENT_EVIDENCE:
                print("FAIL: expected insufficient-evidence refusal")
                return 1

            print("\nPASS: verify_system completed successfully")
            return 0
        finally:
            # Chroma locks persisted HNSW files on Windows until stopped.
            index.close()


if __name__ == "__main__":
    raise SystemExit(main())
