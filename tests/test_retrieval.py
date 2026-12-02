"""Hybrid retrieval, threshold, and citation-contract tests."""

from __future__ import annotations

import json

from query_engine import INSUFFICIENT_EVIDENCE, RAGEngine
from rag.bm25 import BM25Index
from rag.text_utils import citation_contract_ok
from tests.support import FakeLLM


def test_bm25_empty_corpus_returns_no_hits():
    index = BM25Index([])
    assert len(index) == 0
    assert index.search("anything at all", 5) == []


def test_bm25_skips_blank_records():
    index = BM25Index(
        [
            ("chunk-1", "   "),
            ("chunk-2", "audit logs are retained"),
            ("chunk-3", "service credits require availability"),
            ("chunk-4", "password rotation happens every 90 days"),
        ]
    )
    assert len(index) == 3
    hits = index.search("audit logs", 5)
    assert [hit.chunk_id for hit in hits] == ["chunk-2"]


def test_cited_retrieval_and_threshold(env):
    settings, embedder, index = env
    (settings.docs_dir / "rag.md").write_text(
        "The ingestion pipeline uses sentence-boundary chunking with a target "
        "size of 512 tokens and an overlap of 64 tokens.\n",
        encoding="utf-8",
    )
    index.sync()
    engine = RAGEngine(
        settings, embedder=embedder, index=index, enable_llm=False
    )

    answer = engine.answer("What chunk size and overlap does ingestion use?")
    assert not answer.insufficient
    assert citation_contract_ok(answer.answer)
    assert "[rag.md, p. 1]" in answer.answer
    assert "512" in answer.answer

    refusal = engine.answer(
        "Who won the 2026 World Cup final?", min_similarity=0.99
    )
    assert refusal.answer == INSUFFICIENT_EVIDENCE
    assert refusal.insufficient


def test_llm_citation_enforcement(env):
    settings, embedder, index = env
    (settings.docs_dir / "security.md").write_text(
        "Audit logs are retained for 365 days in write-once storage.\n",
        encoding="utf-8",
    )
    index.sync()

    bad_llm = FakeLLM(
        '{"insufficient": false, "sentences": [{"text": '
        '"Audit logs are retained for 365 days.", "source_ids": []}]}'
    )
    engine = RAGEngine(
        settings,
        embedder=embedder,
        index=index,
        llm_client=bad_llm,
        enable_llm=True,
    )
    result = engine.answer("How long are audit logs retained?")
    # A bad LLM output should fall back to an extractive cited answer.
    assert not result.insufficient
    assert citation_contract_ok(result.answer)
    assert "[security.md, p. 1]" in result.answer

    good_llm = FakeLLM(
        json.dumps(
            {
                "insufficient": False,
                "sentences": [
                    {
                        "text": (
                            "Audit logs are retained for 365 days in "
                            "write-once storage."
                        ),
                        "source_ids": ["S1"],
                    }
                ],
            }
        )
    )
    engine2 = RAGEngine(
        settings,
        embedder=embedder,
        index=index,
        llm_client=good_llm,
        enable_llm=True,
    )
    result2 = engine2.answer("How long are audit logs retained?")
    assert result2.mode == "llm"
    assert citation_contract_ok(result2.answer)
    assert result2.answer.endswith("[security.md, p. 1]")


def test_empty_corpus_and_bm25_hot_reload(env):
    settings, embedder, index = env
    engine = RAGEngine(
        settings, embedder=embedder, index=index, enable_llm=False
    )

    # A brand-new index must not crash BM25 initialization.
    assert engine.retrieve("anything at all") == []

    doc = settings.docs_dir / "aurora.md"
    doc.write_text(
        "The Aurora deployment codename is Northstar. "
        "Audit logs are retained for 365 days.\n",
        encoding="utf-8",
    )
    report = index.sync()
    assert report.indexed_files == 1

    # No restart or explicit refresh: the generation check must rebuild BM25.
    hits = engine.retrieve(
        "Aurora deployment codename Northstar audit logs retained"
    )
    assert any(
        hit.metadata.get("file_name") == "aurora.md" for hit in hits
    )

    doc.unlink()
    report = index.sync()
    assert report.deleted_files == 1

    assert engine.retrieve("Aurora deployment codename Northstar") == []
