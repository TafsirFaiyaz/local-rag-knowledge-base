"""Ingestion, idempotency, and PDF page-metadata tests."""

from __future__ import annotations

import shutil
from pathlib import Path

from query_engine import RAGEngine
from rag.indexing import IndexManager
from rag.loader import load_document
from rag.text_utils import citation_contract_ok
from tests.support import FakeEmbedder, make_settings, write_pdf

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_ingestion_idempotent_and_reindex(env):
    settings, embedder, index = env
    doc = settings.docs_dir / "policy.md"
    doc.write_text(
        "# Policy\n\nAudit logs are retained for 365 days in write-once storage.\n",
        encoding="utf-8",
    )

    r1 = index.sync()
    assert r1.indexed_files == 1
    assert r1.skipped_files == 0
    assert r1.total_chunks >= 1

    r2 = index.sync()
    assert r2.indexed_files == 0
    assert r2.skipped_files == 1
    assert r2.chunks_added == 0
    assert r2.chunks_deleted == 0

    doc.write_text(
        "# Policy\n\nAudit logs are retained for 730 days in write-once storage.\n",
        encoding="utf-8",
    )
    r3 = index.sync()
    assert r3.indexed_files == 1
    assert r3.chunks_deleted >= 1
    assert r3.chunks_added >= 1

    doc.unlink()
    r4 = index.sync()
    assert r4.deleted_files == 1
    assert r4.total_chunks == 0


def test_pdf_page_metadata_preserved(tmp_path: Path):
    settings = make_settings(tmp_path)
    pdf = settings.docs_dir / "sample.pdf"
    write_pdf(
        pdf,
        [
            "Chunking uses 512 tokens.",
            "Audit logs retained for 365 days.",
        ],
    )
    doc = load_document(pdf, settings.docs_dir)
    assert len(doc.pages) == 2
    assert doc.pages[0].page_number == 1
    assert doc.pages[1].page_number == 2
    assert "512 tokens" in doc.pages[0].text

    embedder = FakeEmbedder()
    index = IndexManager(settings, embedder)
    report = index.sync()
    assert report.errors == []
    stats = index.stats()
    assert stats["chunks"] >= 2


def test_multipage_pdf_fixture_page_citations(tmp_path: Path):
    settings = make_settings(tmp_path)
    fixture = FIXTURES / "multipage_policy.pdf"
    assert fixture.is_file(), f"missing PDF fixture: {fixture}"

    target = settings.docs_dir / fixture.name
    shutil.copyfile(fixture, target)

    doc = load_document(target, settings.docs_dir)
    assert [page.page_number for page in doc.pages] == [1, 2]
    assert "512 tokens" in doc.pages[0].text
    assert "365 days" in doc.pages[1].text

    embedder = FakeEmbedder()
    index = IndexManager(settings, embedder)
    report = index.sync()
    assert report.errors == []

    engine = RAGEngine(
        settings, embedder=embedder, index=index, enable_llm=False
    )
    answer = engine.answer("How long are audit logs retained?")
    assert not answer.insufficient
    assert citation_contract_ok(answer.answer)
    assert "[multipage_policy.pdf, p. 2]" in answer.answer
