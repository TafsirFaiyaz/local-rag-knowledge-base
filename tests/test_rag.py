"""Deterministic tests for ingestion, retrieval, citation contract, and API."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Settings  # noqa: E402
from query_engine import INSUFFICIENT_EVIDENCE, RAGEngine  # noqa: E402
from rag.chunking import build_chunks  # noqa: E402
from rag.embeddings import Embedder  # noqa: E402
from rag.indexing import IndexManager  # noqa: E402
from rag.loader import load_document  # noqa: E402
from rag.text_utils import citation_contract_ok, format_citation  # noqa: E402


class FakeEmbedder(Embedder):
    """Tiny deterministic embedder for offline tests."""

    dimension = 8

    def _vector(self, text: str) -> list[float]:
        tokens = [t.lower() for t in text.replace("\n", " ").split() if t.strip()]
        vec = [0.0] * self.dimension
        if not tokens:
            vec[0] = 1.0
            return vec
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            for i in range(self.dimension):
                vec[i] += (digest[i] / 255.0) - 0.5
        # small keyword boosts for stable semantic-like behavior
        keywords = {
            "chunk": 0,
            "size": 0,
            "512": 0,
            "overlap": 1,
            "64": 1,
            "audit": 2,
            "logs": 2,
            "retained": 2,
            "365": 2,
            "encryption": 3,
            "aes-256": 3,
        }
        lowered = text.lower()
        for kw, idx in keywords.items():
            if kw in lowered:
                vec[idx] += 2.5
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str):
        return self._vector("query: " + text)


class FakeLLM:
    provider = "fake"
    model = "fake-model"

    def __init__(self, response: str):
        self._response = response
        self.calls = 0

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        return self._response

    def health(self):
        return {"ok": True, "provider": self.provider, "model": self.model}


def make_settings(tmp_path: Path, **overrides) -> Settings:
    docs_dir = tmp_path / "docs"
    persist_dir = tmp_path / "chroma"
    docs_dir.mkdir(parents=True, exist_ok=True)
    base = dict(
        docs_dir=docs_dir,
        persist_dir=persist_dir,
        collection_name="test_collection",
        embedding_model="fake",
        embedding_device="cpu",
        embedding_batch_size=8,
        chunk_size=128,
        chunk_overlap=16,
        top_k=4,
        candidate_k=20,
        keyword_k=20,
        rrf_k=60,
        min_similarity=0.0,  # tests control relevance via fake embedder
        max_context_chars=6000,
        llm_provider="none",
        ollama_base_url="http://localhost:11434",
        ollama_model="fake",
        openai_base_url="https://api.openai.com/v1",
        openai_api_key="",
        openai_model="fake",
        llm_timeout_seconds=5.0,
        llm_temperature=0.0,
        llm_max_tokens=256,
        host="127.0.0.1",
        port=8000,
        log_level="WARNING",
        max_upload_mb=10,
        allow_extractive_fallback=True,
    )
    base.update(overrides)
    return Settings(**base)


def write_pdf(path: Path, pages: list[str]) -> None:
    """Write a minimal valid PDF with extractable text."""
    # Simple PDF with Helvetica text. Enough for pypdf extraction in tests.
    objects: list[bytes] = []
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")  # 1
    kids = " ".join(f"{3 + i * 2} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())  # 2
    font_obj_num = 3 + len(pages) * 2
    for i, text in enumerate(pages):
        page_num = 3 + i * 2
        content_num = 4 + i * 2
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode()
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_num} 0 R /Resources << /Font << /F1 {font_obj_num} 0 R >> >> >>".encode()
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{i} 0 obj\n".encode())
        buf.extend(obj)
        buf.extend(b"\nendobj\n")
    xref = len(buf)
    buf.extend(f"xref\n0 {len(objects)+1}\n".encode())
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    buf.extend(
        f"trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    path.write_bytes(bytes(buf))


@pytest.fixture()
def env(tmp_path: Path):
    settings = make_settings(tmp_path)
    embedder = FakeEmbedder()
    index = IndexManager(settings, embedder)
    return settings, embedder, index


def test_ingestion_idempotent_and_reindex(env, tmp_path: Path):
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
    write_pdf(pdf, ["Chunking uses 512 tokens.", "Audit logs retained for 365 days."])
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


def test_cited_retrieval_and_threshold(env):
    settings, embedder, index = env
    (settings.docs_dir / "rag.md").write_text(
        "The ingestion pipeline uses sentence-boundary chunking with a target size of 512 tokens and an overlap of 64 tokens.\n",
        encoding="utf-8",
    )
    index.sync()
    engine = RAGEngine(settings, embedder=embedder, index=index, enable_llm=False)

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

    bad_llm = FakeLLM('{"insufficient": false, "sentences": [{"text": "Audit logs are retained for 365 days.", "source_ids": []}]}')
    engine = RAGEngine(settings, embedder=embedder, index=index, llm_client=bad_llm, enable_llm=True)
    result = engine.answer("How long are audit logs retained?")
    # bad LLM output should fall back to extractive cited answer
    assert not result.insufficient
    assert citation_contract_ok(result.answer)
    assert "[security.md, p. 1]" in result.answer

    good_llm = FakeLLM(
        json.dumps(
            {
                "insufficient": False,
                "sentences": [
                    {
                        "text": "Audit logs are retained for 365 days in write-once storage.",
                        "source_ids": ["S1"],
                    }
                ],
            }
        )
    )
    engine2 = RAGEngine(settings, embedder=embedder, index=index, llm_client=good_llm, enable_llm=True)
    result2 = engine2.answer("How long are audit logs retained?")
    assert result2.mode == "llm"
    assert citation_contract_ok(result2.answer)
    assert result2.answer.endswith("[security.md, p. 1]")


def test_fastapi_ask_and_upload(env, tmp_path: Path):
    settings, embedder, index = env
    (settings.docs_dir / "a.md").write_text(
        "The ingestion pipeline uses sentence-boundary chunking with a target size of 512 tokens and an overlap of 64 tokens.\n",
        encoding="utf-8",
    )
    index.sync()

    from app import create_app

    app = create_app(
        settings, embedder=embedder, index=index, enable_llm=False
    )
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        resp = client.post(
            "/api/ask",
            json={"question": "What chunk size and overlap does ingestion use?", "use_llm": False},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["insufficient"] is False
        assert citation_contract_ok(data["answer"])

        upload = client.post(
            "/api/upload",
            files={"files": ("new.txt", b"Service credits require 99.9 percent availability.", "text/plain")},
        )
        assert upload.status_code == 200
        assert upload.json()["ingest"]["scanned_files"] >= 2
