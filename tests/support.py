"""Shared deterministic helpers for the offline test suite."""

from __future__ import annotations

import hashlib
from pathlib import Path

from config import Settings
from rag.embeddings import Embedder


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
        # Small keyword boosts for stable semantic-like behavior.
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
        for keyword, index in keywords.items():
            if keyword in lowered:
                vec[index] += 2.5
        norm = sum(value * value for value in vec) ** 0.5 or 1.0
        return [value / norm for value in vec]

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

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
        min_similarity=0.0,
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
    objects: list[bytes] = []
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")  # 1
    kids = " ".join(f"{3 + i * 2} 0 R" for i in range(len(pages)))
    objects.append(
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode()
    )  # 2
    font_obj_num = 3 + len(pages) * 2
    for i, text in enumerate(pages):
        page_num = 3 + i * 2
        content_num = 4 + i * 2
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode()
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Contents {content_num} 0 R /Resources << /Font << /F1 "
                f"{font_obj_num} 0 R >> >> >>"
            ).encode()
        )
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode()
            + stream
            + b"\nendstream"
        )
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
        (
            f"trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n"
        ).encode()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
