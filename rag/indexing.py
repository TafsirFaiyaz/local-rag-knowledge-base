"""ChromaDB persistence and idempotent ingestion."""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import chromadb
import numpy as np
from chromadb.api.shared_system_client import SharedSystemClient
from chromadb.config import Settings as ChromaSettings

from config import Settings
from .chunking import build_chunks
from .embeddings import Embedder
from .loader import (
    DocumentLoadError,
    load_document,
    scan_document_paths,
)

logger = logging.getLogger(__name__)

# Chroma 0.5.x ships an optional PostHog client that is incompatible with newer
# PostHog releases. Telemetry is disabled in the client settings below; silence
# the third-party logger so it cannot drown out application logs.
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

_ADD_BATCH_SIZE = 256


@dataclass(frozen=True, slots=True)
class FileState:
    doc_hash: str
    actual_chunks: int
    stored_chunk_count: int
    file_name: str


@dataclass(slots=True)
class IngestReport:
    scanned_files: int = 0
    indexed_files: int = 0
    skipped_files: int = 0
    deleted_files: int = 0
    chunks_added: int = 0
    chunks_deleted: int = 0
    total_chunks: int = 0
    duration_seconds: float = 0.0
    indexed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scanned_files": self.scanned_files,
            "indexed_files": self.indexed_files,
            "skipped_files": self.skipped_files,
            "deleted_files": self.deleted_files,
            "chunks_added": self.chunks_added,
            "chunks_deleted": self.chunks_deleted,
            "total_chunks": self.total_chunks,
            "duration_seconds": round(self.duration_seconds, 3),
            "indexed": self.indexed,
            "skipped": self.skipped,
            "deleted": self.deleted,
            "errors": self.errors,
        }


@dataclass(frozen=True, slots=True)
class SemanticHit:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    similarity: float
    distance: float


class IndexManager:
    """Owns the Chroma collection and performs hash-aware synchronization."""

    def __init__(self, settings: Settings, embedder: Embedder) -> None:
        self.settings = settings
        self.embedder = embedder
        self.settings.ensure_directories()
        self._lock = threading.RLock()
        self._generation = 0
        self._last_sync_at: str | None = None
        self._client = chromadb.PersistentClient(
            path=str(settings.persist_dir),
            settings=ChromaSettings(
                anonymized_telemetry=settings.chroma_anonymized_telemetry,
            ),
        )
        self._collection = self._open_collection()

    def _open_collection(self):
        return self._client.get_or_create_collection(
            name=self.settings.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": self.settings.embedding_model,
                "description": "Local RAG knowledge base",
            },
        )

    @property
    def collection(self):
        return self._collection

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def last_sync_at(self) -> str | None:
        return self._last_sync_at

    def count(self) -> int:
        with self._lock:
            return int(self._collection.count())

    def reset(self) -> None:
        """Delete all indexed chunks and recreate the collection."""
        with self._lock:
            try:
                self._client.delete_collection(self.settings.collection_name)
            except Exception:
                logger.warning("Collection did not exist during reset", exc_info=True)
            self._collection = self._open_collection()
            self._generation += 1

    def close(self) -> None:
        """Release Chroma file handles.

        Windows keeps persisted HNSW files locked until the Chroma system is
        stopped, which prevents temporary index directories from being removed.
        This method is idempotent.
        """
        with self._lock:
            client = getattr(self, "_client", None)
            if client is None:
                return
            system = getattr(client, "_system", None)
            identifier = getattr(client, "_identifier", None)
            if system is not None:
                try:
                    system.stop()
                except Exception:
                    logger.warning(
                        "Failed to stop Chroma system cleanly", exc_info=True
                    )
            if identifier is not None:
                SharedSystemClient._identifier_to_system.pop(identifier, None)
            self._client = None

    def _fetch_file_states(self) -> dict[str, FileState]:
        result = self._collection.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []
        aggregated: dict[str, dict[str, Any]] = {}

        for metadata in metadatas:
            if not metadata:
                continue
            source_path = str(metadata.get("source_path") or "")
            if not source_path:
                continue
            entry = aggregated.setdefault(
                source_path,
                {
                    "doc_hash": str(metadata.get("doc_hash") or ""),
                    "file_name": str(metadata.get("file_name") or ""),
                    "actual_chunks": 0,
                    "stored_chunk_count": int(
                        metadata.get("doc_chunk_count") or 0
                    ),
                },
            )
            entry["actual_chunks"] = int(entry["actual_chunks"]) + 1

        return {
            source_path: FileState(
                doc_hash=str(entry["doc_hash"]),
                actual_chunks=int(entry["actual_chunks"]),
                stored_chunk_count=int(entry["stored_chunk_count"]),
                file_name=str(entry["file_name"]),
            )
            for source_path, entry in aggregated.items()
        }

    def _delete_source(self, source_path: str) -> int:
        state = self._fetch_file_states().get(source_path)
        deleted = state.actual_chunks if state else 0
        if deleted:
            self._collection.delete(where={"source_path": source_path})
        return deleted

    def _add_chunks(self, chunks, embeddings: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding counts do not match")

        for start in range(0, len(chunks), _ADD_BATCH_SIZE):
            batch_chunks = chunks[start : start + _ADD_BATCH_SIZE]
            batch_embeddings = embeddings[start : start + _ADD_BATCH_SIZE]
            self._collection.add(
                ids=[chunk.chunk_id for chunk in batch_chunks],
                documents=[chunk.text for chunk in batch_chunks],
                metadatas=[chunk.metadata for chunk in batch_chunks],
                embeddings=[list(vector) for vector in batch_embeddings],
            )

    def sync(
        self,
        *,
        force: bool = False,
        docs_dir: Path | None = None,
    ) -> IngestReport:
        """Synchronize the index with the docs directory.

        - Unchanged content hashes are skipped.
        - Modified files are re-embedded and their old chunks are replaced.
        - Removed files have their chunks deleted.
        - Partial writes are detected via per-document chunk counts.
        """
        report = IngestReport()
        started = time.perf_counter()
        docs_root = (docs_dir or self.settings.docs_dir).resolve()
        docs_root.mkdir(parents=True, exist_ok=True)

        with self._lock:
            paths = scan_document_paths(docs_root)
            report.scanned_files = len(paths)
            states = self._fetch_file_states()
            present: set[str] = set()

            for path in paths:
                try:
                    relative_path = path.relative_to(docs_root).as_posix()
                except ValueError:
                    relative_path = path.name
                present.add(relative_path)

                try:
                    document = load_document(path, docs_root)
                    state = states.get(relative_path)
                    is_current = bool(
                        state
                        and state.doc_hash == document.sha256
                        and state.actual_chunks == state.stored_chunk_count
                        and state.actual_chunks > 0
                    )

                    if is_current and not force:
                        report.skipped_files += 1
                        report.skipped.append(relative_path)
                        continue

                    chunks = build_chunks(
                        document,
                        chunk_size=self.settings.chunk_size,
                        chunk_overlap=self.settings.chunk_overlap,
                    )
                    if not chunks:
                        raise DocumentLoadError(
                            f"{relative_path}: chunking produced no text"
                        )

                    # Embed first so a model failure leaves the old index intact.
                    vectors = self.embedder.embed_documents(
                        [chunk.text for chunk in chunks]
                    )
                    report.chunks_deleted += self._delete_source(relative_path)
                    self._add_chunks(chunks, vectors)

                    report.indexed_files += 1
                    report.chunks_added += len(chunks)
                    report.indexed.append(relative_path)
                    logger.info(
                        "Indexed %s (%d chunks)", relative_path, len(chunks)
                    )
                except Exception as exc:
                    logger.exception("Failed to index %s", relative_path)
                    report.errors.append(
                        {"file": relative_path, "error": str(exc)}
                    )

            for stale_path in sorted(set(states) - present):
                try:
                    report.chunks_deleted += self._delete_source(stale_path)
                    report.deleted_files += 1
                    report.deleted.append(stale_path)
                    logger.info("Removed stale document %s", stale_path)
                except Exception as exc:
                    logger.exception("Failed to delete %s", stale_path)
                    report.errors.append(
                        {"file": stale_path, "error": str(exc)}
                    )

            if report.indexed_files or report.deleted_files:
                self._generation += 1
            self._last_sync_at = datetime.now(timezone.utc).isoformat()
            report.total_chunks = int(self._collection.count())
            report.duration_seconds = time.perf_counter() - started
            return report

    def semantic_search(
        self,
        query_embedding: Sequence[float],
        n_results: int,
    ) -> list[SemanticHit]:
        with self._lock:
            count = int(self._collection.count())
            if count == 0 or n_results < 1:
                return []
            limit = min(int(n_results), count)
            result = self._collection.query(
                query_embeddings=[[float(value) for value in query_embedding]],
                n_results=limit,
                include=["documents", "metadatas", "distances"],
            )

        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits: list[SemanticHit] = []
        for chunk_id, text, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            numeric_distance = float(distance)
            hits.append(
                SemanticHit(
                    chunk_id=str(chunk_id),
                    text=str(text or ""),
                    metadata=dict(metadata or {}),
                    similarity=1.0 - numeric_distance,
                    distance=numeric_distance,
                )
            )
        return hits

    def all_chunks(self) -> list[tuple[str, str, dict[str, Any]]]:
        with self._lock:
            result = self._collection.get(include=["documents", "metadatas"])

        ids = result.get("ids") or []
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        records: list[tuple[str, str, dict[str, Any]]] = []
        for chunk_id, text, metadata in zip(ids, documents, metadatas):
            if text:
                records.append(
                    (str(chunk_id), str(text), dict(metadata or {}))
                )
        records.sort(key=lambda item: item[0])
        return records

    def embeddings_for(self, chunk_ids: Sequence[str]) -> dict[str, np.ndarray]:
        ids = [chunk_id for chunk_id in chunk_ids if chunk_id]
        if not ids:
            return {}
        with self._lock:
            result = self._collection.get(ids=ids, include=["embeddings"])
        raw_embeddings = result.get("embeddings")
        if raw_embeddings is None:
            return {}
        return {
            str(chunk_id): np.asarray(vector, dtype=np.float32)
            for chunk_id, vector in zip(result.get("ids") or [], raw_embeddings)
        }

    def chunks_by_ids(
        self, chunk_ids: Sequence[str]
    ) -> dict[str, tuple[str, dict[str, Any]]]:
        ids = [chunk_id for chunk_id in chunk_ids if chunk_id]
        if not ids:
            return {}
        with self._lock:
            result = self._collection.get(
                ids=ids, include=["documents", "metadatas"]
            )
        return {
            str(chunk_id): (str(text or ""), dict(metadata or {}))
            for chunk_id, text, metadata in zip(
                result.get("ids") or [],
                result.get("documents") or [],
                result.get("metadatas") or [],
            )
        }

    def delete_source(self, source_path: str) -> int:
        with self._lock:
            deleted = self._delete_source(source_path)
            if deleted:
                self._generation += 1
            return deleted

    def stats(self) -> dict[str, Any]:
        with self._lock:
            result = self._collection.get(include=["metadatas"])
            total_chunks = int(self._collection.count())

        metadatas = result.get("metadatas") or []
        documents: dict[str, dict[str, Any]] = {}
        for metadata in metadatas:
            if not metadata:
                continue
            source_path = str(metadata.get("source_path") or "")
            if not source_path:
                continue
            entry = documents.setdefault(
                source_path,
                {
                    "source_path": source_path,
                    "file_name": str(metadata.get("file_name") or source_path),
                    "file_type": str(metadata.get("file_type") or ""),
                    "doc_hash": str(metadata.get("doc_hash") or ""),
                    "chunks": 0,
                    "pages": set(),
                    "last_indexed": "",
                },
            )
            entry["chunks"] = int(entry["chunks"]) + 1
            entry["pages"].add(int(metadata.get("page_number") or 1))
            ingested_at = str(metadata.get("ingested_at") or "")
            if ingested_at > str(entry["last_indexed"]):
                entry["last_indexed"] = ingested_at

        document_list = []
        for entry in documents.values():
            entry["pages"] = len(entry["pages"])
            document_list.append(entry)
        document_list.sort(key=lambda item: item["source_path"].lower())

        return {
            "collection": self.settings.collection_name,
            "embedding_model": self.settings.embedding_model,
            "documents": len(document_list),
            "chunks": total_chunks,
            "last_sync_at": self._last_sync_at,
            "documents_detail": document_list,
        }


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()
