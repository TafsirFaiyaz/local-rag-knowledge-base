"""CLI for idempotent ingestion of PDF, Markdown, and TXT documents."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from config import Settings, get_settings
from rag.embeddings import SentenceTransformerEmbedder
from rag.indexing import IndexManager


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively ingest PDF, Markdown, and TXT files into ChromaDB. "
            "Unchanged files are skipped; modified files are re-indexed; "
            "deleted files are removed from the index."
        )
    )
    parser.add_argument("--docs-dir", type=Path, default=None)
    parser.add_argument("--persist-dir", type=Path, default=None)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--chunk-overlap", type=int, default=None)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-embed every file even when its hash is unchanged",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete the collection before ingesting",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable debug logging"
    )
    return parser


def _resolve(path: Path) -> Path:
    return path.expanduser().resolve()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    updates: dict[str, Any] = {}
    if args.docs_dir is not None:
        updates["docs_dir"] = _resolve(args.docs_dir)
    if args.persist_dir is not None:
        updates["persist_dir"] = _resolve(args.persist_dir)
    if args.collection:
        updates["collection_name"] = args.collection
    if args.embedding_model:
        updates["embedding_model"] = args.embedding_model
    if args.device:
        updates["embedding_device"] = args.device
    if args.batch_size is not None:
        updates["embedding_batch_size"] = args.batch_size
    if args.chunk_size is not None:
        updates["chunk_size"] = args.chunk_size
    if args.chunk_overlap is not None:
        updates["chunk_overlap"] = args.chunk_overlap

    settings: Settings = replace(get_settings(), **updates)
    settings.ensure_directories()

    if not args.json:
        print(f"Documents: {settings.docs_dir}")
        print(f"Chroma:    {settings.persist_dir}")
        print(f"Embedding: {settings.embedding_model} ({settings.embedding_device})")

    embedder = SentenceTransformerEmbedder(
        settings.embedding_model,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
    )
    index = IndexManager(settings, embedder)

    if args.reset:
        if not args.json:
            print("Resetting collection...")
        index.reset()

    report = index.sync(force=args.force)
    payload = {
        **report.to_dict(),
        "docs_dir": str(settings.docs_dir),
        "persist_dir": str(settings.persist_dir),
        "collection": settings.collection_name,
        "embedding_model": settings.embedding_model,
    }

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        if report.scanned_files == 0:
            print(
                f"No supported documents found in {settings.docs_dir}. "
                "Add PDF, Markdown, or TXT files and run again."
            )
        print(
            f"Indexed {report.indexed_files} file(s), "
            f"skipped {report.skipped_files}, "
            f"removed {report.deleted_files}, "
            f"errors {len(report.errors)}."
        )
        print(
            f"Chunks: +{report.chunks_added} / -{report.chunks_deleted} "
            f"-> {report.total_chunks} total."
        )
        print(f"Duration: {report.duration_seconds:.2f}s")
        for error in report.errors:
            print(
                f"ERROR {error['file']}: {error['error']}",
                file=sys.stderr,
            )

    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
