"""Shared pytest fixtures for the local RAG test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.indexing import IndexManager  # noqa: E402
from tests.support import FakeEmbedder, make_settings  # noqa: E402


@pytest.fixture()
def env(tmp_path: Path):
    settings = make_settings(tmp_path)
    embedder = FakeEmbedder()
    index = IndexManager(settings, embedder)
    try:
        yield settings, embedder, index
    finally:
        index.close()
