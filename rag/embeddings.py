"""Local embedding models with a small, testable interface."""

from __future__ import annotations

import threading
from typing import Protocol, Sequence

import numpy as np


class Embedder(Protocol):
    """Protocol implemented by the real model and by test doubles."""

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """BAAI/bge-small-en-v1.5 running locally through sentence-transformers.

    The model is loaded lazily so commands such as ``--help`` and index stats
    never pay the model-loading cost. Vectors are L2-normalized, making cosine
    similarity equal to a dot product in the vector store.
    """

    QUERY_INSTRUCTION = (
        "Represent this sentence for searching relevant passages: "
    )

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._dimension: int | None = None
        self._model_lock = threading.Lock()
        self._encode_lock = threading.Lock()

    def _ensure_model(self):
        with self._model_lock:
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer
                except ImportError as exc:  # pragma: no cover - install guard
                    raise RuntimeError(
                        "sentence-transformers is not installed. "
                        "Run: pip install -r requirements.txt"
                    ) from exc

                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                )
                self._dimension = int(
                    self._model.get_sentence_embedding_dimension()
                )
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._ensure_model()
        assert self._dimension is not None
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        values = [text for text in texts]
        if not values:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in values):
            raise ValueError("Embedding inputs must be non-empty strings")

        model = self._ensure_model()
        with self._encode_lock:
            vectors = model.encode(
                values,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        return matrix.tolist()

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Query text must not be empty")
        return self.embed_documents([f"{self.QUERY_INSTRUCTION}{text.strip()}"])[0]
