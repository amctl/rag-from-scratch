from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from simple_rag.chunker import Chunk
from simple_rag.similarity import Vector, cosine_similarity  # noqa: F401


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk paired with its cosine similarity score."""

    chunk: Chunk
    score: float


class VectorStore:
    """In-memory vector index supporting exact cosine search and JSON persistence."""

    def __init__(self) -> None:
        self._entries: list[tuple[Chunk, Vector]] = []

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, chunk: Chunk, vector: Vector) -> None:
        """Store a chunk and its embedding vector, enforcing consistent dimensions."""
        if not vector:
            raise ValueError("Embedding vector must be non-empty")
        if self._entries and len(vector) != len(self._entries[0][1]):
            expected = len(self._entries[0][1])
            raise ValueError(f"Expected {expected}-dim vector, got {len(vector)}")
        self._entries.append((chunk, list(vector)))

    def search(self, query_vector: Vector, top_k: int = 3) -> list[SearchResult]:
        """Return up to top_k chunks ranked from highest to lowest similarity."""
        # TODO(human): Implement brute-force top-K cosine search (~6-8 lines).
        # 1. Validate `top_k`: raise ValueError("top_k must be > 0") if top_k <= 0
        #    (even when the store is empty!).
        # 2. If `self._entries` is empty, return [].
        # 3. Score every `(chunk, vector)` in `self._entries` using
        #    `cosine_similarity(query_vector, vector)` and wrap in `SearchResult`.
        # 4. Sort results descending by `.score` and return the first `top_k` items.

        if (top_k <= 0):
            raise ValueError("top_k must b > 0")

        if not self._entries:
            return []

        results = []
        for chunk, vector in self._entries:
            results.append(SearchResult(chunk=chunk, score=cosine_similarity(query_vector, vector)))

        best = sorted(results, key= lambda r: r.score, reverse=True)[:top_k]
        return best


    def save(self, path: Path) -> None:
        """Persist stored chunks and vectors to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [{"chunk": asdict(chunk), "vector": vector} for chunk, vector in self._entries]
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> VectorStore:
        """Load a previously saved VectorStore from a JSON file."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        store = cls()
        for item in raw:
            store.add(Chunk(**item["chunk"]), item["vector"])
        return store
