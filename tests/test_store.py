from pathlib import Path

import pytest

from simple_rag.chunker import Chunk
from simple_rag.store import SearchResult, VectorStore


def test_store_search_returns_top_k_sorted_descending() -> None:
    store = VectorStore()
    c_exact = Chunk(doc_source="a.md", chunk_id=0, text="exact match")
    c_diag = Chunk(doc_source="b.md", chunk_id=0, text="partial match")
    c_ortho = Chunk(doc_source="c.md", chunk_id=0, text="unrelated")

    store.add(c_ortho, [0.0, 1.0])
    store.add(c_exact, [1.0, 0.0])
    store.add(c_diag, [1.0, 1.0])

    results = store.search([2.0, 0.0], top_k=2)

    assert len(results) == 2
    assert isinstance(results[0], SearchResult)
    assert [r.chunk for r in results] == [c_exact, c_diag]
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(0.70710678)


def test_store_search_top_k_exceeds_size_returns_all() -> None:
    store = VectorStore()
    c1 = Chunk(doc_source="a.md", chunk_id=0, text="one")
    c2 = Chunk(doc_source="b.md", chunk_id=0, text="two")
    store.add(c1, [1.0, 0.0])
    store.add(c2, [0.0, 1.0])

    results = store.search([1.0, 0.0], top_k=10)

    assert [r.chunk for r in results] == [c1, c2]


def test_store_search_empty_store_returns_empty() -> None:
    store = VectorStore()
    assert store.search([1.0, 0.0], top_k=3) == []


@pytest.mark.parametrize("top_k", [0, -1, -5])
def test_store_search_invalid_top_k_raises_value_error(top_k: int) -> None:
    store = VectorStore()
    with pytest.raises(ValueError):
        store.search([1.0, 0.0], top_k=top_k)


def test_store_add_mismatched_dimensions_raises_value_error() -> None:
    store = VectorStore()
    store.add(Chunk(doc_source="a.md", chunk_id=0, text="one"), [1.0, 0.0])
    with pytest.raises(ValueError):
        store.add(Chunk(doc_source="b.md", chunk_id=0, text="two"), [1.0, 0.0, 0.0])


def test_store_save_and_load_round_trip(tmp_path: Path) -> None:
    store = VectorStore()
    c1 = Chunk(doc_source="brew.md", chunk_id=0, text="94 C water")
    c2 = Chunk(doc_source="kettle.md", chunk_id=0, text="+1 C offset")
    store.add(c1, [0.9, 0.1])
    store.add(c2, [0.1, 0.9])

    index_path = tmp_path / "nested" / "index.json"
    store.save(index_path)
    loaded = VectorStore.load(index_path)

    assert len(loaded) == 2
    results = loaded.search([1.0, 0.0], top_k=1)
    assert results[0].chunk == c1
    assert results[0].score == pytest.approx(store.search([1.0, 0.0], top_k=1)[0].score)
