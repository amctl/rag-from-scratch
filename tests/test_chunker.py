from pathlib import Path

import pytest

from simple_rag.chunker import Document, chunk_documents, chunk_text, load_documents


def test_chunk_text_with_overlap() -> None:
    # "abcdefghij" (10 chars), chunk_size=4, overlap=1 -> step=3
    # Windows: [0:4]="abcd", [3:7]="defg", [6:10]="ghij" (stops at end of text)
    assert chunk_text("abcdefghij", chunk_size=4, overlap=1) == ["abcd", "defg", "ghij"]


def test_chunk_text_zero_overlap() -> None:
    assert chunk_text("abcdefg", chunk_size=3, overlap=0) == ["abc", "def", "g"]


def test_chunk_text_short_text_returns_single_chunk() -> None:
    assert chunk_text("short note", chunk_size=50, overlap=10) == ["short note"]


@pytest.mark.parametrize("text", ["", "   ", "\n\t\n"])
def test_chunk_text_empty_or_whitespace_returns_empty(text: str) -> None:
    assert chunk_text(text, chunk_size=50, overlap=10) == []


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (0, 0),
        (-5, 0),
        (10, -1),
        (10, 10),
        (10, 15),
    ],
)
def test_chunk_text_invalid_params_raise_value_error(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=chunk_size, overlap=overlap)


def test_load_documents_reads_supported_files_sorted(tmp_path: Path) -> None:
    (tmp_path / "b.md").write_text("second", encoding="utf-8")
    (tmp_path / "a.txt").write_text("first", encoding="utf-8")
    (tmp_path / "ignore.json").write_text("{}", encoding="utf-8")

    docs = load_documents(tmp_path)

    assert docs == [
        Document(source="a.txt", text="first"),
        Document(source="b.md", text="second"),
    ]


def test_chunk_documents_preserves_source_and_ids() -> None:
    docs = [
        Document(source="one.md", text="abcdef"),
        Document(source="two.md", text="xyz"),
    ]

    chunks = chunk_documents(docs, chunk_size=4, overlap=1)

    assert [(c.doc_source, c.chunk_id, c.text) for c in chunks] == [
        ("one.md", 0, "abcd"),
        ("one.md", 1, "def"),
        ("two.md", 0, "xyz"),
    ]
