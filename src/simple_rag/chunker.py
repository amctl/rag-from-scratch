from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".md", ".txt"}


@dataclass(frozen=True)
class Document:
    """A raw text document loaded from disk."""

    source: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """A slice of a Document ready to be embedded and indexed."""

    doc_source: str
    chunk_id: int
    text: str


def load_documents(directory: Path) -> list[Document]:
    """Load all supported text/markdown files from a directory in sorted order."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {directory}")

    paths = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    return [Document(source=p.name, text=p.read_text(encoding="utf-8")) for p in paths]


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """Split text into overlapping character windows.

    Args:
        text: Raw document string.
        chunk_size: Maximum characters per chunk (must be > 0).
        overlap: Characters shared between adjacent chunks (0 <= overlap < chunk_size).

    Returns:
        Ordered list of text chunks, or [] if text is empty/whitespace-only.
    """
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be > 0 and 0 <= overlap < chunk_size")
    if not text.strip():
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start += step
    return chunks


def chunk_documents(
    docs: list[Document],
    chunk_size: int = 300,
    overlap: int = 50,
) -> list[Chunk]:
    """Split every document into numbered Chunk records."""
    chunks: list[Chunk] = []
    for doc in docs:
        pieces = chunk_text(doc.text, chunk_size=chunk_size, overlap=overlap)
        for idx, piece in enumerate(pieces):
            chunks.append(Chunk(doc_source=doc.source, chunk_id=idx, text=piece))
    return chunks
