from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from simple_rag.chunker import chunk_documents, load_documents
from simple_rag.llm import ChatMessage, LlamaClient  # noqa: F401
from simple_rag.store import SearchResult, VectorStore

SYSTEM_PROMPT = (
    "You are a concise assistant. Answer the question using ONLY the provided context. "
    "Cite sources inline using [doc_source#chunk_id]. "
    "If the context does not contain enough information, say you do not know."
)

NO_CONTEXT_ANSWER = "I do not know — no indexed context is available to answer that question."


@dataclass(frozen=True)
class RAGAnswer:
    """Generated answer paired with the retrieved chunks that grounded it."""

    answer: str
    sources: list[SearchResult]


def build_index(
    corpus_dir: Path,
    client: LlamaClient,
    chunk_size: int = 300,
    overlap: int = 50,
) -> VectorStore:
    """Load, chunk, embed, and index every supported document in corpus_dir."""
    docs = load_documents(corpus_dir)
    chunks = chunk_documents(docs, chunk_size=chunk_size, overlap=overlap)

    store = VectorStore()
    if not chunks:
        return store

    vectors = client.embed_texts([chunk.text for chunk in chunks])
    for chunk, vector in zip(chunks, vectors, strict=True):
        store.add(chunk, vector)
    return store


def format_context(results: list[SearchResult]) -> str:
    """Format retrieved chunks with source labels for prompt injection."""
    blocks = [
        f"[{r.chunk.doc_source}#{r.chunk.chunk_id}] (score={r.score:.3f})\n{r.chunk.text}"
        for r in results
    ]
    return "\n\n".join(blocks)


def ask(
    question: str,
    store: VectorStore,
    client: LlamaClient,
    top_k: int = 3,
    temperature: float = 0.2,
) -> RAGAnswer:
    """Retrieve relevant chunks and generate a grounded answer."""
    # TODO(human): Implement the Retrieve -> Augment -> Generate pipeline (~10 lines).
    # 1. If `not question.strip()`, raise ValueError("question must be non-empty").
    # 2. Embed `question` with `client.embed_text(question)` and search `store` for `top_k`.
    # 3. If `results` is empty, return `RAGAnswer(answer=NO_CONTEXT_ANSWER, sources=[])`
    #    without calling `client.chat(...)`.
    # 4. Format `context = format_context(results)`, build `[system, user]` `ChatMessage`s
    #    using `SYSTEM_PROMPT` and `f"Context:\n{context}\n\nQuestion: {question}"`,
    #    call `client.chat(messages, temperature=temperature)`, and return `RAGAnswer`.

    if not question.strip():
        raise ValueError("question must be non-empty")
    
    vector = client.embed_text(question)
    results = store.search(vector, top_k)

    if not results:
        return RAGAnswer(answer=NO_CONTEXT_ANSWER, sources=[])

    context = format_context(results)
    messages = [
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=f"Context:\n{context}\n\nQuestion: {question}")
            ]

    answer = client.chat(messages, temperature=temperature)
    return RAGAnswer(answer=answer, sources=results)
