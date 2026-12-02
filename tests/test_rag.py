import json
from pathlib import Path

import httpx
import pytest

from simple_rag.chunker import Chunk
from simple_rag.llm import LlamaClient
from simple_rag.rag import NO_CONTEXT_ANSWER, RAGAnswer, ask, build_index, format_context
from simple_rag.store import SearchResult, VectorStore


def make_client(handler) -> LlamaClient:
    """Create a LlamaClient backed by an in-memory httpx.MockTransport."""
    return LlamaClient(
        base_url="http://llm.local:8080",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_build_index_loads_chunks_and_embeds_batch(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("V60 water temperature is 94 C.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Kettle offset is +1 C.", encoding="utf-8")

    embed_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal embed_calls
        embed_calls += 1
        body = json.loads(request.content)
        texts = body["input"]
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": idx, "embedding": [float(idx + 1), 0.0]} for idx in range(len(texts))
                ]
            },
        )

    client = make_client(handler)
    store = build_index(tmp_path, client, chunk_size=200, overlap=20)

    assert embed_calls == 1
    assert len(store) == 2


def test_build_index_empty_corpus_skips_http(tmp_path: Path) -> None:
    (tmp_path / "blank.md").write_text("   \n\t ", encoding="utf-8")
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    store = build_index(tmp_path, make_client(handler))

    assert len(store) == 0
    assert called is False


def test_format_context_includes_source_labels_and_text() -> None:
    results = [
        SearchResult(
            chunk=Chunk(doc_source="brew.md", chunk_id=0, text="94 C water"),
            score=0.9123,
        ),
        SearchResult(chunk=Chunk(doc_source="log.md", chunk_id=2, text="+1 C offset"), score=0.75),
    ]
    formatted = format_context(results)

    assert "[brew.md#0]" in formatted
    assert "0.912" in formatted
    assert "94 C water" in formatted
    assert "[log.md#2]" in formatted
    assert "+1 C offset" in formatted


def test_ask_retrieves_context_and_calls_chat() -> None:
    store = VectorStore()
    c_brew = Chunk(doc_source="brew.md", chunk_id=0, text="V60 water temperature is 94 C.")
    c_roast = Chunk(doc_source="roast.md", chunk_id=0, text="First crack at 196 C.")
    store.add(c_brew, [1.0, 0.0])
    store.add(c_roast, [0.0, 1.0])

    seen_chat: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/v1/embeddings":
            assert body["input"] == ["What temperature for V60?"]
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.95, 0.05]}]})

        seen_chat["body"] = body
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "Use 94 C [brew.md#0]."}}]
            },
        )

    result = ask("What temperature for V60?", store, make_client(handler), top_k=1, temperature=0.1)

    assert isinstance(result, RAGAnswer)
    assert result.answer == "Use 94 C [brew.md#0]."
    assert [s.chunk for s in result.sources] == [c_brew]

    chat_body = seen_chat["body"]
    assert isinstance(chat_body, dict)
    assert chat_body["temperature"] == 0.1
    messages = chat_body["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "[brew.md#0]" in messages[1]["content"]
    assert "V60 water temperature is 94 C." in messages[1]["content"]
    assert "First crack at 196 C." not in messages[1]["content"]
    assert "What temperature for V60?" in messages[1]["content"]


def test_ask_empty_question_raises_value_error() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    with pytest.raises(ValueError):
        ask("   ", VectorStore(), make_client(handler))
    assert called is False


def test_ask_empty_store_returns_fallback_without_calling_chat() -> None:
    paths_called: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths_called.append(request.url.path)
        if request.url.path == "/v1/embeddings":
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})
        raise AssertionError("chat endpoint should not be called when store has no chunks")

    result = ask("What is the V60 dose?", VectorStore(), make_client(handler))

    assert result == RAGAnswer(answer=NO_CONTEXT_ANSWER, sources=[])
    assert "/v1/chat/completions" not in paths_called


def test_ask_invalid_top_k_raises_value_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})

    with pytest.raises(ValueError):
        ask("What is the V60 dose?", VectorStore(), make_client(handler), top_k=0)
