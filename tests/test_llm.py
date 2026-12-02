import json

import httpx
import pytest

from simple_rag.llm import ChatMessage, LlamaClient, LLMError


def make_client(
    handler,
    base_url: str = "http://chat.local:8080",
    embed_base_url: str | None = None,
) -> LlamaClient:
    """Create a LlamaClient backed by an in-memory httpx.MockTransport."""
    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport)
    return LlamaClient(
        base_url=base_url,
        embed_base_url=embed_base_url,
        chat_model="qwen-chat",
        embed_model="nomic-embed",
        http_client=http_client,
    )


def test_embed_texts_empty_skips_http_call() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    client = make_client(handler)
    assert client.embed_texts([]) == []
    assert called is False


def test_embed_texts_sends_payload_and_sorts_by_index() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            },
        )

    client = make_client(handler)
    vectors = client.embed_texts(["first", "second"])

    assert seen["url"] == "http://chat.local:8080/v1/embeddings"
    assert seen["body"] == {"model": "nomic-embed", "input": ["first", "second"]}
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]


def test_embed_text_single_convenience() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.25, 0.75]}]})

    client = make_client(handler)
    assert client.embed_text("pour-over") == [0.25, 0.75]


@pytest.mark.parametrize(
    "payload",
    [
        {"data": [{"index": 0, "embedding": [1.0]}]},
        {"data": [{"index": 0}, {"index": 1, "embedding": [0.0]}]},
        {"data": [{"embedding": [1.0]}, {"index": 1, "embedding": [0.0]}]},
        {"data": "not-a-list"},
    ],
)
def test_embed_texts_malformed_response_raises_llm_error(payload: dict[str, object]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    client = make_client(handler)
    with pytest.raises(LLMError):
        client.embed_texts(["a", "b"])


def test_chat_sends_messages_and_returns_content() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "94 C"}}]},
        )

    client = make_client(handler)
    reply = client.chat(
        [
            ChatMessage(role="system", content="Answer concisely."),
            ChatMessage(role="user", content="What temperature?"),
        ],
        temperature=0.0,
    )

    assert seen["url"] == "http://chat.local:8080/v1/chat/completions"
    assert seen["body"] == {
        "model": "qwen-chat",
        "messages": [
            {"role": "system", "content": "Answer concisely."},
            {"role": "user", "content": "What temperature?"},
        ],
        "temperature": 0.0,
    }
    assert reply == "94 C"


def test_chat_empty_messages_raises_value_error() -> None:
    client = make_client(lambda request: httpx.Response(200, json={}))
    with pytest.raises(ValueError):
        client.chat([])


@pytest.mark.parametrize(
    "payload",
    [
        {"choices": []},
        {"choices": [{"message": {"role": "assistant", "content": None}}]},
        {"choices": [{}]},
    ],
)
def test_chat_malformed_response_raises_llm_error(payload: dict[str, object]) -> None:
    client = make_client(lambda request: httpx.Response(200, json=payload))
    with pytest.raises(LLMError):
        client.chat([ChatMessage(role="user", content="hi")])


def test_http_status_and_invalid_json_raise_llm_error() -> None:
    client_500 = make_client(lambda request: httpx.Response(500, text="server error"))
    with pytest.raises(LLMError):
        client_500.chat([ChatMessage(role="user", content="hi")])

    client_bad_json = make_client(lambda request: httpx.Response(200, text="not json"))
    with pytest.raises(LLMError):
        client_bad_json.chat([ChatMessage(role="user", content="hi")])


def test_connect_error_raises_llm_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = make_client(handler)
    with pytest.raises(LLMError):
        client.chat([ChatMessage(role="user", content="hi")])


def test_separate_embed_base_url_routes_requests() -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.path == "/v1/embeddings":
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    client = make_client(
        handler,
        base_url="http://chat.local:8080/",
        embed_base_url="http://embed.local:8081/",
    )
    assert client.chat([ChatMessage(role="user", content="hi")]) == "ok"
    assert client.embed_text("hi") == [1.0, 0.0]
    assert seen_urls == [
        "http://chat.local:8080/v1/chat/completions",
        "http://embed.local:8081/v1/embeddings",
    ]
