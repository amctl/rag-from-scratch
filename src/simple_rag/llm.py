from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import httpx

from simple_rag.similarity import Vector

type Role = Literal["system", "user", "assistant"]


class LLMError(RuntimeError):
    """Raised when llama-server fails, returns an HTTP error, or sends invalid JSON."""


@dataclass(frozen=True)
class ChatMessage:
    """A single turn in an OpenAI-compatible chat conversation."""

    role: Role
    content: str


class LlamaClient:
    """Minimal HTTP client for llama-server's OpenAI-compatible endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        embed_base_url: str | None = None,
        chat_model: str = "local",
        embed_model: str = "local",
        timeout: float = 60.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._chat_base_url = base_url.rstrip("/")
        self._embed_base_url = (embed_base_url or base_url).rstrip("/")
        self._chat_model = chat_model
        self._embed_model = embed_model
        self._owns_client = http_client is None
        self._client = http_client if http_client is not None else httpx.Client(timeout=timeout)

    def __enter__(self) -> LlamaClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying httpx.Client if this instance created it."""
        if self._owns_client:
            self._client.close()

    def _post_json(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        """POST JSON to llama-server and return the decoded JSON object."""
        try:
            response = self._client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as exc:
            raise LLMError(f"HTTP request to {url} failed: {exc}") from exc
        except ValueError as exc:
            raise LLMError(f"Invalid JSON returned from {url}: {exc}") from exc

        if not isinstance(data, dict):
            raise LLMError(f"Expected JSON object from {url}, got {type(data).__name__}")
        return data

    def embed_texts(self, texts: list[str]) -> list[Vector]:
        """Embed a batch of strings via POST /v1/embeddings in input order."""
        # TODO(human): Implement batch embeddings (~10 lines).
        # 1. If `texts` is empty, return [] immediately without making an HTTP call.
        # 2. POST {"model": self._embed_model, "input": texts} to
        #    f"{self._embed_base_url}/v1/embeddings" via `self._post_json(...)`.
        # 3. Read `items = data.get("data")`; if `not isinstance(items, list)` or
        #    `len(items) != len(texts)`, raise LLMError(...).
        # 4. Sort `items` by `item["index"]` and return `[list(item["embedding"]) for item in ...]`
        #    — wrap KeyError/TypeError in `LLMError(...) from exc`.

        if not texts:
            return []
        payload = {"model": self._embed_model, "input": texts}
        data = self._post_json(f"{self._embed_base_url}/v1/embeddings", payload)
        items = data.get("data")
        if not isinstance(items, list) or len(items) != len(texts):
            raise LLMError(f"Expected {len(texts)} embeddings, got {items!r}")

        try:
            items.sort(key=lambda item: item["index"])
            return [list(item["embedding"]) for item in items]
        except (KeyError, TypeError) as exc:
            raise LLMError(f"Malformed embedding item: {exc}") from exc

    def embed_text(self, text: str) -> Vector:
        """Embed a single string via POST /v1/embeddings."""
        return self.embed_texts([text])[0]

    def chat(self, messages: list[ChatMessage], temperature: float = 0.2) -> str:
        """Generate a chat completion via POST /v1/chat/completions."""
        if not messages:
            raise ValueError("messages must be non-empty")

        url = f"{self._chat_base_url}/v1/chat/completions"
        payload = {
            "model": self._chat_model,
            "messages": [asdict(msg) for msg in messages],
            "temperature": temperature,
        }
        data = self._post_json(url, payload)

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError("Chat response contained no choices")

        try:
            content = choices[0]["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise LLMError(f"Malformed chat choice in response: {exc}") from exc

        if not isinstance(content, str):
            raise LLMError("Chat response missing assistant text content")
        return content
