import json
from pathlib import Path

import httpx

from simple_rag.chunker import Chunk
from simple_rag.cli import build_parser, main
from simple_rag.llm import LlamaClient
from simple_rag.store import VectorStore


def make_client(handler) -> LlamaClient:
    """Create a LlamaClient backed by an in-memory httpx.MockTransport."""
    return LlamaClient(
        base_url="http://llm.local:8080",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_cli_parser_accepts_subcommand_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["ask", "V60 temp?", "--embed-base-url", "http://127.0.0.1:8081", "--top-k", "5"]
    )
    assert args.command == "ask"
    assert args.question == "V60 temp?"
    assert args.embed_base_url == "http://127.0.0.1:8081"
    assert args.top_k == 5


def test_cli_index_creates_index_file(tmp_path: Path, capsys) -> None:
    corpus = tmp_path / "notes"
    corpus.mkdir()
    (corpus / "brew.md").write_text("V60 water temperature is 94 C.", encoding="utf-8")
    out_path = tmp_path / "index.json"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": idx, "embedding": [1.0, 0.0]} for idx in range(len(body["input"]))
                ]
            },
        )

    code = main(
        ["index", "--corpus", str(corpus), "--out", str(out_path)],
        client=make_client(handler),
    )

    assert code == 0
    assert out_path.is_file()
    assert len(VectorStore.load(out_path)) == 1
    assert "1" in capsys.readouterr().out


def test_cli_ask_prints_answer_and_sources(tmp_path: Path, capsys) -> None:
    index_path = tmp_path / "index.json"
    store = VectorStore()
    store.add(
        Chunk(doc_source="brew.md", chunk_id=0, text="V60 water temperature is 94 C."),
        [1.0, 0.0],
    )
    store.save(index_path)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/embeddings":
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "Use 94 C [brew.md#0]."}}]
            },
        )

    code = main(
        ["ask", "What temperature?", "--index", str(index_path)],
        client=make_client(handler),
    )
    captured = capsys.readouterr()

    assert code == 0
    assert "Use 94 C [brew.md#0]." in captured.out
    assert "brew.md#0" in captured.out


def test_cli_ask_missing_index_returns_1_and_stderr(tmp_path: Path, capsys) -> None:
    code = main(
        ["ask", "What temperature?", "--index", str(tmp_path / "missing.json")],
        client=make_client(lambda request: httpx.Response(200, json={})),
    )
    captured = capsys.readouterr()

    assert code == 1
    assert "Error:" in captured.err


def test_cli_invalid_json_index_returns_1(tmp_path: Path, capsys) -> None:
    bad_index = tmp_path / "bad.json"
    bad_index.write_text("{not valid json", encoding="utf-8")

    code = main(
        ["ask", "What temperature?", "--index", str(bad_index)],
        client=make_client(lambda request: httpx.Response(200, json={})),
    )
    captured = capsys.readouterr()

    assert code == 1
    assert "Error:" in captured.err


def test_cli_llm_error_returns_1_and_stderr(tmp_path: Path, capsys) -> None:
    corpus = tmp_path / "notes"
    corpus.mkdir()
    (corpus / "brew.md").write_text("94 C", encoding="utf-8")

    code = main(
        ["index", "--corpus", str(corpus), "--out", str(tmp_path / "index.json")],
        client=make_client(lambda request: httpx.Response(500, text="server down")),
    )
    captured = capsys.readouterr()

    assert code == 1
    assert "Error:" in captured.err
