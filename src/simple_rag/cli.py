from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from simple_rag.llm import LlamaClient, LLMError
from simple_rag.rag import ask, build_index  # noqa: F401
from simple_rag.store import VectorStore  # noqa: F401


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for indexing and querying."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080",
        help="Base URL for chat llama-server (default: http://127.0.0.1:8080)",
    )
    common.add_argument(
        "--embed-base-url",
        default=None,
        help="Optional separate base URL for embedding llama-server",
    )
    common.add_argument("--chat-model", default="local", help="Chat model name")
    common.add_argument("--embed-model", default="local", help="Embedding model name")

    parser = argparse.ArgumentParser(
        prog="simple-rag",
        description="Index markdown/text documents and answer questions with local llama-server.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser(
        "index",
        parents=[common],
        help="Chunk, embed, and save a corpus directory to a JSON index.",
    )
    index_parser.add_argument("--corpus", type=Path, default=Path("data"), help="Corpus directory")
    index_parser.add_argument(
        "--out",
        type=Path,
        default=Path("index.json"),
        help="Output JSON index path",
    )
    index_parser.add_argument("--chunk-size", type=int, default=300, help="Characters per chunk")
    index_parser.add_argument("--overlap", type=int, default=50, help="Overlap between chunks")

    ask_parser = subparsers.add_parser(
        "ask",
        parents=[common],
        help="Query an existing JSON index and generate a grounded answer.",
    )
    ask_parser.add_argument("question", help="Question to answer from indexed documents")
    ask_parser.add_argument(
        "--index",
        type=Path,
        default=Path("index.json"),
        help="Path to JSON index",
    )
    ask_parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve")
    ask_parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature")

    return parser


def _dispatch(args: argparse.Namespace, client: LlamaClient) -> int:
    """Execute the parsed CLI subcommand using an active LlamaClient."""
    # TODO(human): Implement the `index` and `ask` subcommand dispatch (~12 lines).
    # 1. If `args.command == "index"`:
    #    - Call `store = build_index(args.corpus, client, chunk_size=..., overlap=...)`
    #    - Call `store.save(args.out)`
    #    - Print a short summary (including `len(store)`) and return 0.
    # 2. Otherwise (`args.command == "ask"`):
    #    - Load `store = VectorStore.load(args.index)`
    #    - Call `result = ask(args.question, store, client, top_k=..., temperature=...)`
    #    - Print `result.answer`; if `result.sources`, print each citation
    #      `[doc_source#chunk_id]` and score, then return 0.

    if args.command == "index":
        store = build_index(args.corpus, client, chunk_size=args.chunk_size, overlap=args.overlap)
        store.save(args.out)
        print(f"Indexed {len(store)} chunks")
        return 0
    elif args.command == "ask":
        store = VectorStore.load(args.index)
        result = ask(args.question, store, client, top_k=args.top_k, temperature=args.temperature)
        print(result.answer)
        for source in result.sources:
            print(f"{source.chunk.doc_source}#{source.chunk.chunk_id}")
        return 0


def main(argv: Sequence[str] | None = None, client: LlamaClient | None = None) -> int:
    """Run the CLI and return a process exit code (0 on success, 1 on error)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    owns_client = client is None
    active_client = (
        client
        if client is not None
        else LlamaClient(
            base_url=args.base_url,
            embed_base_url=args.embed_base_url,
            chat_model=args.chat_model,
            embed_model=args.embed_model,
        )
    )
    try:
        return _dispatch(args, active_client)
    except (LLMError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if owns_client:
            active_client.close()


def entrypoint() -> None:
    """Console script entry point registered in pyproject.toml."""
    raise SystemExit(main())


if __name__ == "__main__":
    entrypoint()
