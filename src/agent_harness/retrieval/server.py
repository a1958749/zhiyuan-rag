"""Retrieval MCP server (stdio). Usable by this harness or by any MCP client.

    python -m agent_harness.retrieval.server --index <path> [--embedder http|hash] [--embedder-url URL]
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Annotated

from pydantic import Field

from .embedder import HashEmbedder, HttpEmbedder
from .index import CorpusIndex
from .search import Searcher


def build_searcher(index_path: str, embedder_kind: str, embedder_url: str, verify: bool = False) -> Searcher:
    index = CorpusIndex.load(index_path, verify=verify)
    if embedder_kind == "http":
        embedder = HttpEmbedder(embedder_url, index.provenance)
        embedder.check()
    elif embedder_kind == "hash":
        embedder = HashEmbedder(index.manifest["dimension"])
    else:
        raise ValueError(f"unknown embedder {embedder_kind}")
    return Searcher(index, embedder)


def create_server(searcher: Searcher):
    from mcp.types import ToolAnnotations

    try:  # MCP SDK 2.x
        from mcp.server.mcpserver import MCPServer as Server
        from mcp.server.mcpserver.exceptions import ToolError
        read_only = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)
    except ImportError:  # MCP SDK 1.x
        from mcp.server.fastmcp import FastMCP as Server
        from mcp.server.fastmcp.exceptions import ToolError
        read_only = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)
    server = Server("retrieval")

    @server.tool(annotations=read_only)
    def hybrid_search(query: Annotated[str, Field(min_length=1, max_length=2000,
                                                  description="Natural-language search query.")],
                      k: Annotated[int, Field(ge=1, le=50, description="Number of results.")] = 10) -> dict:
        """Semantic + keyword (BM25) hybrid search over the documentation and source-code corpus.
        Returns ranked results with doc_id, source URL and a short preview."""
        return searcher.hybrid_search(query, k)

    @server.tool(annotations=read_only)
    def dense_search(query: Annotated[str, Field(min_length=1, max_length=2000,
                                                 description="Natural-language search query.")],
                     k: Annotated[int, Field(ge=1, le=50, description="Number of results.")] = 6) -> dict:
        """Dense (embedding-only) search, as DocsGPT's native ClassicRAG retrieves. Used by the D0
        baseline; agents are given hybrid_search instead."""
        return searcher.dense_search(query, k)

    @server.tool(annotations=read_only)
    def exact_lookup(identifier: Annotated[str, Field(min_length=1, max_length=300,
                                                      description="Exact identifier, e.g. a class, function, "
                                                                  "parameter or error name.")],
                     k: Annotated[int, Field(ge=1, le=50)] = 10) -> dict:
        """Find documents that contain an exact identifier (case-sensitive, whole token).
        Best for API names such as RecursiveCharacterTextSplitter or load_qa_chain."""
        return searcher.exact_lookup(identifier, k)

    @server.tool(annotations=read_only)
    def read_evidence(doc_id: Annotated[str, Field(min_length=1, description="doc_id returned by a search.")],
                      offset: Annotated[int, Field(ge=0)] = 0,
                      max_chars: Annotated[int, Field(ge=200, le=20000)] = 6000) -> dict:
        """Read the full text of a document by doc_id (paginate with offset/next_offset)."""
        try:
            return searcher.read_evidence(doc_id, offset, max_chars)
        except KeyError:  # a deliberate tool error: the model sees the message, the server logs no crash
            raise ToolError(f"unknown doc_id {doc_id!r}. Pass a doc_id exactly as a search returned it "
                            "(file path plus chunk suffix, e.g. 'langchain/.../base.py_0_2300').") from None

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Retrieval MCP server")
    parser.add_argument("--index", required=True)
    parser.add_argument("--embedder", default="http", choices=["http", "hash"])
    parser.add_argument("--embedder-url", default="http://127.0.0.1:8093")
    parser.add_argument("--verify", action="store_true", help="hash-check every index file on load")
    args = parser.parse_args(argv)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        searcher = build_searcher(args.index, args.embedder, args.embedder_url, args.verify)
    except Exception as exc:
        print(f"[retrieval] startup failed: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)
    create_server(searcher).run("stdio")


if __name__ == "__main__":
    main()
