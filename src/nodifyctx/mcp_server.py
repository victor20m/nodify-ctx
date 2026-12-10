"""MCP server that exposes NodifyCtx's code-graph tools over stdio.

Usage:
    nodifyctx-mcp /path/to/repository [--collection-id NAME]

The repository must already be indexed (``nodifyctx /path/to/repository --question ...``
or the ``index_repository`` tool). Model and store settings come from the same
``NODIFYCTX_*`` environment variables / ``.env`` file as the CLI.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from mcp.server.fastmcp import FastMCP
from neo4j.exceptions import ServiceUnavailable

from . import tools

T = TypeVar("T")

INSTRUCTIONS = (
    "Graph-guided code exploration for one indexed repository. "
    "Start with semantic_search to find candidate entities, walk the call graph with "
    "get_callers and get_dependencies, and call inspect_code once a name is unambiguous."
)

mcp = FastMCP("nodifyctx", instructions=INSTRUCTIONS)


def _call(func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Run a tool-layer call, turning a missing Neo4j into an actionable error."""
    try:
        return func(*args, **kwargs)
    except ServiceUnavailable as exc:
        raise RuntimeError(
            f"Cannot reach Neo4j ({exc}). Start the stores with `docker compose up -d` "
            "and check NODIFYCTX_NEO4J_URI."
        ) from exc


@mcp.tool()
def semantic_search(query: str) -> list[dict[str, str]]:
    """Find the code entities (functions, methods, classes, files) most related to a
    natural-language query. Returns the name, type and file of the top matches."""
    return _call(tools.semantic_search, query)


@mcp.tool()
def get_callers(node_name: str) -> list[str]:
    """List the entities that call the named function or method (inbound CALLS edges)."""
    return _call(tools.get_callers, node_name)


@mcp.tool()
def get_dependencies(node_name: str) -> list[str]:
    """List the entities that the named function or method calls (outbound CALLS edges)."""
    return _call(tools.get_dependencies, node_name)


@mcp.tool()
def inspect_code(node_name: str) -> dict[str, Any]:
    """Return the source code of one entity. If several entities share the name, the
    result lists their files instead so you can disambiguate with the graph tools."""
    return _call(tools.inspect_code, node_name)


@mcp.tool()
def index_repository(rebuild: bool = False) -> dict[str, Any]:
    """Parse the served repository and (re)build its Neo4j graph and Qdrant vectors.
    Embeds every entity, so it can take minutes on large repositories. Pass
    rebuild=true to clear the previous index for this repository first."""
    builder = _call(tools.get_builder)
    try:
        return builder.index_repository(builder.config.repository_path, rebuild=rebuild)
    finally:
        # Drop the cached builder and semantic-search results so later calls see the new index.
        tools.close_runtime()


def configure(repository: str | None, collection_id: str | None = None) -> str:
    """Point the tool layer at one repository. Returns the resolved repository path."""
    repository_path = repository or os.environ.get("NODIFYCTX_REPOSITORY_PATH") or "."
    resolved = str(Path(repository_path).expanduser().resolve())
    os.environ["NODIFYCTX_REPOSITORY_PATH"] = resolved
    if collection_id:
        os.environ["NODIFYCTX_COLLECTION_ID"] = collection_id
    return resolved


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve NodifyCtx code-graph tools over MCP (stdio).")
    parser.add_argument(
        "repository",
        nargs="?",
        help="Repository to serve. Defaults to NODIFYCTX_REPOSITORY_PATH, then the current directory.",
    )
    parser.add_argument("--collection-id", help="Scope ID used when the repository was indexed, if you pinned one.")
    args = parser.parse_args(argv)

    configure(args.repository, args.collection_id)
    try:
        mcp.run()
    finally:
        tools.close_runtime()


if __name__ == "__main__":
    main()
