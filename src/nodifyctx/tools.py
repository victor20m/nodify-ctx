from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from time import monotonic
from typing import Any

from langchain_core.tools import StructuredTool
from qdrant_client.http.models import FieldCondition, Filter, MatchValue

from .config import _env
from .graph_builder import KnowledgeGraphBuilder


@dataclass(slots=True)
class _SemanticCacheEntry:
    expires_at: float
    results: list[dict[str, str]]


_runtime_lock = RLock()
_runtime_builder: KnowledgeGraphBuilder | None = None
_runtime_signature: tuple[str, ...] | None = None
_semantic_cache: dict[tuple[str, str], _SemanticCacheEntry] = {}


def _builder_signature(builder: KnowledgeGraphBuilder) -> tuple[str, ...]:
    config = builder.config
    return (
        str(getattr(config, "repository_path", "")),
        str(getattr(config, "collection_id", "")),
        str(getattr(config, "neo4j_uri", "")),
        str(getattr(config, "neo4j_username", "")),
        str(getattr(config, "qdrant_url", "") or ""),
        str(getattr(config, "qdrant_path", "")),
        str(getattr(config, "qdrant_collection", "")),
    )


def _semantic_cache_ttl_seconds() -> float:
    raw_value = _env("NODIFYCTX_SEMANTIC_CACHE_TTL_SECONDS", "30", legacy_name="REPOCONTEXT_SEMANTIC_CACHE_TTL_SECONDS")
    if raw_value is None or not raw_value.strip():
        return 30.0
    value = float(raw_value)
    if value < 0:
        raise ValueError("NODIFYCTX_SEMANTIC_CACHE_TTL_SECONDS must be zero or greater.")
    return value


def get_builder() -> KnowledgeGraphBuilder:
    global _runtime_builder, _runtime_signature

    with _runtime_lock:
        if _runtime_builder is not None:
            current_signature = _builder_signature(_runtime_builder)
            if current_signature == _runtime_signature:
                return _runtime_builder

            _runtime_builder.close()
            _runtime_builder = None
            _runtime_signature = None
            _semantic_cache.clear()

        builder = KnowledgeGraphBuilder()
        _runtime_builder = builder
        _runtime_signature = _builder_signature(builder)
        return builder


def _cache_clear() -> None:
    close_runtime()


def _cache_info() -> Any:
    class _CacheInfo:
        currsize = 0 if _runtime_builder is None else 1

    return _CacheInfo()


get_builder.cache_clear = _cache_clear
get_builder.cache_info = _cache_info


def semantic_search(query: str) -> list[dict[str, str]]:
    """Run semantic retrieval over indexed code entities."""
    if not query.strip():
        raise ValueError("query must not be empty.")

    builder = get_builder()
    if not builder.qdrant.collection_exists(builder.config.qdrant_collection):
        raise RuntimeError(
            f"Qdrant collection '{builder.config.qdrant_collection}' does not exist. "
            "Index a repository before using semantic_search."
        )

    normalized_query = query.strip()
    cache_ttl_seconds = _semantic_cache_ttl_seconds()
    cache_key = (builder.config.collection_id, normalized_query)
    now = monotonic()
    cached_entry = _semantic_cache.get(cache_key)
    if cached_entry is not None and cached_entry.expires_at >= now:
        return list(cached_entry.results)

    embedding = builder.embed_text(normalized_query)
    response = builder.qdrant.query_points(
        collection_name=builder.config.qdrant_collection,
        query=embedding,
        limit=3,
        with_payload=True,
        query_filter=Filter(
            must=[
                FieldCondition(
                    key="repo_id",
                    match=MatchValue(value=builder.config.collection_id),
                )
            ]
        ),
    )
    hits = response.points
    results = [
        {
            "name": hit.payload["name"],
            "type": hit.payload["type"],
            "file": hit.payload["file_path"],
        }
        for hit in hits
    ]
    if cache_ttl_seconds > 0:
        _semantic_cache[cache_key] = _SemanticCacheEntry(expires_at=now + cache_ttl_seconds, results=list(results))
    return results


def get_callers(node_name: str) -> list[str]:
    """List code nodes that call the named target."""
    if not node_name.strip():
        raise ValueError("node_name must not be empty.")

    builder = get_builder()
    with builder.neo4j.session() as session:
        records = session.run(
            """
            MATCH (caller:CodeEntity)-[:CALLS]->(target:CodeEntity)
            WHERE target.repo_id = $repo_id AND caller.repo_id = $repo_id AND target.name = $node_name
            RETURN DISTINCT caller.name AS name
            ORDER BY name
            """,
            repo_id=builder.config.collection_id,
            node_name=node_name.strip(),
        )
        return [record["name"] for record in records]


def get_dependencies(node_name: str) -> list[str]:
    """List the named node's outbound code dependencies."""
    if not node_name.strip():
        raise ValueError("node_name must not be empty.")

    builder = get_builder()
    with builder.neo4j.session() as session:
        records = session.run(
            """
            MATCH (source:CodeEntity)-[:CALLS]->(dependency:CodeEntity)
            WHERE source.repo_id = $repo_id AND dependency.repo_id = $repo_id AND source.name = $node_name
            RETURN DISTINCT dependency.name AS name
            ORDER BY name
            """,
            repo_id=builder.config.collection_id,
            node_name=node_name.strip(),
        )
        return [record["name"] for record in records]


def inspect_code(node_name: str) -> dict[str, Any]:
    """Fetch source code for one clearly identified node."""
    if not node_name.strip():
        raise ValueError("node_name must not be empty.")

    builder = get_builder()
    with builder.neo4j.session() as session:
        records = list(
            session.run(
                """
                MATCH (node:CodeEntity)
                WHERE node.repo_id = $repo_id AND node.name = $node_name
                RETURN node.name AS name,
                       node.file AS file,
                       node.raw_code AS code
                ORDER BY node.file, node.start_line
                LIMIT 5
                """,
                repo_id=builder.config.collection_id,
                node_name=node_name.strip(),
            )
        )

    if not records:
        return {
            "name": node_name,
            "error": f"No indexed node named '{node_name}' was found.",
        }

    if len(records) > 1:
        return {
            "name": node_name,
            "error": "Multiple nodes share this name. Narrow the target with graph traversal first.",
            "matches": [record["file"] for record in records],
        }

    record = records[0]
    return {
        "name": record["name"],
        "file": record["file"],
        "code": record["code"],
    }


TOOL_FUNCTIONS = (
    semantic_search,
    get_callers,
    get_dependencies,
    inspect_code,
)


def build_langchain_tools() -> list[StructuredTool]:
    return [StructuredTool.from_function(func=tool_function) for tool_function in TOOL_FUNCTIONS]


def close_runtime() -> None:
    global _runtime_builder, _runtime_signature

    with _runtime_lock:
        _semantic_cache.clear()
        if _runtime_builder is None:
            return
        _runtime_builder.close()
        _runtime_builder = None
        _runtime_signature = None