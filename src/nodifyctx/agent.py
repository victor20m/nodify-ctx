from __future__ import annotations

import argparse
from pathlib import Path

from .config import (
    AgentRuntimeConfig,
    EnvironmentSettings,
    _default_chat_base_url,
    _env,
    _env_float,
    _env_int,
    _env_non_negative_int,
    _env_recursion_limit,
    _infer_chat_provider,
    _normalize_provider,
    _resolve_chat_provider,
    _resolve_provider_api_key,
    configure_environment,
    parse_args,
)
from .execution_engine import AgentState, ChatBackend, ModelServiceError, NodifyCtxAgent
from .graph_builder import (
    EmbeddingsServiceError,
    GraphStoreConfig,
    KnowledgeGraphBuilder,
)
from .tools import close_runtime, semantic_search


def build_index_if_requested(args: argparse.Namespace) -> None:
    if args.skip_index:
        return

    repository_path = Path(args.repository).resolve()
    with KnowledgeGraphBuilder(
        GraphStoreConfig(
            repository_path=str(repository_path),
            collection_id=args.collection_id,
            qdrant_collection=args.qdrant_collection,
        )
    ) as builder:
        summary = builder.index_repository(repository_path, rebuild=args.rebuild)
    print(
        "[index]\n"
        f"Indexed {summary['entities_indexed']} entities and {summary['relationships_indexed']} relationships "
        f"from {summary['repository_path']} into scope '{summary['collection_id']}' "
        f"(Qdrant: {summary['qdrant_collection']}).\n"
    )


def main() -> None:
    args = parse_args()
    configure_environment(args)

    if not args.chat_model:
        raise ValueError("Pass --chat-model or set NODIFYCTX_CHAT_MODEL before starting the agent.")

    try:
        build_index_if_requested(args)
    except EmbeddingsServiceError as exc:
        raise SystemExit(str(exc)) from exc

    try:
        agent = NodifyCtxAgent(AgentRuntimeConfig(chat_model=args.chat_model))
    except (ModelServiceError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    try:
        if args.question:
            try:
                agent.run(args.question)
            except ModelServiceError as exc:
                raise SystemExit(str(exc)) from exc
            return

        while True:
            try:
                query = input(">> ").strip()
            except EOFError:
                print()
                break

            if query.lower() in {"exit", "quit"}:
                break
            if not query:
                continue

            try:
                agent.run(query)
            except ModelServiceError as exc:
                print(str(exc))
    finally:
        close_runtime()


__all__ = [
    "AgentRuntimeConfig",
    "AgentState",
    "ChatBackend",
    "EmbeddingsServiceError",
    "EnvironmentSettings",
    "GraphStoreConfig",
    "KnowledgeGraphBuilder",
    "ModelServiceError",
    "NodifyCtxAgent",
    "_default_chat_base_url",
    "_env",
    "_env_float",
    "_env_int",
    "_env_non_negative_int",
    "_env_recursion_limit",
    "_infer_chat_provider",
    "_normalize_provider",
    "_resolve_chat_provider",
    "_resolve_provider_api_key",
    "build_index_if_requested",
    "close_runtime",
    "configure_environment",
    "main",
    "parse_args",
    "semantic_search",
]
