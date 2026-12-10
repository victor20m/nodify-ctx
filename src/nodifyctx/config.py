from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

_env_path = find_dotenv()
if _env_path:
    load_dotenv(_env_path)
    # stderr, not stdout: the MCP server speaks JSON-RPC over stdout.
    print(f"Loaded .env from: {_env_path}", file=sys.stderr)


def _env(name: str, default: str | None = None, *, legacy_name: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is not None:
        return value
    if legacy_name is not None:
        legacy_value = os.getenv(legacy_name)
        if legacy_value is not None:
            return legacy_value
    return default


def _env_int(name: str, default: int) -> int:
    raw_value = _env(name, legacy_name=name.replace("NODIFYCTX_", "REPOCONTEXT_"))
    if raw_value is None or not raw_value.strip():
        return default

    value = int(raw_value)
    if value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _env_non_negative_int(name: str, default: int) -> int:
    raw_value = _env(name, legacy_name=name.replace("NODIFYCTX_", "REPOCONTEXT_"))
    if raw_value is None or not raw_value.strip():
        return default

    value = int(raw_value)
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return value


def _env_recursion_limit(name: str, default: int) -> int:
    raw_value = _env(name, legacy_name=name.replace("NODIFYCTX_", "REPOCONTEXT_"))
    if raw_value is None or not raw_value.strip():
        return default

    normalized = raw_value.strip().lower()
    if normalized in {"none", "unlimited", "no-limit", "no-limits", "inf", "infinite", "0"}:
        return 1_000_000

    value = int(normalized)
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, or one of: none, unlimited, 0.")
    return value


def _env_float(name: str, default: float) -> float:
    raw_value = _env(name, legacy_name=name.replace("NODIFYCTX_", "REPOCONTEXT_"))
    if raw_value is None or not raw_value.strip():
        return default

    value = float(raw_value)
    if value <= 0:
        raise ValueError(f"{name} must be greater than 0.")
    return value


def _normalize_provider(provider: str | None) -> str:
    normalized = (provider or "").strip().lower().replace("_", "-")
    aliases = {
        "anthropic": "anthropic",
        "claude": "anthropic",
        "deepseek": "deepseek",
        "lm-studio": "lmstudio",
        "lmstudio": "lmstudio",
        "openai": "openai",
        "openai-compatible": "openai-compatible",
    }
    if not normalized:
        return ""
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise ValueError(
            "Unsupported chat provider. Expected one of: anthropic, claude, deepseek, lmstudio, openai, openai-compatible."
        ) from exc


def _infer_chat_provider(base_url: str | None, model_name: str | None) -> str:
    normalized_base_url = (base_url or "").strip().lower()
    normalized_model_name = (model_name or "").strip().lower()

    if "anthropic.com" in normalized_base_url or normalized_model_name.startswith("claude"):
        return "anthropic"
    if "deepseek.com" in normalized_base_url or normalized_model_name.startswith("deepseek"):
        return "deepseek"
    if "api.openai.com" in normalized_base_url or normalized_model_name.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    if any(host in normalized_base_url for host in ("127.0.0.1:1234", "localhost:1234", "lmstudio")):
        return "lmstudio"
    if normalized_base_url:
        return "openai-compatible"
    return "lmstudio"


def _resolve_chat_provider(provider: str | None, base_url: str | None, model_name: str | None) -> str:
    normalized_provider = _normalize_provider(provider)
    if normalized_provider:
        return normalized_provider
    return _infer_chat_provider(base_url, model_name)


def _default_chat_base_url(provider: str) -> str | None:
    return {
        "deepseek": "https://api.deepseek.com/v1",
        "lmstudio": "http://127.0.0.1:1234/v1",
        "openai": "https://api.openai.com/v1",
    }.get(provider)


def _resolve_provider_api_key(provider: str, explicit_value: str | None) -> str | None:
    if explicit_value is not None and explicit_value.strip():
        return explicit_value.strip()

    shared_value = _env("NODIFYCTX_MODEL_API_KEY", legacy_name="REPOCONTEXT_MODEL_API_KEY")
    if shared_value is not None and shared_value.strip():
        return shared_value.strip()

    legacy_value = _env("NODIFYCTX_LMSTUDIO_API_KEY", "lm-studio", legacy_name="REPOCONTEXT_LMSTUDIO_API_KEY")
    if legacy_value is not None and legacy_value.strip():
        return legacy_value.strip()

    if provider in {"lmstudio", "openai-compatible"}:
        return "lm-studio"
    return None


@dataclass(slots=True)
class AgentRuntimeConfig:
    chat_model: str
    chat_provider: str | None = field(default_factory=lambda: _env("NODIFYCTX_CHAT_PROVIDER", legacy_name="REPOCONTEXT_CHAT_PROVIDER"))
    chat_base_url: str | None = field(
        default_factory=lambda: os.getenv(
            "NODIFYCTX_CHAT_BASE_URL",
            _env("REPOCONTEXT_CHAT_BASE_URL", legacy_name="REPOCONTEXT_MODEL_BASE_URL")
            or _env("NODIFYCTX_MODEL_BASE_URL", legacy_name="REPOCONTEXT_MODEL_BASE_URL"),
        )
    )
    embeddings_base_url: str = field(
        default_factory=lambda: os.getenv(
            "NODIFYCTX_EMBEDDINGS_BASE_URL",
            _env("REPOCONTEXT_EMBEDDINGS_BASE_URL", legacy_name="NODIFYCTX_LMSTUDIO_BASE_URL")
            or _env("NODIFYCTX_LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1", legacy_name="REPOCONTEXT_LMSTUDIO_BASE_URL"),
        )
    )
    model_api_key: str | None = field(default_factory=lambda: _env("NODIFYCTX_MODEL_API_KEY", legacy_name="REPOCONTEXT_MODEL_API_KEY"))
    model_timeout_seconds: float = field(default_factory=lambda: _env_float("NODIFYCTX_MODEL_TIMEOUT_SECONDS", 30.0))
    model_max_retries: int = field(default_factory=lambda: _env_non_negative_int("NODIFYCTX_MODEL_MAX_RETRIES", 2))
    temperature: float = 0.0
    max_tool_iterations: int = field(default_factory=lambda: _env_int("NODIFYCTX_MAX_TOOL_ITERATIONS", 10))
    graph_recursion_limit: int = field(default_factory=lambda: _env_recursion_limit("NODIFYCTX_GRAPH_RECURSION_LIMIT", 100))
    fallback_chat_model: str | None = field(default_factory=lambda: _env("NODIFYCTX_FALLBACK_CHAT_MODEL", legacy_name="REPOCONTEXT_FALLBACK_CHAT_MODEL"))
    fallback_chat_provider: str | None = field(default_factory=lambda: _env("NODIFYCTX_FALLBACK_CHAT_PROVIDER", legacy_name="REPOCONTEXT_FALLBACK_CHAT_PROVIDER"))
    fallback_chat_base_url: str | None = field(default_factory=lambda: _env("NODIFYCTX_FALLBACK_CHAT_BASE_URL", legacy_name="REPOCONTEXT_FALLBACK_CHAT_BASE_URL"))
    fallback_model_api_key: str | None = field(default_factory=lambda: _env("NODIFYCTX_FALLBACK_MODEL_API_KEY", legacy_name="REPOCONTEXT_FALLBACK_MODEL_API_KEY"))

    def __post_init__(self) -> None:
        self.chat_provider = _resolve_chat_provider(self.chat_provider, self.chat_base_url, self.chat_model)
        self.chat_base_url = self.chat_base_url or _default_chat_base_url(self.chat_provider) or None
        self.model_api_key = _resolve_provider_api_key(self.chat_provider, self.model_api_key)

        if self.fallback_chat_model is not None and not self.fallback_chat_model.strip():
            self.fallback_chat_model = None
        if self.fallback_chat_model is not None:
            self.fallback_chat_model = self.fallback_chat_model.strip()
            self.fallback_chat_provider = _resolve_chat_provider(
                self.fallback_chat_provider or self.chat_provider,
                self.fallback_chat_base_url,
                self.fallback_chat_model,
            )
            self.fallback_chat_base_url = self.fallback_chat_base_url or _default_chat_base_url(self.fallback_chat_provider)
            self.fallback_model_api_key = _resolve_provider_api_key(
                self.fallback_chat_provider,
                self.fallback_model_api_key or self.model_api_key,
            )
        else:
            self.fallback_chat_provider = None
            self.fallback_chat_base_url = None
            self.fallback_model_api_key = None


@dataclass(slots=True)
class EnvironmentSettings:
    repository_path: str
    embedding_model: str
    model_timeout_seconds: float
    model_max_retries: int
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    qdrant_path: str
    qdrant_url: str | None
    collection_id: str | None
    qdrant_collection: str | None
    chat_provider: str | None
    chat_base_url: str | None
    embeddings_base_url: str
    model_base_url: str | None
    model_api_key: str
    lmstudio_base_url: str | None
    chat_model: str | None
    fallback_chat_model: str | None
    fallback_chat_provider: str | None
    fallback_chat_base_url: str | None
    fallback_model_api_key: str | None

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "EnvironmentSettings":
        requested_chat_provider = _resolve_chat_provider(
            getattr(args, "chat_provider", None),
            getattr(args, "chat_base_url", None) or getattr(args, "model_base_url", None),
            getattr(args, "chat_model", None),
        )

        if getattr(args, "model_base_url", None):
            chat_url = embeddings_url = args.model_base_url
        else:
            chat_url = (
                getattr(args, "chat_base_url", None)
                or _env("NODIFYCTX_CHAT_BASE_URL", legacy_name="REPOCONTEXT_CHAT_BASE_URL")
                or _default_chat_base_url(requested_chat_provider)
            )
            embeddings_url = (
                getattr(args, "embeddings_base_url", None)
                or getattr(args, "lmstudio_base_url", None)
                or _env("NODIFYCTX_EMBEDDINGS_BASE_URL", legacy_name="REPOCONTEXT_EMBEDDINGS_BASE_URL")
                or _env("NODIFYCTX_LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1", legacy_name="REPOCONTEXT_LMSTUDIO_BASE_URL")
            )

        model_api_key = _resolve_provider_api_key(
            requested_chat_provider,
            getattr(args, "model_api_key", None) or getattr(args, "lmstudio_api_key", None),
        )
        if model_api_key is None:
            model_api_key = ""

        lmstudio_base_url = getattr(args, "lmstudio_base_url", None) or (
            chat_url if requested_chat_provider in {"lmstudio", "openai-compatible"} else embeddings_url
        )

        fallback_chat_provider = getattr(args, "fallback_chat_provider", None)
        fallback_chat_model = getattr(args, "fallback_chat_model", None)
        resolved_fallback_provider = None
        if fallback_chat_provider:
            resolved_fallback_provider = _resolve_chat_provider(
                fallback_chat_provider,
                getattr(args, "fallback_chat_base_url", None),
                fallback_chat_model,
            )

        return cls(
            repository_path=str(Path(args.repository).resolve()),
            embedding_model=args.embedding_model,
            model_timeout_seconds=args.model_timeout_seconds,
            model_max_retries=getattr(args, "model_max_retries", 2),
            neo4j_uri=args.neo4j_uri,
            neo4j_username=args.neo4j_username,
            neo4j_password=args.neo4j_password,
            qdrant_path=args.qdrant_path,
            qdrant_url=getattr(args, "qdrant_url", None),
            collection_id=getattr(args, "collection_id", None),
            qdrant_collection=getattr(args, "qdrant_collection", None),
            chat_provider=requested_chat_provider if getattr(args, "chat_provider", None) else None,
            chat_base_url=chat_url,
            embeddings_base_url=embeddings_url,
            model_base_url=getattr(args, "model_base_url", None) or (chat_url if chat_url == embeddings_url else None),
            model_api_key=model_api_key,
            lmstudio_base_url=lmstudio_base_url,
            chat_model=getattr(args, "chat_model", None),
            fallback_chat_model=fallback_chat_model,
            fallback_chat_provider=resolved_fallback_provider,
            fallback_chat_base_url=getattr(args, "fallback_chat_base_url", None),
            fallback_model_api_key=getattr(args, "fallback_model_api_key", None),
        )

    def apply(self) -> None:
        os.environ["NODIFYCTX_REPOSITORY_PATH"] = self.repository_path
        os.environ["NODIFYCTX_EMBEDDING_MODEL"] = self.embedding_model
        os.environ["NODIFYCTX_MODEL_TIMEOUT_SECONDS"] = str(self.model_timeout_seconds)
        os.environ["NODIFYCTX_MODEL_MAX_RETRIES"] = str(self.model_max_retries)
        os.environ["NODIFYCTX_NEO4J_URI"] = self.neo4j_uri
        os.environ["NODIFYCTX_NEO4J_USERNAME"] = self.neo4j_username
        os.environ["NODIFYCTX_NEO4J_PASSWORD"] = self.neo4j_password
        os.environ["NODIFYCTX_QDRANT_PATH"] = self.qdrant_path
        if self.qdrant_url:
            os.environ["NODIFYCTX_QDRANT_URL"] = self.qdrant_url
        else:
            os.environ.pop("NODIFYCTX_QDRANT_URL", None)
        if self.collection_id:
            os.environ["NODIFYCTX_COLLECTION_ID"] = self.collection_id
        else:
            os.environ.pop("NODIFYCTX_COLLECTION_ID", None)
        if self.qdrant_collection:
            os.environ["NODIFYCTX_QDRANT_COLLECTION"] = self.qdrant_collection
        else:
            os.environ.pop("NODIFYCTX_QDRANT_COLLECTION", None)
        if self.chat_provider:
            os.environ["NODIFYCTX_CHAT_PROVIDER"] = self.chat_provider
        else:
            os.environ.pop("NODIFYCTX_CHAT_PROVIDER", None)
        if self.chat_base_url:
            os.environ["NODIFYCTX_CHAT_BASE_URL"] = self.chat_base_url
        else:
            os.environ.pop("NODIFYCTX_CHAT_BASE_URL", None)
        os.environ["NODIFYCTX_EMBEDDINGS_BASE_URL"] = self.embeddings_base_url
        if self.model_base_url:
            os.environ["NODIFYCTX_MODEL_BASE_URL"] = self.model_base_url
        else:
            os.environ.pop("NODIFYCTX_MODEL_BASE_URL", None)
        os.environ["NODIFYCTX_MODEL_API_KEY"] = self.model_api_key
        if self.lmstudio_base_url:
            os.environ["NODIFYCTX_LMSTUDIO_BASE_URL"] = self.lmstudio_base_url
        else:
            os.environ.pop("NODIFYCTX_LMSTUDIO_BASE_URL", None)
        os.environ["NODIFYCTX_LMSTUDIO_API_KEY"] = self.model_api_key
        if self.chat_model:
            os.environ["NODIFYCTX_CHAT_MODEL"] = self.chat_model
        if self.fallback_chat_model:
            os.environ["NODIFYCTX_FALLBACK_CHAT_MODEL"] = self.fallback_chat_model
        else:
            os.environ.pop("NODIFYCTX_FALLBACK_CHAT_MODEL", None)
        if self.fallback_chat_provider:
            os.environ["NODIFYCTX_FALLBACK_CHAT_PROVIDER"] = self.fallback_chat_provider
        else:
            os.environ.pop("NODIFYCTX_FALLBACK_CHAT_PROVIDER", None)
        if self.fallback_chat_base_url:
            os.environ["NODIFYCTX_FALLBACK_CHAT_BASE_URL"] = self.fallback_chat_base_url
        else:
            os.environ.pop("NODIFYCTX_FALLBACK_CHAT_BASE_URL", None)
        if self.fallback_model_api_key:
            os.environ["NODIFYCTX_FALLBACK_MODEL_API_KEY"] = self.fallback_model_api_key
        else:
            os.environ.pop("NODIFYCTX_FALLBACK_MODEL_API_KEY", None)

        legacy_pairs = {
            "REPOCONTEXT_REPOSITORY_PATH": "NODIFYCTX_REPOSITORY_PATH",
            "REPOCONTEXT_EMBEDDING_MODEL": "NODIFYCTX_EMBEDDING_MODEL",
            "REPOCONTEXT_NEO4J_URI": "NODIFYCTX_NEO4J_URI",
            "REPOCONTEXT_NEO4J_USERNAME": "NODIFYCTX_NEO4J_USERNAME",
            "REPOCONTEXT_NEO4J_PASSWORD": "NODIFYCTX_NEO4J_PASSWORD",
            "REPOCONTEXT_QDRANT_PATH": "NODIFYCTX_QDRANT_PATH",
            "REPOCONTEXT_CHAT_BASE_URL": "NODIFYCTX_CHAT_BASE_URL",
            "REPOCONTEXT_EMBEDDINGS_BASE_URL": "NODIFYCTX_EMBEDDINGS_BASE_URL",
            "REPOCONTEXT_MODEL_API_KEY": "NODIFYCTX_MODEL_API_KEY",
            "REPOCONTEXT_MODEL_TIMEOUT_SECONDS": "NODIFYCTX_MODEL_TIMEOUT_SECONDS",
            "REPOCONTEXT_MODEL_MAX_RETRIES": "NODIFYCTX_MODEL_MAX_RETRIES",
            "REPOCONTEXT_LMSTUDIO_BASE_URL": "NODIFYCTX_LMSTUDIO_BASE_URL",
            "REPOCONTEXT_LMSTUDIO_API_KEY": "NODIFYCTX_LMSTUDIO_API_KEY",
            "REPOCONTEXT_CHAT_MODEL": "NODIFYCTX_CHAT_MODEL",
            "REPOCONTEXT_CHAT_PROVIDER": "NODIFYCTX_CHAT_PROVIDER",
        }
        optional_legacy_pairs = {
            "REPOCONTEXT_MODEL_BASE_URL": "NODIFYCTX_MODEL_BASE_URL",
            "REPOCONTEXT_QDRANT_URL": "NODIFYCTX_QDRANT_URL",
            "REPOCONTEXT_COLLECTION_ID": "NODIFYCTX_COLLECTION_ID",
            "REPOCONTEXT_QDRANT_COLLECTION": "NODIFYCTX_QDRANT_COLLECTION",
            "REPOCONTEXT_FALLBACK_CHAT_MODEL": "NODIFYCTX_FALLBACK_CHAT_MODEL",
            "REPOCONTEXT_FALLBACK_CHAT_PROVIDER": "NODIFYCTX_FALLBACK_CHAT_PROVIDER",
            "REPOCONTEXT_FALLBACK_CHAT_BASE_URL": "NODIFYCTX_FALLBACK_CHAT_BASE_URL",
            "REPOCONTEXT_FALLBACK_MODEL_API_KEY": "NODIFYCTX_FALLBACK_MODEL_API_KEY",
        }
        for legacy_name, current_name in legacy_pairs.items():
            os.environ[legacy_name] = os.environ[current_name]
        for legacy_name, current_name in optional_legacy_pairs.items():
            current_value = os.environ.get(current_name)
            if current_value is None:
                os.environ.pop(legacy_name, None)
            else:
                os.environ[legacy_name] = current_value


def parse_args() -> argparse.Namespace:
    cli = argparse.ArgumentParser(description="Run the NodifyCtx local agent.")
    cli.add_argument("repository", nargs="?", default=".")
    cli.add_argument("--question", help="Ask one question non-interactively and exit.")
    cli.add_argument("--chat-model", default=_env("NODIFYCTX_CHAT_MODEL", legacy_name="REPOCONTEXT_CHAT_MODEL"))
    cli.add_argument(
        "--chat-provider",
        default=_env("NODIFYCTX_CHAT_PROVIDER", legacy_name="REPOCONTEXT_CHAT_PROVIDER"),
        help="Chat provider: lmstudio, openai-compatible, openai, deepseek, anthropic, or claude.",
    )
    cli.add_argument(
        "--embedding-model",
        default=_env("NODIFYCTX_EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5", legacy_name="REPOCONTEXT_EMBEDDING_MODEL"),
    )
    cli.add_argument(
        "--chat-base-url",
        default=_env("NODIFYCTX_CHAT_BASE_URL", legacy_name="REPOCONTEXT_CHAT_BASE_URL"),
        help="Base URL for chat/completions API (overrides NODIFYCTX_CHAT_BASE_URL).",
    )
    cli.add_argument(
        "--embeddings-base-url",
        default=_env("NODIFYCTX_EMBEDDINGS_BASE_URL", legacy_name="REPOCONTEXT_EMBEDDINGS_BASE_URL"),
        help="Base URL for embeddings API (overrides NODIFYCTX_EMBEDDINGS_BASE_URL).",
    )
    cli.add_argument(
        "--model-base-url",
        default=_env("NODIFYCTX_MODEL_BASE_URL", legacy_name="REPOCONTEXT_MODEL_BASE_URL"),
        help="Optional single base URL to use for both chat and embeddings (convenience).",
    )
    cli.add_argument(
        "--model-api-key",
        default=_env("NODIFYCTX_MODEL_API_KEY", legacy_name="REPOCONTEXT_MODEL_API_KEY")
        or _env("NODIFYCTX_LMSTUDIO_API_KEY", "lm-studio", legacy_name="REPOCONTEXT_LMSTUDIO_API_KEY"),
        help="API key/token for the model service (NODIFYCTX_MODEL_API_KEY).",
    )
    cli.add_argument(
        "--model-timeout-seconds",
        type=float,
        default=_env_float("NODIFYCTX_MODEL_TIMEOUT_SECONDS", 30.0),
        help="Timeout in seconds for model service requests used during indexing and agent execution.",
    )
    cli.add_argument(
        "--model-max-retries",
        type=int,
        default=_env_non_negative_int("NODIFYCTX_MODEL_MAX_RETRIES", 2),
        help="Maximum retries per model request before failing over or exiting.",
    )
    cli.add_argument(
        "--fallback-chat-model",
        default=_env("NODIFYCTX_FALLBACK_CHAT_MODEL", legacy_name="REPOCONTEXT_FALLBACK_CHAT_MODEL"),
        help="Optional fallback chat model to use when the primary provider fails.",
    )
    cli.add_argument(
        "--fallback-chat-provider",
        default=_env("NODIFYCTX_FALLBACK_CHAT_PROVIDER", legacy_name="REPOCONTEXT_FALLBACK_CHAT_PROVIDER"),
        help="Optional fallback provider: lmstudio, openai-compatible, openai, deepseek, anthropic, or claude.",
    )
    cli.add_argument(
        "--fallback-chat-base-url",
        default=_env("NODIFYCTX_FALLBACK_CHAT_BASE_URL", legacy_name="REPOCONTEXT_FALLBACK_CHAT_BASE_URL"),
        help="Optional fallback base URL for OpenAI-compatible, OpenAI, DeepSeek, or LM Studio chat APIs.",
    )
    cli.add_argument(
        "--fallback-model-api-key",
        default=_env("NODIFYCTX_FALLBACK_MODEL_API_KEY", legacy_name="REPOCONTEXT_FALLBACK_MODEL_API_KEY"),
        help="Optional fallback API key. Defaults to the primary model API key if omitted.",
    )
    cli.add_argument("--neo4j-uri", default=_env("NODIFYCTX_NEO4J_URI", "bolt://localhost:7687", legacy_name="REPOCONTEXT_NEO4J_URI"))
    cli.add_argument("--neo4j-username", default=_env("NODIFYCTX_NEO4J_USERNAME", "neo4j", legacy_name="REPOCONTEXT_NEO4J_USERNAME"))
    cli.add_argument("--neo4j-password", default=_env("NODIFYCTX_NEO4J_PASSWORD", "neo4j", legacy_name="REPOCONTEXT_NEO4J_PASSWORD"))
    cli.add_argument("--qdrant-path", default=_env("NODIFYCTX_QDRANT_PATH", ".nodifyctx/qdrant", legacy_name="REPOCONTEXT_QDRANT_PATH"))
    cli.add_argument("--qdrant-url", default=_env("NODIFYCTX_QDRANT_URL", legacy_name="REPOCONTEXT_QDRANT_URL"))
    cli.add_argument(
        "--collection-id",
        default=_env("NODIFYCTX_COLLECTION_ID", legacy_name="REPOCONTEXT_COLLECTION_ID"),
        help=(
            "Optional repository scope ID. Defaults to a stable value derived from the repository path, "
            "so different local repos keep separate graph/vector contexts."
        ),
    )
    cli.add_argument(
        "--qdrant-collection",
        default=_env("NODIFYCTX_QDRANT_COLLECTION", legacy_name="REPOCONTEXT_QDRANT_COLLECTION"),
        help="Optional full Qdrant collection name override. Usually --collection-id is the better choice.",
    )
    cli.add_argument(
        "--lmstudio-base-url",
        default=_env("NODIFYCTX_LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1", legacy_name="REPOCONTEXT_LMSTUDIO_BASE_URL"),
        help="Legacy LM Studio base URL (kept for backward compatibility).",
    )
    cli.add_argument(
        "--lmstudio-api-key",
        default=_env("NODIFYCTX_LMSTUDIO_API_KEY", "lm-studio", legacy_name="REPOCONTEXT_LMSTUDIO_API_KEY"),
        help="Legacy LM Studio API key (kept for backward compatibility).",
    )
    cli.add_argument("--rebuild", action="store_true", help="Clear previous graph/vector data before indexing.")
    cli.add_argument("--skip-index", action="store_true", help="Use the existing index without re-parsing the repo.")
    return cli.parse_args()


def configure_environment(args: argparse.Namespace) -> None:
    EnvironmentSettings.from_args(args).apply()