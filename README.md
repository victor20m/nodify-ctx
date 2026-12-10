# NodifyCtx

[![CI](https://github.com/victor20m/nodify-ctx/actions/workflows/ci.yml/badge.svg)](https://github.com/victor20m/nodify-ctx/actions/workflows/ci.yml)

Graph-guided code search for LLM agents. NodifyCtx parses a local repository with tree-sitter, stores its structure (files, classes, functions and who calls whom) in Neo4j and its embeddings in Qdrant, and gives an LLM four tools to explore it: find code by meaning, walk the call graph in both directions, and read the source once it knows exactly what to read.

Use it from the built-in CLI agent, or plug it into Claude Code, Cursor or any other MCP client.

Supports Python, JavaScript, TypeScript and React (`.py`, `.js`, `.jsx`, `.ts`, `.tsx`).

## Quickstart

Requires Python 3.12+ and Docker.

```bash
git clone https://github.com/victor20m/nodify-ctx.git
cd nodify-ctx
cp .env.example .env            # choose your chat/embedding models and keys
docker compose up -d            # Neo4j + Qdrant
pip install -e ".[mcp]"
nodifyctx /path/to/repository --question "Where is axios set up?"
```

The first run indexes the repository, then answers. The defaults in `.env.example` expect [LM Studio](https://lmstudio.ai) on `http://127.0.0.1:1234/v1` for both chat and embeddings; see [Model providers](#model-providers) to use OpenAI, DeepSeek or Claude instead.

## Use it from an MCP client

`nodifyctx-mcp` serves the tools over stdio for one repository. Index the repository first (any `nodifyctx` run does that, or call the `index_repository` tool).

Claude Code:

```bash
claude mcp add nodifyctx -- nodifyctx-mcp /path/to/repository
```

Cursor and other clients that take a JSON config:

```json
{
  "mcpServers": {
    "nodifyctx": {
      "command": "nodifyctx-mcp",
      "args": ["/path/to/repository"]
    }
  }
}
```

If `nodifyctx-mcp` is not on the client's `PATH`, use the full path to the script in your virtualenv. With an editable install the server reads this project's `.env`; otherwise pass the `NODIFYCTX_*` variables through the client's `env` setting.

Tools exposed:

| Tool | What it does |
|---|---|
| `semantic_search(query)` | Top matching entities (name, type, file) for a natural-language query |
| `get_callers(node_name)` | Entities that call the named function or method |
| `get_dependencies(node_name)` | Entities the named function or method calls |
| `inspect_code(node_name)` | Source of one entity, or the candidate files if the name is ambiguous |
| `index_repository(rebuild)` | Parse and (re)index the served repository |

## How it works

```mermaid
flowchart LR
  R["Repository<br/>.py .js .jsx .ts .tsx"] -->|tree-sitter| P["Parser<br/>entities + CONTAINS / CALLS"]
  P --> N[("Neo4j<br/>code graph")]
  P -->|embeddings| Q[("Qdrant<br/>vectors")]
  N --> T["Tools<br/>semantic_search · get_callers<br/>get_dependencies · inspect_code"]
  Q --> T
  T --> A["LangGraph CLI agent"]
  T --> M["MCP server<br/>Claude Code, Cursor, ..."]
```

1. **Parse.** `parser.py` walks the repository and extracts folders, files, classes, functions, methods, arrow-function assignments and class field handlers, then resolves `CONTAINS` and `CALLS` relationships across files.
2. **Index.** `graph_builder.py` writes entities and relationships to Neo4j and an embedding per entity to Qdrant. Each repository gets its own scope (derived from its path), so indexing repo A never mixes with repo B.
3. **Explore.** `tools.py` exposes the four tools. The intended flow is `semantic_search` to find candidates, the graph tools to follow calls, and `inspect_code` only once a name is unambiguous, which keeps the code pulled into the model's context small.
4. **Run.** `execution_engine.py` drives a LangGraph tool-calling loop for the CLI agent (`agent.py`, configured by `config.py`); `mcp_server.py` serves the same tools to MCP clients.

## CLI usage

```bash
nodifyctx /path/to/repository                         # index, then chat interactively
nodifyctx /path/to/repository --skip-index            # reuse the existing index
nodifyctx /path/to/repository --rebuild               # clear this repo's index and re-index
nodifyctx /path/to/repository --question "..."        # one question, then exit
nodifyctx /path/to/repository --collection-id my_app  # pin a readable scope name
```

`--skip-index` only works if the repository was already indexed with the contents you want to search. `python -m nodifyctx` works the same as `nodifyctx`.

### Model providers

Chat goes to the provider you choose; embeddings always use an OpenAI-compatible endpoint (LM Studio, OpenAI or similar).

```bash
# OpenAI
nodifyctx /path/to/repository --chat-provider openai --chat-model gpt-5-mini --model-api-key "$OPENAI_API_KEY"

# DeepSeek
nodifyctx /path/to/repository --chat-provider deepseek --chat-model deepseek-chat --model-api-key "$DEEPSEEK_API_KEY"

# Claude
nodifyctx /path/to/repository --chat-provider anthropic --chat-model claude-sonnet-5-5 --model-api-key "$ANTHROPIC_API_KEY"

# One endpoint for chat and embeddings (e.g. a single LM Studio instance)
nodifyctx /path/to/repository --model-base-url http://127.0.0.1:1234/v1

# Slow or flaky endpoint: longer timeout, more retries, automatic failover
nodifyctx /path/to/repository --model-timeout-seconds 60 --model-max-retries 4 \
  --fallback-chat-provider deepseek --fallback-chat-model deepseek-chat
```

Models with reliable native tool calling work best (the agent runs at temperature 0).

### Use the tools from Python

```python
from nodifyctx.tools import get_dependencies, inspect_code, semantic_search

hits = semantic_search("axios setup in app startup")
deps = get_dependencies(hits[0]["name"])
code = inspect_code(hits[0]["name"])
```

The tools read their scope from `NODIFYCTX_REPOSITORY_PATH` (and `NODIFYCTX_COLLECTION_ID` if you pinned one). Set `NODIFYCTX_QDRANT_URL` when several processes may open Qdrant at once; the embedded local store allows only one.

## Configuration

Settings come from `.env` (see `.env.example`) or the matching CLI flags.

| Variable | Purpose |
|---|---|
| `NODIFYCTX_CHAT_PROVIDER` | `lmstudio`, `openai-compatible`, `openai`, `deepseek`, or `anthropic` / `claude` |
| `NODIFYCTX_CHAT_MODEL` | Chat model for the CLI agent |
| `NODIFYCTX_EMBEDDING_MODEL` | Embedding model |
| `NODIFYCTX_CHAT_BASE_URL`, `NODIFYCTX_EMBEDDINGS_BASE_URL` | Endpoints; `NODIFYCTX_MODEL_BASE_URL` sets both |
| `NODIFYCTX_MODEL_API_KEY` | API key for the configured provider |
| `NODIFYCTX_MODEL_TIMEOUT_SECONDS`, `NODIFYCTX_MODEL_MAX_RETRIES` | Request timeout and retries |
| `NODIFYCTX_FALLBACK_CHAT_MODEL` (+ `_PROVIDER`, `_BASE_URL`, `NODIFYCTX_FALLBACK_MODEL_API_KEY`) | Automatic failover model |
| `NODIFYCTX_NEO4J_URI`, `NODIFYCTX_NEO4J_USERNAME`, `NODIFYCTX_NEO4J_PASSWORD` | Neo4j connection (the compose file reads the same password) |
| `NODIFYCTX_QDRANT_URL` | Qdrant server; without it, an embedded store at `NODIFYCTX_QDRANT_PATH` is used |
| `NODIFYCTX_COLLECTION_ID` | Pin a scope name instead of the path-derived one |
| `NODIFYCTX_MAX_TOOL_ITERATIONS` | Tool rounds the CLI agent may use |
| `NODIFYCTX_GRAPH_RECURSION_LIMIT` | LangGraph recursion cap (`0`, `none` or `unlimited` for effectively no cap) |
| `NODIFYCTX_SEMANTIC_CACHE_TTL_SECONDS` | In-process cache for `semantic_search` (default 30, `0` disables) |

Legacy `REPOCONTEXT_*` variables are still accepted.

## Status and roadmap

- Validated on a TypeScript/React repository: 453 entities and 337 relationships indexed, with relevant hits for React and TypeScript questions.
- Next: a retrieval benchmark comparing graph-guided retrieval with vector-only search and a grep baseline (hit@k, tool calls, tokens, latency).
- Graph tools address entities by name. When names collide, `inspect_code` returns the candidate files instead of guessing.

## Development

```bash
pip install -e ".[dev,mcp]"
ruff check .
pytest
```

CI runs both on Python 3.12 and 3.13.

## Troubleshooting

- **`Cannot reach Neo4j`**: start the stores with `docker compose up -d` and check `NODIFYCTX_NEO4J_URI`.
- **Agent prints raw `<tool_call>` text and stops**: the model's tool-calling format isn't fully compatible. A fallback parser handles the common case, but models with native tool calling behave better.
- **Timeouts**: raise `NODIFYCTX_MODEL_TIMEOUT_SECONDS` or `NODIFYCTX_MODEL_MAX_RETRIES`, or configure a fallback model.
- **`GraphRecursionError`**: raise `NODIFYCTX_GRAPH_RECURSION_LIMIT` (e.g. `200`).
- **Agent runs out of tool calls on broad questions**: raise `NODIFYCTX_MAX_TOOL_ITERATIONS` or ask something narrower.
- **Search returns nodes from another project**: the index predates per-repository filtering; re-index that repository once with `--rebuild`.

## License

[MIT](LICENSE)
