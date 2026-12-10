from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")

from nodifyctx import mcp_server  # noqa: E402


def test_registers_the_code_graph_tools() -> None:
    names = {tool.name for tool in asyncio.run(mcp_server.mcp.list_tools())}

    assert names == {"semantic_search", "get_callers", "get_dependencies", "inspect_code", "index_repository"}


def test_tool_descriptions_are_not_empty() -> None:
    for tool in asyncio.run(mcp_server.mcp.list_tools()):
        assert tool.description and tool.description.strip()


@pytest.mark.parametrize(
    ("tool_name", "argument", "fake_result"),
    [
        ("semantic_search", "where is axios set up", [{"name": "setupAxios", "type": "function", "file": "api.ts"}]),
        ("get_callers", "setupAxios", ["bootstrap"]),
        ("get_dependencies", "bootstrap", ["setupAxios", "loadConfig"]),
        ("inspect_code", "setupAxios", {"name": "setupAxios", "file": "api.ts", "code": "..."}),
    ],
)
def test_tools_delegate_to_the_tool_layer(monkeypatch, tool_name, argument, fake_result) -> None:
    received: list[str] = []

    def fake(value: str):
        received.append(value)
        return fake_result

    monkeypatch.setattr(mcp_server.tools, tool_name, fake)

    assert getattr(mcp_server, tool_name)(argument) == fake_result
    assert received == [argument]


def test_tool_errors_surface_through_mcp(monkeypatch) -> None:
    def fail(_query: str):
        raise RuntimeError("Qdrant collection 'x' does not exist.")

    monkeypatch.setattr(mcp_server.tools, "semantic_search", fail)

    with pytest.raises(Exception, match="does not exist"):
        asyncio.run(mcp_server.mcp.call_tool("semantic_search", {"query": "anything"}))


def test_unreachable_neo4j_gets_an_actionable_message(monkeypatch) -> None:
    from neo4j.exceptions import ServiceUnavailable

    def unreachable(_name: str):
        raise ServiceUnavailable("Unable to retrieve routing information")

    monkeypatch.setattr(mcp_server.tools, "get_callers", unreachable)

    with pytest.raises(RuntimeError, match="docker compose up -d"):
        mcp_server.get_callers("main")


def test_index_repository_indexes_served_repo_and_resets_runtime(monkeypatch, tmp_path: Path) -> None:
    calls: dict[str, object] = {}

    class FakeBuilder:
        config = SimpleNamespace(repository_path=str(tmp_path))

        def index_repository(self, repository_path, *, rebuild=False):
            calls["index"] = (repository_path, rebuild)
            return {"entities_indexed": 3, "relationships_indexed": 2}

    monkeypatch.setattr(mcp_server.tools, "get_builder", lambda: FakeBuilder())
    monkeypatch.setattr(mcp_server.tools, "close_runtime", lambda: calls.setdefault("closed", True))

    summary = mcp_server.index_repository(rebuild=True)

    assert summary == {"entities_indexed": 3, "relationships_indexed": 2}
    assert calls["index"] == (str(tmp_path), True)
    assert calls["closed"] is True


def test_configure_sets_repository_and_collection(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("NODIFYCTX_REPOSITORY_PATH", raising=False)
    monkeypatch.delenv("NODIFYCTX_COLLECTION_ID", raising=False)

    resolved = mcp_server.configure(str(tmp_path), "my_repo")

    assert resolved == str(tmp_path.resolve())
    assert mcp_server.os.environ["NODIFYCTX_REPOSITORY_PATH"] == resolved
    assert mcp_server.os.environ["NODIFYCTX_COLLECTION_ID"] == "my_repo"


def test_configure_falls_back_to_environment(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("NODIFYCTX_REPOSITORY_PATH", str(tmp_path))

    assert mcp_server.configure(None) == str(tmp_path.resolve())
