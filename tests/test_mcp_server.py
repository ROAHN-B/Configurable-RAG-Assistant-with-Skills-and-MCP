"""The MCP server wiring: schemas, error reporting, skill prompts and HTTP token authentication."""
import asyncio
import json

import pytest
from mcp.shared.exceptions import McpError
from mcp.shared.memory import create_connected_server_and_client_session
from starlette.testclient import TestClient

from app import mcp_server, mcp_tools
from app.skills import SkillRegistry


@pytest.fixture
def registry(monkeypatch, tmp_path):
    folder = tmp_path / "skills" / "brief"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "---\nname: brief\ndescription: Use for short answers.\ncollection: legal\ntop_k: 3\n---\nBe brief.\n",
        encoding="utf-8")
    reg = SkillRegistry(tmp_path / "skills")
    monkeypatch.setattr(mcp_server, "get_registry", lambda: reg)
    return reg


def run(coro_func):
    return asyncio.run(coro_func())


def with_client(check):
    async def go():
        async with create_connected_server_and_client_session(mcp_server.build_server()._mcp_server) as client:
            return await check(client)
    return run(go)


def test_the_four_tools_are_listed_with_descriptions_and_schemas():
    tools = with_client(lambda c: c.list_tools()).tools
    by_name = {t.name: t for t in tools}
    assert set(by_name) == {"search_documents", "ask", "list_collections", "list_skills"}
    assert all(t.description for t in tools)
    assert by_name["search_documents"].inputSchema["required"] == ["query"]
    assert by_name["ask"].inputSchema["required"] == ["question"]
    assert "description" in by_name["ask"].inputSchema["properties"]["skill"]


def test_tool_calls_reach_the_handlers_in_a_worker_thread(monkeypatch):
    seen = {}

    def fake(query, collection, top_k, filters):
        seen.update(query=query, collection=collection, top_k=top_k, filters=filters)
        return {"query": query, "count": 0, "results": []}

    monkeypatch.setattr(mcp_tools, "search_documents", fake)

    async def check(client):
        return await client.call_tool("search_documents", {"query": "rrf", "top_k": 3, "filters": {"source": "a.pdf"}})

    result = with_client(check)
    assert not result.isError and json.loads(result.content[0].text)["count"] == 0
    assert seen == {"query": "rrf", "collection": None, "top_k": 3, "filters": {"source": "a.pdf"}}


def test_a_tool_error_reaches_the_client_with_the_helpful_message(monkeypatch):
    monkeypatch.setattr(mcp_tools, "db_list_collections", lambda: [{"name": "demo"}])

    async def check(client):
        return await client.call_tool("search_documents", {"query": "q", "collection": "nope"})

    result = with_client(check)
    assert result.isError
    assert "Unknown collection 'nope'" in result.content[0].text and "demo" in result.content[0].text


def test_a_missing_required_argument_is_an_error_not_a_crash():
    result = with_client(lambda c: c.call_tool("ask", {}))
    assert result.isError


def test_each_skill_is_a_prompt(registry):
    prompts = with_client(lambda c: c.list_prompts()).prompts
    assert [p.name for p in prompts] == ["brief"]
    assert [a.name for a in prompts[0].arguments] == ["question", "collection"]

    async def check(client):
        return await client.get_prompt("brief", {"question": "What is RRF?"})

    text = with_client(check).messages[0].content.text
    assert "Be brief." in text and 'collection "legal"' in text and "top_k=3" in text
    assert text.endswith("Question: What is RRF?")


def test_prompts_follow_edits_without_a_restart(registry, tmp_path):
    assert [p.name for p in with_client(lambda c: c.list_prompts()).prompts] == ["brief"]
    folder = tmp_path / "skills" / "plain"
    folder.mkdir()
    (folder / "SKILL.md").write_text("---\nname: plain\ndescription: Plain.\n---\nBe plain.\n", encoding="utf-8")
    assert [p.name for p in with_client(lambda c: c.list_prompts()).prompts] == ["brief", "plain"]


def test_unknown_prompt_and_missing_question_are_rejected(registry):
    async def check(client):
        with pytest.raises(McpError, match="Unknown prompt 'poetry'.*brief"):
            await client.get_prompt("poetry", {"question": "q"})
        with pytest.raises(McpError, match="question"):
            await client.get_prompt("brief", {"question": " "})

    with_client(check)


# ---- HTTP authentication ----------------------------------------------------------------

def test_http_refuses_to_start_without_a_token():
    with pytest.raises(SystemExit, match="MCP_HTTP_TOKEN"):
        mcp_server.http_app(mcp_server.build_server(), None)


def test_http_requests_need_the_right_bearer_token():
    app = mcp_server.http_app(mcp_server.build_server(), "s3cret")
    with TestClient(app) as client:  # the context manager starts the MCP session manager
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic s3cret"}, {"Authorization": "Bearer"}):
            response = client.post("/mcp", headers=headers, json={})
            assert response.status_code == 401 and response.headers["www-authenticate"] == "Bearer"
        # With the token the request reaches the MCP layer, which has its own opinion about this body.
        ok = client.post("/mcp", headers={"Authorization": "Bearer s3cret"}, json={})
        assert ok.status_code != 401