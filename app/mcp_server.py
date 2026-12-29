"""The MCP server: search_documents, ask, list_collections and list_skills, plus one prompt per skill.

The tool logic lives in app/mcp_tools.py; this file only describes the tools to MCP clients and
serves them over a transport.

    python -m app.mcp_server                       # stdio, for Claude Desktop, Cursor, VS Code
    python -m app.mcp_server --transport http      # Streamable HTTP at http://127.0.0.1:8765/mcp

The HTTP transport requires `Authorization: Bearer <MCP_HTTP_TOKEN>`. It refuses to start without
a token. With stdio, stdout carries the protocol, so everything we log goes to stderr.
"""
import argparse
import functools
import hmac
import logging
import sys
from typing import Annotated, Any

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.types import GetPromptResult, Prompt, PromptArgument, PromptMessage, TextContent
from pydantic import Field

from app import mcp_tools, tracing
from app.config import get_settings
from app.skills import Skill, get_registry

logger = logging.getLogger("rag.mcp")

INSTRUCTIONS = (
    "Searches and answers questions from a private document collection. Use search_documents to "
    "read the matching passages yourself, or ask to get a finished answer with citations. If an "
    "answer comes back refused, the documents do not contain it: say so and do not guess. Call "
    "list_collections first when you do not know which collection to use."
)
Collection = Annotated[str | None, Field(description=(
    'Collection name from list_collections. Leave empty for the default collection, or use "*" to search all.'))]
TopK = Annotated[int | None, Field(description="How many chunks to use, 1 to 20. Leave empty for the default.")]


async def _in_thread(func, /, *args, **kwargs):
    """The handlers block on the database, models and the LLM, so keep them off the event loop."""
    return await anyio.to_thread.run_sync(functools.partial(func, *args, **kwargs))


def skill_prompt_text(skill: Skill, question: str, collection: str | None) -> str:
    """What a client inserts into the chat when the user picks a skill."""
    steps = ["Answer the question below using the document tools (search_documents or ask). "
             "Use only what they return, cite each claim with its source label in square brackets, "
             "and if the documents do not contain the answer, say so instead of guessing."]
    where = collection or skill.collection
    if where:
        steps.append(f'Search the collection "{where}".')
    if skill.top_k:
        steps.append(f"Use top_k={skill.top_k}.")
    if skill.output_format:
        steps.append(f"Output format: {skill.output_format}")
    if skill.instructions:
        steps.append(f"Style instructions ({skill.name}):\n{skill.instructions}")
    return "\n\n".join(steps) + f"\n\nQuestion: {question}"


class RagServer(FastMCP):
    """FastMCP with prompts built from the skill folders on every request, so edits show at once."""

    async def list_prompts(self) -> list[Prompt]:
        return [
            Prompt(
                name=s.name,
                description=s.description,
                arguments=[
                    PromptArgument(name="question", description="The question to answer", required=True),
                    PromptArgument(name="collection", description="Collection to search (optional)", required=False),
                ],
            )
            for s in get_registry().skills()
        ]

    async def get_prompt(self, name: str, arguments: dict[str, Any] | None = None) -> GetPromptResult:
        skill = get_registry().get(name)
        if skill is None:
            known = ", ".join(s.name for s in get_registry().skills()) or "none"
            raise ValueError(f"Unknown prompt '{name}'. Available prompts: {known}.")
        args = arguments or {}
        question = (args.get("question") or "").strip()
        if not question:
            raise ValueError("The 'question' argument is required.")
        text = skill_prompt_text(skill, question, (args.get("collection") or "").strip() or None)
        return GetPromptResult(
            description=skill.description,
            messages=[PromptMessage(role="user", content=TextContent(type="text", text=text))],
        )


def build_server(host: str = "127.0.0.1", port: int = 8765) -> RagServer:
    server = RagServer("rag-assistant", instructions=INSTRUCTIONS, host=host, port=port, log_level="WARNING")

    @server.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
    async def search_documents(
        query: Annotated[str, Field(description="What to look for, as a question or keywords.")],
        collection: Collection = None,
        top_k: TopK = None,
                filters: Annotated[dict | None, Field(description=(
            'Optional. "source": one file name. "ingested_after": YYYY-MM-DD, only documents added on or after it.'))] = None,
    ) -> dict:
        """Find the passages of the documents that best match a query. Returns each chunk with its
        citation label (file and page), section heading and relevance score. No answer is written:
        read the chunks yourself and cite their labels."""
        return await _in_thread(mcp_tools.search_documents, query, collection, top_k, filters)

    @server.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
    async def ask(
        question: Annotated[str, Field(description="A complete question.")],
        collection: Collection = None,
        skill: Annotated[str | None, Field(description=(
            'Skill name from list_skills (changes the answer style), or "auto" to pick one. Leave empty for none.'))] = None,
        top_k: TopK = None,
    ) -> dict:
        """Get a finished answer written only from the documents, with citations. If the documents
        do not contain the answer, "refused" is true and the answer is "Not found in the documents."."""
        return await _in_thread(mcp_tools.ask, question, collection, skill, top_k)

    @server.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
    async def list_collections() -> dict:
        """List the document collections with their document and chunk counts, and the default one."""
        return await _in_thread(mcp_tools.list_collections)

    @server.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
    async def list_skills() -> dict:
        """List the skills that can be passed to ask, with their descriptions and settings."""
        return await _in_thread(mcp_tools.list_skills)

    return server


class BearerAuth:
    """Reject HTTP requests that do not carry the configured token. Plain ASGI, so streaming works."""

    def __init__(self, app, token: str):
        self.app, self._token = app, token.encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            header = dict(scope["headers"]).get(b"authorization", b"")
            scheme, _, given = header.partition(b" ")
            if scheme.lower() != b"bearer" or not hmac.compare_digest(given.strip(), self._token):
                body = b'{"error": "Missing or wrong bearer token. Send Authorization: Bearer <MCP_HTTP_TOKEN>."}'
                await send({"type": "http.response.start", "status": 401, "headers": [
                    (b"content-type", b"application/json"), (b"www-authenticate", b"Bearer"),
                    (b"content-length", str(len(body)).encode())]})
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


def http_app(server: FastMCP, token: str | None):
    """The Streamable HTTP application, behind token authentication."""
    if not token:
        raise SystemExit("MCP_HTTP_TOKEN is not set. Set it in .env (a long random string) to use the HTTP transport.")
    app = server.streamable_http_app()
    app.add_middleware(BearerAuth, token=token)
    return app


def _warm_up() -> None:
    from app.embeddings import embed_query

    embed_query("warm up")
    if get_settings().retrieval_mode == "rerank":
        from app import rerank

        rerank._load_model()


def main(argv: list[str] | None = None) -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Run the MCP server.")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default=settings.mcp_host)
    parser.add_argument("--port", type=int, default=settings.mcp_port)
    parser.add_argument("--warm-up", action="store_true", help="load the models before serving")
    args = parser.parse_args(argv)

    tracing.setup_logging(settings.log_level)  # stderr
    logging.basicConfig(level=settings.log_level, stream=sys.stderr)
    if args.warm_up:
        _warm_up()
    server = build_server(args.host, args.port)
    if args.transport == "stdio":
        server.run("stdio")
        return
    import uvicorn

    token = settings.mcp_http_token.get_secret_value() if settings.mcp_http_token else None
    logger.info("MCP over HTTP at http://%s:%s/mcp", args.host, args.port)
    uvicorn.run(http_app(server, token), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()