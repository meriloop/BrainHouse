"""Exercise the optional MCP tools through a real stdio client."""

import asyncio
import sys
from contextlib import asynccontextmanager

import pytest


def test_mcp_round_trip(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    @asynccontextmanager
    async def connect(agent, *flags):
        params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-B",
                "-m",
                "brainhouse.mcp_server",
                "--root",
                str(tmp_path),
                "--agent",
                agent,
                *flags,
            ],
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            yield client

    async def check():
        async with connect("planner", "--allow-write") as client:
            assert (await client.call_tool("remember", {"text": "   "})).isError
            result = await client.call_tool("remember", {"text": "Pilot budget 12"})
            key = result.structuredContent["id"]
        async with connect("planner") as client:
            assert {t.name for t in (await client.list_tools()).tools} == {
                "recall",
                "run_pilot",
            }
            result = await client.call_tool("recall", {"query": "budget"})
            assert result.structuredContent["facts"] == [
                {"id": key, "text": "Pilot budget 12", "truncated": False}
            ]
            assert (await client.call_tool("recall", {"query": "budget", "limit": 11})).isError
            result = await client.call_tool("run_pilot", {"support": 12, "servers": 25})
            assert result.structuredContent["synthesis"] == "Invite 12 users."
        async with connect("observer") as client:
            result = await client.call_tool("recall", {"query": "budget"})
            assert result.structuredContent["facts"] == []

    asyncio.run(asyncio.wait_for(check(), timeout=60))
