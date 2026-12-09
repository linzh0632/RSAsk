"""Week 3, step 2: start toy_mcp.py as a subprocess and call its tools the way the agent will."""

import asyncio
import sys
import time
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

ROOT = Path(__file__).resolve().parents[1]

client = MultiServerMCPClient(
    {
        "toy": {
            "transport": "stdio",
            "command": sys.executable,  # the same Python as this script, so the same conda env
            "args": ["-m", "playground.toy_mcp"],
            "cwd": str(ROOT),
        }
    }
)


async def main() -> None:
    # One session for the whole run: get_tools() would start a new subprocess for every call.
    async with client.session("toy") as session:
        tools = {tool.name: tool for tool in await load_mcp_tools(session)}
        print(sorted(tools))

        call = {
            "type": "tool_call",
            "id": "call_1",
            "name": "get_area",
            "args": {"boxes": [[0, 0, 10, 20], [5, 5, 15, 15]]},
        }
        message = await tools["get_area"].ainvoke(
            call
        )  # a ToolCall in, a ToolMessage out
        print(
            type(message).__name__,
            message.status,
            repr(message.content),
            message.artifact,
        )

        bad = {**call, "id": "call_2", "args": {"boxes": [[10, 0, 0, 20]]}}
        message = await tools["get_area"].ainvoke(bad)
        print(type(message).__name__, message.status, repr(message.content))

        try:
            tools["get_area"].invoke(call)
        except NotImplementedError as error:
            print("sync invoke:", error)

        for name in ("sleep_sync", "sleep_async"):
            started = time.perf_counter()
            await asyncio.gather(
                *(tools[name].ainvoke({"seconds": 1}) for _ in range(3))
            )
            print(f"{name}: 3 calls at once took {time.perf_counter() - started:.1f} s")


asyncio.run(main())
