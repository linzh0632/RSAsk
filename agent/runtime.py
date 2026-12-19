"""DeepSeek and the tool server, opened once for the CLI or the backend (week 4).

The CLI's main() and the backend's lifespan both use open_agent(). The tests pass their
own, with a scripted model and the toy tools.
"""

import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph.state import CompiledStateGraph

from agent.graph import build_graph
from tools.store import ROOT

client = MultiServerMCPClient(
    {
        "rsask": {
            "transport": "stdio",
            "command": sys.executable,  # the same Python, so the same conda env
            "args": ["-m", "tools.server"],
            "cwd": str(ROOT),
        }
    }
)


def build_model(thinking: bool = False) -> BaseChatModel:
    """DeepSeek as in week 1; thinking stays off unless asked for (week 1, step 4)."""
    return init_chat_model(
        model="deepseek:deepseek-flash",
        api_key=os.environ["OPENAI_API_KEY"],
        api_base=os.environ["OPENAI_BASE_URL"],
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
    )


@dataclass
class Agent:
    graph: CompiledStateGraph
    tools: list[str]  # tool names, for the CLI's first line and GET /health


@asynccontextmanager
async def open_agent(thinking: bool = False) -> AsyncIterator[Agent]:
    """Start the tool server and build the graph; stop the tool server on exit.

    One tool server for the whole run; client.get_tools() would start one per call.
    """
    load_dotenv(ROOT / ".env")
    model = build_model(thinking)  # a missing key fails here, before any subprocess
    async with client.session("rsask") as session:
        tools = await load_mcp_tools(session)
        yield Agent(build_graph(model, tools), [tool.name for tool in tools])
