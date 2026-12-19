"""An agent with no API key and no model service, for the step and backend tests.

The model's replies are written out in advance and the tools are the week-3 toy tool
server, both in memory.
"""

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from langchain.messages import AIMessage
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp.shared.memory import create_connected_server_and_client_session

from agent.graph import build_graph
from agent.runtime import Agent
from playground.toy_mcp import mcp as toy_server


class ScriptedModel(GenericFakeChatModel):
    """Replies with the given messages in turn; binding tools changes nothing."""

    def bind_tools(self, tools, **kwargs):
        return self


def call(name: str, call_id: str, **args) -> dict:
    """A tool call as the model writes it."""
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def usage(input_tokens: int, output_tokens: int, cached: int = 0) -> dict:
    """usage_metadata as langchain-deepseek fills it in."""
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_token_details": {"cache_read": cached},
    }


def fake_agent(
    replies: list[AIMessage],
) -> Callable[[], AbstractAsyncContextManager[Agent]]:
    """An open_agent like agent.runtime's, with the replies and the toy tools."""

    @asynccontextmanager
    async def open_agent() -> AsyncIterator[Agent]:
        async with create_connected_server_and_client_session(toy_server) as session:
            tools = await load_mcp_tools(session)
            model = ScriptedModel(messages=iter(replies))
            graph = build_graph(model, tools, system_prompt="Use the tools.")
            yield Agent(graph, [tool.name for tool in tools])

    return open_agent
