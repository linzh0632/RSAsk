"""The agent graph with a scripted model and the step-2 toy tool server, both in memory.

No API key and no model service: the model's replies are written out in advance, so each
test knows which tools get called. The real tools have their own tests.
"""

import time

import pytest
from langchain.messages import AIMessage, HumanMessage
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp.shared.memory import create_connected_server_and_client_session

from agent.graph import build_graph
from playground.toy_mcp import mcp as toy_server


class ScriptedModel(GenericFakeChatModel):
    """Replies with the given messages in turn; binding tools changes nothing."""

    def bind_tools(self, tools, **kwargs):
        return self


def call(name: str, call_id: str, **args) -> dict:
    """A tool call as the model writes it."""
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


async def ask(replies: list[AIMessage], *questions: str) -> list[dict]:
    """Ask the questions in one conversation; return the state after each answer."""
    model = ScriptedModel(messages=iter(replies))
    async with create_connected_server_and_client_session(toy_server) as session:
        tools = await load_mcp_tools(session)  # the adapter works in memory too
        graph = build_graph(model, tools, system_prompt="Use the tools.")
        config = {"configurable": {"thread_id": "t1"}, "recursion_limit": 10}
        return [
            await graph.ainvoke({"messages": [HumanMessage(question)]}, config)
            for question in questions
        ]


@pytest.mark.anyio
async def test_results_and_errors_go_back_to_the_model():
    replies = [
        AIMessage(
            "",
            tool_calls=[
                call("get_area", "c1", boxes=[[0, 0, 10, 20]]),
                call("get_area", "c2", boxes=[[10, 0, 0, 20]]),  # x_max < x_min
                call("no_such_tool", "c3"),  # a name the model made up
            ],
        ),
        AIMessage("The area is 200."),
    ]
    (state,) = await ask(replies, "area?")
    ok, failed, unknown = state["messages"][2:5]
    # Plain text for the model, not a list of content blocks.
    assert ok.status == "success" and '"total_area": 200.0' in ok.content
    assert failed.status == "error"
    assert failed.content.startswith("Error executing tool get_area: box 0")
    assert unknown.status == "error" and "get_area" in unknown.content
    assert state["messages"][-1].content == "The area is 200."
    assert state["llm_calls"] == 2


@pytest.mark.anyio
async def test_calls_in_one_turn_run_together_in_call_order():
    seconds = [0.6, 0.2, 0.4]  # so they finish in the order c1, c2, c0
    replies = [
        AIMessage(
            "",
            tool_calls=[
                call("sleep_async", f"c{i}", seconds=s) for i, s in enumerate(seconds)
            ],
        ),
        AIMessage("done"),
    ]
    started = time.perf_counter()
    (state,) = await ask(replies, "wait")
    # One after another would take 1.2 s; together, as long as the slowest.
    assert time.perf_counter() - started < 1.0
    results = state["messages"][2:5]
    assert [message.tool_call_id for message in results] == ["c0", "c1", "c2"]


@pytest.mark.anyio
async def test_follow_up_sees_the_conversation_so_far():
    replies = [AIMessage("first answer"), AIMessage("second answer")]
    _, state = await ask(replies, "first question", "follow-up")
    contents = [message.content for message in state["messages"]]
    assert contents == ["first question", "first answer", "follow-up", "second answer"]
    assert state["llm_calls"] == 2  # added up over the conversation
