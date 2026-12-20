"""The agent loop: week 1's LangGraph loop made async, with tools from an MCP server.

The shape is the same as playground/graph_loop.py: a model node, a tool node and a
conditional edge between them. The model and the tools are passed in: the CLI gives
DeepSeek and the tool server's tools; the tests give a scripted model and toy tools.
"""

import asyncio
import operator
from typing import Annotated

from langchain.messages import SystemMessage, ToolCall, ToolMessage
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph

# The draft in the week-3 guide, step 5, plus two rules from the step 7 acceptance:
# a ground resolution stays with its image; extremes come from box_geometry, and the
# overlay matches the answer. Since week 5 the web page shows each overlay, so the
# answer no longer gives its path.
SYSTEM_PROMPT = """You answer questions about remote sensing images. Images are
referred to by id, such as img_0123456789ab; the user's messages say which images
were added.
- Counts, positions, distances and areas must come from tool results. Never estimate
  them by looking at the image.
- Pass result_id values from one tool to the next instead of copying boxes. For a
  follow-up about objects already found, reuse their result_id; do not detect again.
- Distances and areas are in pixels unless the user gives the ground resolution in
  meters per pixel. That resolution holds only for the image it was given for: for
  any other image, answer in pixels and do not offer meters. For meters, call
  box_geometry with gsd instead of converting numbers yourself. Images are north-up:
  west is left, north is top.
- When a tool says counts are not reliable, or that finding none does not mean there
  are none, say so in the answer.
- When a tool fails, say what failed; never make up a result.
- Decide which objects answer the question before drawing, and draw last. The
  indices in the answer must be the ones in the overlay; if you change your mind,
  draw again. For leftmost, at the bottom and the like, take the object from
  box_geometry's extremes instead of comparing numbers yourself; when by_edge and
  by_center differ, say so.
- Answer in Chinese, briefly. When you drew an overlay, say which objects it shows;
  the user sees it next to your answer, so don't give its path."""


class State(MessagesState):
    llm_calls: Annotated[int, operator.add]  # added up over the whole conversation


def text_of(content: str | list) -> str:
    """Join the text blocks of a tool result: the model gets plain text, not a list.

    langchain-deepseek would json.dumps the list, escaping the quotes, the newlines and
    every Chinese character.
    """
    if isinstance(content, str):
        return content
    return "\n".join(block["text"] for block in content if block.get("type") == "text")


def build_graph(
    model: BaseChatModel, tools: list[BaseTool], system_prompt: str = SYSTEM_PROMPT
) -> CompiledStateGraph:
    """The agent for one tool server; each conversation is a thread_id in the config."""
    model_with_tools = model.bind_tools(tools)
    tools_by_name = {tool.name: tool for tool in tools}

    async def llm_call(state: State) -> dict:
        messages = [SystemMessage(system_prompt), *state["messages"]]
        response = await model_with_tools.ainvoke(messages)
        return {"messages": [response], "llm_calls": 1}

    async def run_tool(call: ToolCall) -> ToolMessage:
        tool = tools_by_name.get(call["name"])
        if tool is None:  # the model made up a name; tell it the real ones
            names = ", ".join(tools_by_name)
            return ToolMessage(
                f"no tool named {call['name']}; the tools are {names}",
                tool_call_id=call["id"],
                name=call["name"],
                status="error",
            )
        # A ToolCall in, a ToolMessage out; MCP tools have no sync invoke. A tool's own
        # error comes back with status="error"; a dead tool server raises instead.
        message = await tool.ainvoke(call)
        message.content = text_of(message.content)
        return message

    async def tool_node(state: State) -> dict:
        calls = state["messages"][-1].tool_calls
        # Several calls in one turn run at the same time; gather returns the results in
        # call order, whichever finishes first.
        messages = await asyncio.gather(*(run_tool(call) for call in calls))
        return {"messages": list(messages)}

    def should_continue(state: State) -> str:
        return "tool_node" if state["messages"][-1].tool_calls else END

    return (
        StateGraph(State)
        .add_node("llm_call", llm_call)
        .add_node("tool_node", tool_node)
        .add_edge(START, "llm_call")
        .add_conditional_edges("llm_call", should_continue, ["tool_node", END])
        .add_edge("tool_node", "llm_call")
        .compile(checkpointer=InMemorySaver())  # keeps each conversation's messages
    )
