"""Week 4, step 2: what the checkpointer keeps, and a question stopped halfway.

No API key and no model service: the week-3 scripted model and toy tools, both in
memory. From the project root: python -m playground.memory_lab
"""

import asyncio

from langchain.messages import AIMessage, HumanMessage, ToolMessage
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
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def show(messages: list) -> None:
    for message in messages:
        note = ""
        if isinstance(message, AIMessage) and message.tool_calls:
            note = f"  calls {[c['id'] for c in message.tool_calls]}"
        if isinstance(message, ToolMessage):
            note = f"  answers {message.tool_call_id}, {message.status}"
        print(f"     {message.type:5} {message.text[:30]!r}{note}")


async def stop_halfway(graph, config: dict) -> None:
    """Ask a question whose tool takes 2 s, and cancel it after 0.5 s."""
    question = {"messages": [HumanMessage("wait")]}
    task = asyncio.create_task(graph.ainvoke(question, config))
    await asyncio.sleep(0.5)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


async def main() -> None:
    replies = [
        AIMessage("", tool_calls=[call("get_area", "a1", boxes=[[0, 0, 10, 20]])]),
        AIMessage("The area is 200."),
        AIMessage("", tool_calls=[call("sleep_async", "b1", seconds=2)]),  # stopped
        AIMessage("Answer to the new question."),
        AIMessage("", tool_calls=[call("sleep_async", "c1", seconds=2)]),  # stopped
        AIMessage("Answer after the repair."),
    ]
    model = ScriptedModel(messages=iter(replies))
    async with create_connected_server_and_client_session(toy_server) as session:
        tools = await load_mcp_tools(session)
        graph = build_graph(model, tools, system_prompt="Use the tools.")

        print("1. A thread nobody has used")
        snapshot = await graph.aget_state({"configurable": {"thread_id": "nobody"}})
        print(
            f"   values {snapshot.values} | next {snapshot.next}"
            f" | created_at {snapshot.created_at}"
        )

        print("2. One question, one tool call: every checkpoint, newest first")
        config = {"configurable": {"thread_id": "a"}}
        await graph.ainvoke({"messages": [HumanMessage("area?")]}, config)
        async for snapshot in graph.aget_state_history(config):
            meta, count = snapshot.metadata, len(snapshot.values.get("messages", []))
            print(
                f"   step {meta['step']:2}  {meta['source']:5}  {count} messages"
                f"  next {snapshot.next}"
            )
        state = await graph.aget_state(config)
        print("   llm_calls", state.values["llm_calls"])
        print("   artifact of the tool result:", state.values["messages"][2].artifact)

        print("3. Stopped while the tool runs, then a new question")
        config = {"configurable": {"thread_id": "b"}}
        await stop_halfway(graph, config)
        print("   next after stopping:", (await graph.aget_state(config)).next)
        await graph.ainvoke({"messages": [HumanMessage("new question")]}, config)
        show((await graph.aget_state(config)).values["messages"])

        print("4. Stopped again, repaired before the new question")
        config = {"configurable": {"thread_id": "c"}}
        await stop_halfway(graph, config)
        last = (await graph.aget_state(config)).values["messages"][-1]
        results = [
            ToolMessage(
                "Stopped before this tool finished.",
                tool_call_id=c["id"],
                name=c["name"],
                status="error",
            )
            for c in last.tool_calls
        ]
        await graph.aupdate_state(config, {"messages": results}, as_node="tool_node")
        print("   next after the repair:", (await graph.aget_state(config)).next)
        await graph.ainvoke({"messages": [HumanMessage("new question")]}, config)
        show((await graph.aget_state(config)).values["messages"])


if __name__ == "__main__":
    asyncio.run(main())
