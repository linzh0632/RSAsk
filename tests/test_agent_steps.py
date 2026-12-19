"""Steps from the agent graph, with a scripted model and the toy tools in memory."""

import asyncio

import pytest
from langchain.messages import AIMessage, HumanMessage

from agent.steps import (
    STOPPED,
    QuestionStep,
    TextStep,
    ToolCallStep,
    run_question,
    steps_of,
    with_images,
)
from tests.fakes import call, fake_agent, usage


async def collect(steps) -> list:
    return [step async for step in steps]


@pytest.mark.anyio
async def test_one_tool_round_gives_call_result_answer_done():
    replies = [
        AIMessage(
            "",
            tool_calls=[call("get_area", "c1", boxes=[[0, 0, 10, 20]])],
            usage_metadata=usage(100, 10),
        ),
        AIMessage("面积是 200。", usage_metadata=usage(150, 8, cached=100)),
    ]
    async with fake_agent(replies)() as agent:
        steps = await collect(run_question(agent.graph, "t1", "面积？"))
        snapshot = await agent.graph.aget_state({"configurable": {"thread_id": "t1"}})
    assert [step.type for step in steps] == ["tool_call", "tool_result", "text", "done"]
    assert steps[0] == ToolCallStep(
        id="c1", name="get_area", args={"boxes": [[0, 0, 10, 20]]}
    )
    result = steps[1]
    assert (result.id, result.status) == ("c1", "success")
    assert result.data == {"count": 1, "total_area": 200.0}  # structured, not text
    assert steps[2] == TextStep(text="面积是 200。", final=True)
    done = steps[3]
    assert (done.llm_calls, done.input_tokens, done.output_tokens) == (2, 250, 18)
    assert done.cached_tokens == 100
    # The stored messages give the same steps, after the question: a history is drawn
    # with the same code as a live stream.
    history = [step for m in snapshot.values["messages"] for step in steps_of(m)]
    assert history == [QuestionStep(text="面积？", image_ids=[]), *steps[:3]]


@pytest.mark.anyio
async def test_words_before_tool_calls_are_not_the_answer():
    replies = [
        AIMessage(
            "我先算面积。", tool_calls=[call("get_area", "c1", boxes=[[0, 0, 1, 1]])]
        ),
        AIMessage("面积是 1。"),
    ]
    async with fake_agent(replies)() as agent:
        steps = await collect(run_question(agent.graph, "t1", "面积？"))
    kinds = [(step.type, getattr(step, "final", None)) for step in steps]
    assert kinds == [
        ("text", False),
        ("tool_call", None),
        ("tool_result", None),
        ("text", True),
        ("done", None),
    ]


@pytest.mark.anyio
async def test_tool_errors_are_results_with_no_data():
    replies = [
        AIMessage(
            "",
            tool_calls=[
                call("get_area", "c1", boxes=[[10, 0, 0, 20]]),  # x_max < x_min
                call("no_such_tool", "c2"),  # a name the model made up
            ],
        ),
        AIMessage("两个都失败了。"),
    ]
    async with fake_agent(replies)() as agent:
        steps = await collect(run_question(agent.graph, "t1", "面积？"))
    failed, unknown = [step for step in steps if step.type == "tool_result"]
    assert (failed.status, failed.data) == ("error", None)
    assert failed.text.startswith("Error executing tool get_area")
    assert (unknown.status, unknown.data) == ("error", None)
    assert "get_area" in unknown.text  # the model is told the real names
    assert steps[-1].type == "done"  # the question still ends normally


@pytest.mark.anyio
async def test_a_question_stopped_halfway_is_closed_before_the_next():
    replies = [
        AIMessage("", tool_calls=[call("sleep_async", "s1", seconds=2)]),  # stopped
        AIMessage("新问题的回答。"),
    ]
    async with fake_agent(replies)() as agent:
        first = asyncio.create_task(collect(run_question(agent.graph, "t1", "等一下")))
        await asyncio.sleep(0.5)  # the tool is running
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        steps = await collect(run_question(agent.graph, "t1", "新问题"))
        snapshot = await agent.graph.aget_state({"configurable": {"thread_id": "t1"}})
    messages = snapshot.values["messages"]
    assert [message.type for message in messages] == [
        "human",
        "ai",
        "tool",
        "human",
        "ai",
    ]
    closed = messages[2]
    assert (closed.tool_call_id, closed.status, closed.text) == ("s1", "error", STOPPED)
    assert [step.type for step in steps] == ["text", "done"]


def test_the_images_line_comes_apart_again():
    ids = ["img_0123456789ab", "img_ba9876543210"]
    question = with_images("两张图有什么不同？", ids)
    assert question == f"Images added: {ids[0]}, {ids[1]}\n\n两张图有什么不同？"
    assert steps_of(HumanMessage(question)) == [
        QuestionStep(text="两张图有什么不同？", image_ids=ids)
    ]
    # The CLI adds the file name after each id.
    named = with_images("几架飞机？", ["img_0123456789ab (00008.jpg)"])
    assert steps_of(HumanMessage(named)) == [
        QuestionStep(text="几架飞机？", image_ids=["img_0123456789ab"])
    ]
    assert with_images("没有图", []) == "没有图"
