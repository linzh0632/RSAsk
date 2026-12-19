"""One question as a stream of typed steps, for the CLI and the backend (week 4).

LangGraph's message details (tool_calls, artifact, usage_metadata) appear only in this
file. The CLI prints the steps; the backend sends each one as a server-sent event whose
name is the step's type.
"""

import time
from collections.abc import AsyncIterator
from typing import Annotated, Literal

from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages import BaseMessage
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from tools.store import IMAGE_ID

RECURSION_LIMIT = 20  # graph steps per question; each round of tool calls takes two
IMAGES_ADDED = "Images added: "  # how a question names its new images
STOPPED = "Stopped before this tool finished."


class QuestionStep(BaseModel):
    """Only in a session's history; a live stream starts after the question."""

    type: Literal["question"] = "question"
    text: str
    image_ids: list[str]


class ThinkingStep(BaseModel):
    """DeepSeek's reasoning; only in thinking mode (python -m agent.cli --thinking)."""

    type: Literal["thinking"] = "thinking"
    text: str


class TextStep(BaseModel):
    type: Literal["text"] = "text"
    text: str
    final: bool  # True for the answer; False for words written before tool calls


class ToolCallStep(BaseModel):
    type: Literal["tool_call"] = "tool_call"
    id: str  # the model's tool call id; the result carries the same id
    name: str
    args: dict


class ToolResultStep(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    id: str
    name: str
    status: Literal["success", "error"]
    text: str  # what the model saw
    data: (
        dict | None
    )  # the structured result (result_id, count, overlay_id...); None on errors


class DoneStep(BaseModel):
    type: Literal["done"] = "done"
    seconds: float
    llm_calls: int
    input_tokens: int
    cached_tokens: int  # input tokens that hit DeepSeek's context cache
    output_tokens: int


class ErrorStep(BaseModel):
    """Made by the backend when run_question raises; the stream ends after it."""

    type: Literal["error"] = "error"
    error: Literal[
        "too_many_steps", "model_error", "tool_server_down", "internal_error"
    ]
    message: str


Step = Annotated[
    QuestionStep
    | ThinkingStep
    | TextStep
    | ToolCallStep
    | ToolResultStep
    | DoneStep
    | ErrorStep,
    Field(discriminator="type"),
]


def with_images(text: str, images: list[str]) -> str:
    """The question as the model reads it: the images added, a blank line, the text.

    Each image is its id, or its id and file name, as the CLI writes "img_... (a.jpg)".
    """
    if not images:
        return text
    return f"{IMAGES_ADDED}{', '.join(images)}\n\n{text}"


def steps_of(message: BaseMessage) -> list[Step]:
    """The steps one stored message stands for; live streams and histories use it."""
    if isinstance(message, HumanMessage):
        text, image_ids = message.text, []
        if text.startswith(IMAGES_ADDED):
            names, _, text = text.partition("\n\n")
            image_ids = IMAGE_ID.findall(names)
        return [QuestionStep(text=text, image_ids=image_ids)]
    if isinstance(message, ToolMessage):
        # langchain-mcp-adapters puts MCP's structuredContent here; the model never sees
        # the artifact, only the text. Errors and made-up tool names have none.
        artifact = message.artifact if isinstance(message.artifact, dict) else {}
        result = ToolResultStep(
            id=message.tool_call_id,
            name=message.name or "",
            status=message.status,
            text=message.text,
            data=artifact.get("structured_content"),
        )
        return [result]
    if isinstance(message, AIMessage):
        steps: list[Step] = []
        reasoning = message.additional_kwargs.get("reasoning_content")
        if reasoning:
            steps.append(ThinkingStep(text=reasoning))
        if message.text:
            steps.append(TextStep(text=message.text, final=not message.tool_calls))
        for call in message.tool_calls:
            steps.append(
                ToolCallStep(id=call["id"], name=call["name"], args=call["args"])
            )
        return steps
    return []  # system messages are not stored; nothing else comes up


async def close_unanswered_calls(graph: CompiledStateGraph, config: dict) -> bool:
    """Give each tool call of a question that stopped halfway an error result.

    A question stopped while its tools ran (client gone, too many steps, backend
    restarted) leaves tool calls without results, and DeepSeek then answers 400 to
    every later question in the session (week 4, step 2). True if any were closed.
    """
    snapshot = await graph.aget_state(config)
    messages = snapshot.values.get("messages", [])
    last = messages[-1] if messages else None
    if not isinstance(last, AIMessage) or not last.tool_calls:
        return False
    results = [
        ToolMessage(STOPPED, tool_call_id=call["id"], name=call["name"], status="error")
        for call in last.tool_calls
    ]
    # Written as the tool node, so the model comes next, as after real results.
    await graph.aupdate_state(config, {"messages": results}, as_node="tool_node")
    return True


async def run_question(
    graph: CompiledStateGraph,
    thread_id: str,
    question: str,
    recursion_limit: int = RECURSION_LIMIT,
) -> AsyncIterator[Step]:
    """Ask one question in a conversation; yield its steps, then a DoneStep.

    Errors are left to the caller: GraphRecursionError, openai.OpenAIError and
    anyio.ClosedResourceError are printed by the CLI and sent as an ErrorStep by the
    backend.
    """
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
    }
    await close_unanswered_calls(graph, config)
    started = time.perf_counter()
    llm_calls = input_tokens = cached_tokens = output_tokens = 0
    inputs = {"messages": [HumanMessage(question)]}
    # "updates": after each node, what it returned: the model's reply or the results.
    async for update in graph.astream(inputs, config, stream_mode="updates"):
        for change in update.values():
            for message in change["messages"]:
                if isinstance(message, AIMessage):
                    llm_calls += 1
                    usage = message.usage_metadata or {}
                    details = usage.get("input_token_details") or {}
                    input_tokens += usage.get("input_tokens") or 0
                    cached_tokens += details.get("cache_read") or 0
                    output_tokens += usage.get("output_tokens") or 0
                for step in steps_of(message):
                    yield step
    yield DoneStep(
        seconds=round(time.perf_counter() - started, 2),
        llm_calls=llm_calls,
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
    )
