"""Ask the agent about images in the terminal (week 3, step 5).

The tools run in a tool-server subprocess, started once for the whole run. Run from the
project root, with the SSH tunnel open and the SAM 3 service up on the server:
    python -m agent.cli [--thinking]
    > /image data/sam3_test/images/00008.jpg
    > 图里有几架飞机？
/new starts a new conversation; /quit or Ctrl-D exits.
"""

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

import anyio
import openai
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain_core.language_models import BaseChatModel
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from mcp.shared.exceptions import McpError

from agent.graph import build_graph
from tools.store import ROOT, Store

RECURSION_LIMIT = 20  # graph steps per question; each round of tool calls takes two
SHOWN_CHARS = 300  # how much of each tool result to print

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


def build_model(thinking: bool) -> BaseChatModel:
    """DeepSeek as in week 1; thinking stays off unless --thinking (week 1, step 4)."""
    return init_chat_model(
        model="deepseek:deepseek-flash",
        api_key=os.environ["OPENAI_API_KEY"],
        api_base=os.environ["OPENAI_BASE_URL"],
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
    )


async def main(thinking: bool) -> None:
    load_dotenv(ROOT / ".env")
    model = build_model(thinking)
    try:
        # One tool server for the whole run; client.get_tools() starts one per call.
        async with client.session("rsask") as session:
            tools = await load_mcp_tools(session)
            print("Tools:", ", ".join(tool.name for tool in tools))
            print("Add an image with /image PATH, then ask. /new, /quit.")
            await chat(build_graph(model, tools))
    except* McpError:
        # anyio task groups wrap errors in an ExceptionGroup, hence except*. The tool
        # server's own error is printed above it: the subprocess writes to our stderr.
        print("The tool server did not start; run python -m tools.server to see why.")


async def chat(graph: CompiledStateGraph) -> None:
    """Read commands and questions until /quit; one thread_id per conversation."""
    store = Store()
    thread_id = str(uuid.uuid4())
    added: list[str] = []  # images added since the last question, named in the next one
    while True:
        try:
            # input() blocks; in a thread it leaves the event loop free.
            line = (await asyncio.to_thread(input, "> ")).strip()
        except EOFError:  # Ctrl-D
            return
        if line == "/quit":
            return
        if line == "/new":
            thread_id, added = str(uuid.uuid4()), []
            print("New conversation; add the images again with /image.")
        elif line.startswith("/image"):
            image = add_image(store, Path(line.removeprefix("/image").strip()))
            if image:
                added.append(image)
        elif line.startswith("/"):
            print("Commands: /image PATH, /new, /quit")
        elif line:
            question = f"Images added: {', '.join(added)}\n\n{line}" if added else line
            added = []
            try:
                await ask(graph, thread_id, question)
            except GraphRecursionError:
                print(f"Stopped after {RECURSION_LIMIT} steps; /new starts over.")
            except openai.OpenAIError as error:  # DeepSeek: key, rate limit, network
                print(f"DeepSeek error: {error}")
            except anyio.ClosedResourceError:  # the tool server process has exited
                print("The tool server stopped; restart python -m agent.cli.")
                return


def add_image(store: Store, path: Path) -> str | None:
    """Store an image file; return how the next question names it."""
    if not path.is_file():
        print(f"No file at {path}")
        return None
    try:
        image_id = store.add_image(path.read_bytes(), path.suffix)
    except ValueError as error:  # a file suffix the store does not take
        print(error)
        return None
    print(f"Added {image_id} ({path.name}); it goes with your next question.")
    return f"{image_id} ({path.name})"


async def ask(graph: CompiledStateGraph, thread_id: str, question: str) -> None:
    """Run one question and print each step as week 1 did: the tool calls, the tool
    results, the answer, then the time, the model calls and the tokens."""
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
    }
    started = time.perf_counter()
    calls = input_tokens = output_tokens = 0
    inputs = {"messages": [HumanMessage(question)]}
    async for update in graph.astream(inputs, config, stream_mode="updates"):
        for node, change in update.items():
            for message in change["messages"]:
                if node == "tool_node":
                    shown = message.content[:SHOWN_CHARS]
                    print(f"  <- {message.name} {message.status}: {shown}")
                    continue
                calls += 1
                usage = message.usage_metadata or {}
                input_tokens += usage.get("input_tokens", 0)
                output_tokens += usage.get("output_tokens", 0)
                reasoning = message.additional_kwargs.get("reasoning_content")
                if reasoning:
                    print(f"  (thinking) {reasoning[:SHOWN_CHARS]}")
                if message.text:
                    print(message.text)
                for call in message.tool_calls:
                    args = json.dumps(call["args"], ensure_ascii=False)
                    print(f"  -> {call['name']} {args}")
    elapsed = time.perf_counter() - started
    print(
        f"  [{elapsed:.1f} s, {calls} model calls, tokens {input_tokens} in, "
        f"{output_tokens} out]"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask the agent about images.")
    parser.add_argument(
        "--thinking", action="store_true", help="DeepSeek thinking mode"
    )
    args = parser.parse_args()
    try:
        asyncio.run(main(args.thinking))
    except KeyboardInterrupt:
        # At the "> " prompt, Ctrl-C exits only after Enter: asyncio.run waits for the
        # thread running input(), and a thread cannot be stopped.
        print()
