"""Ask the agent about images in the terminal (week 3, step 5; steps since week 4).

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
import uuid
from pathlib import Path

import anyio
import openai
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from mcp.shared.exceptions import McpError

from agent.runtime import open_agent
from agent.steps import (
    RECURSION_LIMIT,
    DoneStep,
    TextStep,
    ThinkingStep,
    ToolCallStep,
    ToolResultStep,
    run_question,
    with_images,
)
from tools.store import Store

SHOWN_CHARS = 300  # how much of each tool result to print


async def main(thinking: bool) -> None:
    try:
        async with open_agent(thinking) as agent:
            print("Tools:", ", ".join(agent.tools))
            print("Add an image with /image PATH, then ask. /new, /quit.")
            await chat(agent.graph)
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
            question, added = with_images(line, added), []
            try:
                await ask(graph, thread_id, question)
            except GraphRecursionError:
                # The next question first closes the unanswered tool calls.
                print(f"Stopped after {RECURSION_LIMIT} steps; you can ask on.")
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
    """Run one question and print its steps as week 3 did: the tool calls, the tool
    results, the answer, then the time, the model calls and the tokens."""
    async for step in run_question(graph, thread_id, question):
        match step:
            case ThinkingStep():
                print(f"  (thinking) {step.text[:SHOWN_CHARS]}")
            case TextStep():
                print(step.text)
            case ToolCallStep():
                args = json.dumps(step.args, ensure_ascii=False)
                print(f"  -> {step.name} {args}")
            case ToolResultStep():
                print(f"  <- {step.name} {step.status}: {step.text[:SHOWN_CHARS]}")
            case DoneStep():
                print(
                    f"  [{step.seconds:.1f} s, {step.llm_calls} model calls, tokens "
                    f"{step.input_tokens} in ({step.cached_tokens} cached), "
                    f"{step.output_tokens} out]"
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
