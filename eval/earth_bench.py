"""Run RSAsk on Earth-Bench's RGB questions, one JSON line per question (week 6).

Each question goes to a new session in the authors' autonomous-planning wording, with
RSAsk's own system prompt. Run from the project root, with Earth-Bench in
data/earth_bench, the SSH tunnel open and both model services up on the server:
    python -m eval.earth_bench --out outputs/eval/run1.jsonl [--only 190,233]
Questions already in the file are skipped, so the same command carries on after a
stop. Score the file with python -m eval.score.
"""

import argparse
import asyncio
import json
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from string import ascii_uppercase

import openai
from langchain.messages import AIMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from agent.runtime import Agent, open_agent
from agent.steps import DoneStep, TextStep, run_question, with_images
from eval.score import (
    DATA,
    NUMBERS,
    autonomous,
    extract_letter,
    kind_of,
    load_json,
    read_run,
    tagged,
)
from tools.store import ROOT, Store

# The authors' limit. A scene question has up to 12 images; looked at one by one they
# take 24 steps, more than RSAsk's own 20.
RECURSION_LIMIT = 50
# Week 6: answers that had worked out the right number sometimes tagged another
# option's letter, and one seems to have tagged an image's (the images are A.png,
# B.png...). Copying the chosen option first ties the letter to it.
ANSWER_FORMAT = (
    "This is a multiple-choice question. Work it out with the tools. End your answer "
    "with two lines: first the option you chose, copied from the list above with its "
    "letter; then <Answer>X<Answer>, where X is that option's letter, not an image's."
)
# What tools/server.py's post_json says when the SSH tunnel or a service is down.
UNREACHABLE = "service unreachable"


@dataclass
class Question:
    number: int
    kind: str
    text: str  # the autonomous-planning wording
    choices: list  # numbers in the scene questions, text in the rest
    images: list[Path]  # by file name: A.jpg, B.jpg... as the questions call them


def load_questions(numbers: list[int]) -> list[Question]:
    """The questions, with their images from data/earth_bench/images/questionN/."""
    questions = load_json(DATA / "question.json")
    loaded = []
    for n in numbers:
        item = questions[str(n)]
        folder = DATA / "images" / f"question{n}"
        images = sorted(p for p in folder.iterdir() if p.suffix in (".jpg", ".png"))
        text = autonomous(item)["question"]
        loaded.append(Question(n, kind_of(item), text, item["choices"], images))
    return loaded


def prompt(question: Question, image_ids: list[str]) -> str:
    """The authors' query with our image ids where they gave a data folder, then the
    answer format: "Images added: img_... (A.jpg), ...", the question, one choice a
    line as "A.3"."""
    names = [f"{i} ({path.name})" for i, path in zip(image_ids, question.images)]
    choices = "\n".join(f"{a}.{c}" for a, c in zip(ascii_uppercase, question.choices))
    return with_images(f"{question.text}\n{choices}\n\n{ANSWER_FORMAT}", names)


async def ask(agent: Agent, store: Store, question: Question) -> dict:
    """One question in a new session: its steps, each with t (seconds since it was
    asked), the answer and its letter, the time and the tokens.

    Too many steps and DeepSeek errors make the letter FAIL. Anything else, such as the
    tool server stopping, goes up and stops the run, and the question is not written.
    """
    image_ids = [store.add_image(p.read_bytes(), p.suffix) for p in question.images]
    session = uuid.uuid4().hex
    steps, answer, error, done = [], None, None, None
    started = time.perf_counter()
    try:
        async for step in run_question(
            agent.graph, session, prompt(question, image_ids), RECURSION_LIMIT
        ):
            if isinstance(step, DoneStep):
                done = step
                continue
            t = round(time.perf_counter() - started, 2)
            steps.append({"t": t, **step.model_dump()})
            if isinstance(step, TextStep) and step.final:
                answer = step.text
    except GraphRecursionError:
        error = f"stopped after {RECURSION_LIMIT} steps"
    except openai.OpenAIError as exc:  # DeepSeek: key, rate limit, network, 400
        error = f"{type(exc).__name__}: {exc}"
    if done is None:  # no tokens after an error, only the time
        usage = {"seconds": round(time.perf_counter() - started, 2)}
    else:
        usage = done.model_dump(exclude={"type"})
    return {
        "number": question.number,
        "kind": question.kind,
        "session": session,
        "answer": answer,
        "letter": extract_letter(answer),
        "error": error,
        "model": await served_model(agent.graph, session),
        **usage,
        "steps": steps,
    }


async def served_model(graph: CompiledStateGraph, session: str) -> str | None:
    """The model DeepSeek named in its last reply. On 12-21 that was deepseek-flash
    itself, so which version answered comes from DeepSeek's pricing page."""
    snapshot = await graph.aget_state({"configurable": {"thread_id": session}})
    for message in reversed(snapshot.values.get("messages", [])):
        if isinstance(message, AIMessage):
            return message.response_metadata.get("model_name")
    return None


def summary(record: dict) -> str:
    """A question in one line: its letter, time and calls, and anything to look into."""
    steps = record["steps"]
    calls = sum(s["type"] == "tool_call" for s in steps)
    failed = sum(s["type"] == "tool_result" and s["status"] == "error" for s in steps)
    parts = [f"{record['letter']} in {record['seconds']:.0f} s"]
    if record.get("llm_calls") is not None:  # not after an error
        parts.append(f"model calls {record['llm_calls']}")
    parts.append(f"tool calls {calls}" + (f" ({failed} failed)" if failed else ""))
    if record["answer"] and not tagged(record["answer"]):
        parts.append("no <Answer> tag")
    if record["error"]:
        parts.append(record["error"])
    return f"{record['number']} {record['kind']}: " + ", ".join(parts)


def service_down(record: dict) -> str | None:
    """The first tool error saying a model service was unreachable, if any: the answer
    then says more about the tunnel than about RSAsk."""
    for step in record["steps"]:
        if step["type"] == "tool_result" and UNREACHABLE in step["text"]:
            return step["text"]
    return None


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return done.stdout.strip()


def header() -> dict:
    """The line each start of a run writes first: which code ran."""
    return {
        "started": datetime.now().isoformat(timespec="seconds"),
        "commit": git("rev-parse", "--short", "HEAD"),
        "uncommitted": bool(git("status", "--porcelain")),
        "recursion_limit": RECURSION_LIMIT,
    }


async def main(out: Path, numbers: list[int]) -> None:
    answered = read_run(out)[1]
    todo = [q for q in load_questions(numbers) if q.number not in answered]
    if not todo:
        print(f"All {len(numbers)} questions are in {out} already.")
        return
    first = header()
    if first["uncommitted"]:
        print("Uncommitted changes: the commit in the file is not all that ran.")
    out.parent.mkdir(parents=True, exist_ok=True)
    store, stopped = Store(), None  # the tool server reads images from the same store
    async with open_agent() as agent:
        with out.open("a", encoding="utf-8") as file:
            file.write(json.dumps(first) + "\n")
            for count, question in enumerate(todo, 1):
                record = await ask(agent, store, question)
                if down := service_down(record):
                    stopped = f"Stopped; question {question.number} not saved: {down}"
                    break
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
                file.flush()  # a stop loses at most the question being asked
                print(f"[{count}/{len(todo)}] {summary(record)}")
    if stopped:
        sys.exit(stopped)


def question_numbers(text: str) -> list[int]:
    """--only 190,233: some of the 46 questions."""
    numbers = [int(n) for n in text.split(",")]
    if unknown := sorted(set(numbers) - set(NUMBERS)):
        raise argparse.ArgumentTypeError(f"not among the 46 questions: {unknown}")
    return numbers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RSAsk on Earth-Bench's RGB set.")
    parser.add_argument(
        "--out", type=Path, required=True, help="such as outputs/eval/run1.jsonl"
    )
    parser.add_argument(
        "--only",
        type=question_numbers,
        default=NUMBERS,
        help="question numbers, such as 190,233; all 46 by default",
    )
    args = parser.parse_args()
    try:
        asyncio.run(main(args.out, args.only))
    except KeyboardInterrupt:
        print("\nStopped; run the same command to carry on.")
