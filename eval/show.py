"""Print a run's questions step by step, to see how each answer came about (week 6).

Run from the project root:
    python -m eval.show outputs/eval/smoke.jsonl          every question in the file
    python -m eval.show outputs/eval/run1.jsonl --wrong   only the ones answered wrong
    python -m eval.show outputs/eval/run1.jsonl --only 233
"""

import argparse
import json
from pathlib import Path

from eval.earth_bench import question_numbers, summary
from eval.score import (
    DATA,
    answer_key,
    extract_letter,
    gt_file_key,
    load_json,
    read_run,
)

SHOWN_CHARS = 300  # of each tool result, as agent/cli.py prints them


def one_line(text: str, limit: int | None = None) -> str:
    text = " ".join(text.split())
    return text if limit is None or len(text) <= limit else text[:limit] + "…"


def show(record: dict, key: str, file_key: str) -> list[str]:
    """One question: its summary against both keys, then each step at its time t."""
    verdict = "right" if extract_letter(record["answer"]) == key else "wrong"
    lines = [f"{summary(record)}; key {key} (GT file {file_key}), {verdict}"]
    for step in record["steps"]:
        t = f"{step['t']:7.2f}"
        match step["type"]:
            case "tool_call":
                args = json.dumps(step["args"], ensure_ascii=False)
                lines.append(f"{t}  -> {step['name']} {args}")
            case "tool_result":
                text = one_line(step["text"], SHOWN_CHARS)
                lines.append(f"{t}  <- {step['name']} {step['status']}: {text}")
            case "text" if step["final"]:
                lines.append(f"{t}  answer: {one_line(step['text'])}")
            case "text":
                lines.append(f"{t}  {one_line(step['text'])}")
    if record["error"]:
        lines.append(f"         error: {record['error']}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Show a run's questions step by step.")
    parser.add_argument("run", type=Path, help="a file from python -m eval.earth_bench")
    parser.add_argument(
        "--only", type=question_numbers, help="question numbers, such as 190,233"
    )
    parser.add_argument(
        "--wrong", action="store_true", help="only the questions answered wrong"
    )
    args = parser.parse_args()
    key = answer_key(load_json(DATA / "question.json"))
    file_key = gt_file_key(load_json(DATA / "extracted_tool_calls_GT.json"))
    for number, record in sorted(read_run(args.run)[1].items()):
        if args.only and number not in args.only:
            continue
        if args.wrong and extract_letter(record["answer"]) == key[number]:
            continue
        print("\n".join(show(record, key[number], file_key[number])), end="\n\n")


if __name__ == "__main__":
    main()
