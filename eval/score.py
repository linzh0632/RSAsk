"""Score multiple-choice answers on Earth-Bench's RGB questions (week 6).

RSAsk and the original Earth-Agent go through the same rules: question.json's answers,
the authors' way of reading a letter out of an answer (evaluate/end_to_end.py), and no
GPT-4o polishing. Run from the project root, with Earth-Bench in data/earth_bench:
    python -m eval.score --original                    how each choice moves its score
    python -m eval.score outputs/eval/run1.jsonl ...   RSAsk's runs next to it
"""

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any

from tools.store import ROOT

DATA = ROOT / "data" / "earth_bench"  # downloaded by hand; data/ is git-ignored
# Earth-Agent's answers with DeepSeek-V3.1, autonomous planning.
ORIGINAL = DATA / "deepseek-V3_1_AP"
RGB = list(range(189, 249))
CHANGE = set(range(216, 226)) | set(range(242, 246))  # RSAsk has no change detection
NUMBERS = [n for n in RGB if n not in CHANGE]  # the 46 questions we compare on
KINDS = ["scene", "count", "detect", "segment", "ground"]
# The model tool a question's reference solution calls gives its kind. Segmentation
# questions call SM3Det too, so SAM2 is looked for before it.
KIND_BY_TOOL = [
    ("ChangeOS", "change"),
    ("MSCN", "scene"),
    ("InstructSAM", "count"),
    ("RemoteSAM", "ground"),
    ("SAM2", "segment"),
    ("SM3Det", "detect"),
]
# evaluate/end_to_end.py's patterns, tried in this order. Its lone letter is
# case-sensitive, and \b needs a non-word character beside the letter: "选 B" has one,
# "答案是B" has none, because Chinese characters are word characters.
TAGS = [
    re.compile(r"<Answer>([A-F])<Answer>", re.IGNORECASE),
    re.compile(r"<Answer>([A-F])</Answer>", re.IGNORECASE),
]
LONE_LETTER = re.compile(r"\b([A-F])\b")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_letter(text: str | None) -> str:
    """The authors' rules: FAIL for no answer or one that says FAIL, then a tagged
    letter, then the last lone A-F, else UNKNOWN."""
    if not text or "FAIL" in text:
        return "FAIL"
    for tag in TAGS:
        if match := tag.search(text):
            return match.group(1).upper()
    letters = LONE_LETTER.findall(text)
    return letters[-1] if letters else "UNKNOWN"


def tagged(text: str | None) -> bool:
    """Whether an answer has the <Answer> tag. Without it the last lone letter counts,
    and "B, not A" reads as A."""
    return bool(text) and any(tag.search(text) for tag in TAGS)


def number(question_id: str) -> int:
    """190 from "190" or "question190"."""
    return int(question_id.removeprefix("question"))


def autonomous(item: dict) -> dict:
    """A question's autonomous-planning entry: the task alone, the tools left to the
    model. The instruction-following entry spells the steps out."""
    return next(e for e in item["evaluation"] if e["type"] == "autonomous planning")


def kind_of(item: dict) -> str:
    """scene, count, detect, segment, ground or change: the model tool called in the
    question's reference solution (its dialogs)."""
    tools = {
        call["function"]["name"]
        for message in item["dialogs"]
        for call in message.get("tool_calls") or []
    }
    for tool, kind in KIND_BY_TOOL:
        if tool in tools:
            return kind
    raise ValueError(f"no model tool among {sorted(tools)}")


def answer_key(questions: dict, numbers: list[int] = RGB) -> dict[int, str]:
    """question.json's answers; a few are a letter in a list, such as ["D"]."""
    key = {}
    for n in numbers:
        answer = autonomous(questions[str(n)])["gt_answer"]["whitelist"]
        if isinstance(answer, list):
            (answer,) = answer
        key[n] = answer
    return key


def gt_file_key(items: list[dict]) -> dict[int, str]:
    """extracted_tool_calls_GT.json's answers by question number. It has no question 43
    (issue #11), so from there on an item's position is not its number."""
    return {
        number(item["question_index"]): (item["final_answer"] or "").strip()
        for item in items
    }


def official_numbers(items: list[dict]) -> list[int]:
    """The questions evaluate/end_to_end.py scores as RGB: the GT file from position 188
    on. With question 43 missing, that starts at 190, not 189."""
    return [number(item["question_index"]) for item in items[188:]]


def original_letters(polished: bool) -> dict[int, str]:
    """Earth-Agent's letters, from its own answers or from the ones GPT-4o polished,
    which the official score reads."""
    if polished:
        items = load_json(ORIGINAL / "results_summary_polished.json")
        # Read as evaluate/end_to_end.py reads them.
        texts = [i.get("final_answer") or i.get("polished_answer", "") for i in items]
    else:
        items = load_json(ORIGINAL / "results_summary.json")
        texts = [i["answer"] for i in items]
    return {number(i["question_id"]): extract_letter(t) for i, t in zip(items, texts)}


def read_run(path: Path) -> tuple[list[dict], dict[int, dict]]:
    """A run file's header lines, one per start, and its answers by question number."""
    headers, answers = [], {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if "number" in record:
                answers[record["number"]] = record
            else:
                headers.append(record)
    return headers, answers


def right(letters: dict[int, str], key: dict[int, str], numbers: list[int]) -> int:
    """How many of the questions got the key's letter; a missing answer is wrong."""
    return sum(letters.get(n) == key[n] for n in numbers)


def groups(
    questions: dict, key: dict[int, str], file_key: dict[int, str]
) -> dict[str, list[int]]:
    """The 46 questions by kind, all of them, and those where the two keys agree."""
    kinds = {n: kind_of(questions[str(n)]) for n in NUMBERS}
    found = {kind: [n for n in NUMBERS if kinds[n] == kind] for kind in KINDS}
    found["all"] = NUMBERS
    found["agreed"] = [n for n in NUMBERS if key[n] == file_key[n]]
    return found


def ladder() -> list[tuple[str, int, int]]:
    """The original's score from the official protocol to ours, one change a row:
    (what changed, right, questions)."""
    questions = load_json(DATA / "question.json")
    gt_items = load_json(DATA / "extracted_tool_calls_GT.json")
    key, file_key = answer_key(questions), gt_file_key(gt_items)
    polished, raw = original_letters(polished=True), original_letters(polished=False)
    official = official_numbers(gt_items)
    agreed = groups(questions, key, file_key)["agreed"]
    rows = [
        ("official: GT file, polished, by position", polished, file_key, official),
        ("by number: adds question 189", polished, file_key, RGB),
        ("without change detection", polished, file_key, NUMBERS),
        ("raw answers, not polished", raw, file_key, NUMBERS),
        ("question.json's answers, not the GT file's", raw, key, NUMBERS),
        ("only where the two answer keys agree", raw, key, agreed),
    ]
    return [
        (name, right(letters, answers, chosen), len(chosen))
        for name, letters, answers, chosen in rows
    ]


def table(runs: list[Path]) -> None:
    """Right answers by kind: the original, each run, and the runs' mean and range."""
    questions = load_json(DATA / "question.json")
    key = answer_key(questions)
    file_key = gt_file_key(load_json(DATA / "extracted_tool_calls_GT.json"))
    columns = {"original": original_letters(polished=False)}
    notes = []
    for path in runs:
        headers, answers = read_run(path)
        columns[path.stem] = {
            n: extract_letter(r["answer"]) for n, r in answers.items()
        }
        notes.append(run_note(path.stem, headers, answers))
    names = list(columns)
    if len(runs) > 1:
        names += ["mean", "range"]
    print(f"{'':8}{'n':>4}" + "".join(f"{name:>13}" for name in names))
    for group, numbers in groups(questions, key, file_key).items():
        counts = [right(letters, key, numbers) for letters in columns.values()]
        share = group in ("all", "agreed")
        cells = [f"{c} ({c / len(numbers):.1%})" if share else str(c) for c in counts]
        if len(runs) > 1:
            ours = counts[1:]
            cells += [f"{statistics.mean(ours):.1f}", f"{min(ours)}-{max(ours)}"]
        print(f"{group:8}{len(numbers):>4}" + "".join(f"{c:>13}" for c in cells))
    for note in notes:
        print(note)


def run_note(name: str, headers: list[dict], answers: dict[int, dict]) -> str:
    """What a run was and what to look at: its code, its model, missing questions,
    FAILs, and answers without the <Answer> tag."""
    commits = sorted({h["commit"] for h in headers})
    uncommitted = any(h["uncommitted"] for h in headers)
    changed = " with uncommitted changes" if uncommitted else ""
    models = sorted({r["model"] for r in answers.values() if r.get("model")})
    missing = [n for n in NUMBERS if n not in answers]
    fails = [n for n, r in answers.items() if extract_letter(r["answer"]) == "FAIL"]
    untagged = [
        n for n, r in answers.items() if r["answer"] and not tagged(r["answer"])
    ]
    return (
        f"{name}: commit {', '.join(commits)}{changed}; model {', '.join(models)}; "
        f"missing {missing or 'none'}; FAIL {fails or 'none'}; "
        f"no <Answer> tag {untagged or 'none'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score RSAsk's Earth-Bench runs next to the original Earth-Agent."
    )
    parser.add_argument(
        "runs", nargs="*", type=Path, help="JSONL files from python -m eval.earth_bench"
    )
    parser.add_argument(
        "--original",
        action="store_true",
        help="first show how each choice in the protocol moves the original's score",
    )
    args = parser.parse_args()
    if args.original:
        for name, ok, total in ladder():
            print(f"{name:50}{ok:>3}/{total} = {ok / total:.1%}")
        print()
    table(args.runs)


if __name__ == "__main__":
    main()
