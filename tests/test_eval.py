"""The week-6 evaluation: reading letters, the two answer keys, the original's scores,
and questions run with a scripted model and the toy tools. No API calls; the tests that
need Earth-Bench skip when data/earth_bench is not there."""

import json
import re
from pathlib import Path

import pytest
from langchain.messages import AIMessage

from eval.earth_bench import (
    ANSWER_FORMAT,
    RECURSION_LIMIT,
    Question,
    ask,
    load_questions,
    prompt,
    service_down,
)
from eval.score import (
    DATA,
    NUMBERS,
    answer_key,
    extract_letter,
    groups,
    gt_file_key,
    kind_of,
    ladder,
    load_json,
    official_numbers,
    original_letters,
    read_run,
    right,
    tagged,
)
from eval.show import show
from tests.fakes import call, fake_agent, usage
from tools.store import Store

needs_data = pytest.mark.skipif(
    not (DATA / "question.json").exists(), reason="Earth-Bench is not downloaded"
)


@pytest.mark.parametrize(
    ("text", "letter"),
    [
        ("Found 3 planes. <Answer>B<Answer>", "B"),
        ("<answer>c</answer>", "C"),
        ("<Answer>D</Answer>", "D"),
        ("选 B", "B"),
        ("答案是B", "UNKNOWN"),  # 是 and B are both word characters: no \b between
        ("Choose B, not A", "A"),  # untagged: the last lone letter
        ("Detection FAILED. <Answer>A<Answer>", "FAIL"),
        ("", "FAIL"),
        (None, "FAIL"),
        ("About 75 m", "UNKNOWN"),
    ],
)
def test_letters_are_read_as_the_authors_read_them(text, letter):
    assert extract_letter(text) == letter


def test_only_answers_with_the_tag_count_as_tagged():
    assert tagged("<Answer>B<Answer>") and tagged("<answer>b</answer>")
    assert not tagged("选 B") and not tagged(None)


def test_the_answer_comes_from_autonomous_planning_and_lists_are_unwrapped():
    def item(answer: str | list) -> dict:
        return {
            "evaluation": [
                {"type": "instruction following", "gt_answer": {"whitelist": "A"}},
                {"type": "autonomous planning", "gt_answer": {"whitelist": answer}},
            ]
        }

    questions = {"190": item("C"), "211": item(["D"])}
    assert answer_key(questions, [190, 211]) == {190: "C", 211: "D"}


def test_the_gt_file_is_read_by_number_not_by_position():
    # Like extracted_tool_calls_GT.json: questions 1-248 without 43.
    items = [
        {"question_index": f"question{n}", "final_answer": " B\n" if n == 190 else "A"}
        for n in range(1, 249)
        if n != 43
    ]
    key = gt_file_key(items)
    assert 43 not in key and key[44] == "A" and key[190] == "B"
    # The authors' slice from position 188 starts one question late.
    assert official_numbers(items) == list(range(190, 249))


def test_the_kind_comes_from_the_reference_solution_tools():
    def item(*tools: str) -> dict:
        calls = [{"function": {"name": tool}} for tool in tools]
        return {
            "dialogs": [{"role": "user"}, {"role": "assistant", "tool_calls": calls}]
        }

    assert kind_of(item("get_filelist", "MSCN")) == "scene"
    assert kind_of(item("SM3Det", "SAM2", "calculate_area")) == "segment"
    assert kind_of(item("SM3Det", "calculate_bbox_area")) == "detect"
    with pytest.raises(ValueError):
        kind_of(item("get_filelist"))


@needs_data
def test_the_original_scores_as_the_guide_says():
    assert [(ok, total) for _, ok, total in ladder()] == [
        (33, 59),  # the authors' own result file says 33 of 59
        (33, 60),
        (24, 46),
        (20, 46),
        (22, 46),
        (14, 26),
    ]
    questions = load_json(DATA / "question.json")
    key = answer_key(questions)
    file_key = gt_file_key(load_json(DATA / "extracted_tool_calls_GT.json"))
    letters = original_letters(polished=False)
    found = {
        group: (right(letters, key, numbers), len(numbers))
        for group, numbers in groups(questions, key, file_key).items()
    }
    assert found == {
        "scene": (11, 15),
        "count": (0, 7),
        "detect": (5, 14),
        "segment": (3, 3),
        "ground": (3, 7),
        "all": (22, 46),
        "agreed": (14, 26),
    }


@needs_data
def test_the_46_questions_load_with_their_images_in_order():
    questions = {q.number: q for q in load_questions(NUMBERS)}
    assert len(questions) == 46
    assert [p.name for p in questions[189].images] == [
        f"{c}.jpg" for c in "ABCDEFGHIJKL"
    ]
    assert [p.name for p in questions[233].images] == ["P1147.png"]
    assert questions[189].choices == [3, 2, 6, 5]


def test_the_prompt_names_the_images_and_letters_the_choices():
    question = Question(204, "count", "Sort.", [3, "A = B > C"], [Path("A.jpg")] * 2)
    text = prompt(question, ["img_000000000001", "img_000000000002"])
    assert text == (
        "Images added: img_000000000001 (A.jpg), img_000000000002 (A.jpg)\n\n"
        f"Sort.\nA.3\nB.A = B > C\n\n{ANSWER_FORMAT}"
    )


@pytest.mark.anyio
async def test_a_question_gives_timed_steps_the_answer_and_its_letter(tmp_path):
    images = [tmp_path / "A.jpg", tmp_path / "B.jpg"]
    for index, path in enumerate(images):
        path.write_bytes(b"image %d" % index)  # the toy tools never open them
    question = Question(204, "count", "Which has more?", ["A > B", "B > A"], images)
    replies = [
        AIMessage(
            "",
            tool_calls=[call("get_area", "c1", boxes=[[0, 0, 10, 20]])],
            usage_metadata=usage(100, 10),
        ),
        AIMessage(
            "A 更多。<Answer>A<Answer>", usage_metadata=usage(150, 8, cached=100)
        ),
    ]
    async with fake_agent(replies)() as agent:
        record = await ask(agent, Store(tmp_path / "store"), question)
        config = {"configurable": {"thread_id": record["session"]}}
        asked = (await agent.graph.aget_state(config)).values["messages"][0].text
    assert (record["number"], record["letter"], record["error"]) == (204, "A", None)
    assert record["answer"] == "A 更多。<Answer>A<Answer>"
    assert [s["type"] for s in record["steps"]] == ["tool_call", "tool_result", "text"]
    times = [s["t"] for s in record["steps"]]
    assert times == sorted(times)
    assert (record["llm_calls"], record["input_tokens"], record["cached_tokens"]) == (
        2,
        250,
        100,
    )
    assert re.fullmatch(r"[0-9a-f]{32}", record["session"])
    assert "(A.jpg), img_" in asked and asked.endswith(ANSWER_FORMAT)
    assert json.loads(json.dumps(record)) == record  # it fits on one JSON line


@pytest.mark.anyio
async def test_too_many_steps_is_a_fail_not_a_crash(tmp_path):
    image = tmp_path / "P0001.png"
    image.write_bytes(b"image")
    question = Question(233, "detect", "How far?", ["About 50", "About 75"], [image])
    # The model never stops calling tools; each round takes two steps.
    replies = [
        AIMessage("", tool_calls=[call("get_area", f"c{i}", boxes=[[0, 0, 1, 1]])])
        for i in range(RECURSION_LIMIT)
    ]
    async with fake_agent(replies)() as agent:
        record = await ask(agent, Store(tmp_path / "store"), question)
    assert (record["answer"], record["letter"]) == (None, "FAIL")
    assert record["error"] == f"stopped after {RECURSION_LIMIT} steps"
    assert record["seconds"] >= 0 and "llm_calls" not in record


def test_an_unreachable_service_is_found_in_the_tool_errors():
    down = (
        "SAM 3 service unreachable at http://127.0.0.1:8101: ConnectError; "
        "is the SSH tunnel open?"
    )
    steps = [
        {"type": "tool_call", "text": "ignored"},
        {"type": "tool_result", "status": "error", "text": "box 0 has x_max <= x_min"},
        {"type": "tool_result", "status": "error", "text": down},
    ]
    assert service_down({"steps": steps}) == down
    assert service_down({"steps": steps[:2]}) is None


def test_a_run_file_reads_back_its_headers_and_answers(tmp_path):
    path = tmp_path / "run1.jsonl"
    lines = [
        {"started": "2026-12-21T10:00:00", "commit": "fb1b674", "uncommitted": False},
        {"number": 190, "answer": "<Answer>C<Answer>"},
        {"number": 233, "answer": None},
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    headers, answers = read_run(path)
    assert headers == lines[:1] and sorted(answers) == [190, 233]
    assert read_run(tmp_path / "not_yet.jsonl") == ([], {})


def test_a_question_is_shown_step_by_step_against_both_keys():
    # Shortened from question 233 of the smoke run on 12-21.
    record = {
        "number": 233,
        "kind": "detect",
        "answer": "Detection failed, so I can't measure.\n\n<Answer>A</Answer>",
        "letter": "A",
        "error": None,
        "seconds": 10.7,
        "llm_calls": 2,
        "steps": [
            {
                "t": 0.44,
                "type": "text",
                "text": "I'll detect the planes.",
                "final": False,
            },
            {
                "t": 0.44,
                "type": "tool_call",
                "name": "detect_objects",
                "args": {"image_id": "img_4edd551bbb36", "category": "飞机"},
            },
            {
                "t": 0.53,
                "type": "tool_result",
                "name": "detect_objects",
                "status": "error",
                "text": "String should have\nat most 20000000 characters",
            },
            {
                "t": 10.7,
                "type": "text",
                "text": "Detection failed, so I can't measure.\n\n<Answer>A</Answer>",
                "final": True,
            },
        ],
    }
    assert show(record, "B", "B") == [
        "233 detect: A in 11 s, model calls 2, tool calls 1 (1 failed); "
        "key B (GT file B), wrong",
        "   0.44  I'll detect the planes.",
        '   0.44  -> detect_objects {"image_id": "img_4edd551bbb36", "category": "飞机"}',
        "   0.53  <- detect_objects error: String should have at most 20000000 characters",
        "  10.70  answer: Detection failed, so I can't measure. <Answer>A</Answer>",
    ]
