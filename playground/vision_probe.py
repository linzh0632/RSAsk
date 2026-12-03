"""Probe DeepSeek vision on remote-sensing images (week 1, step 6).

Run from anywhere, for example:
    python playground/vision_probe.py one data/vision_test/overlays/00008_vehicle.png "图上框出来的都是车吗？"
    python playground/vision_probe.py describe --images data/vision_test/images
    python playground/vision_probe.py count --repeats 3
    python playground/vision_probe.py count --detail low --only 00002 00007 00013
    python playground/vision_probe.py facility
Results are written to outputs/vision_test/<task>.csv.
"""

import argparse
import base64
import csv
import json
import mimetypes
import os
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage

ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = ROOT / "data/sam3_test"  # step-5 test images with DIOR labels
FACILITY_DIR = ROOT / "data/vision_test"  # facility images picked in step 5
OUTPUT_DIR = ROOT / "outputs/vision_test"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

DESCRIBE_QUESTIONS = [
    "这是什么类型的场景？用一句话回答，不要猜具体地名。",
    "图里有哪些目标？只列类别，不用数数。",
]
COUNT_QUESTIONS = {  # DIOR class -> question
    "ship": "图上有几艘船？只回答一个阿拉伯数字。",
    "airplane": "图上有几架飞机？只回答一个阿拉伯数字。",
    "vehicle": "图上有几辆车？只回答一个阿拉伯数字。",
    "storagetank": "图上有几个储罐？只回答一个阿拉伯数字。",
}
FACILITIES = {  # DIOR class -> name used in the question and the JSON keys
    "airport": "机场",
    "golffield": "高尔夫球场",
    "trainstation": "火车站",
    "Expressway-toll-station": "高速收费站",
    "Expressway-Service-area": "高速服务区",
}
FACILITY_QUESTION = (
    f"图里有没有下面这些设施：{'、'.join(FACILITIES.values())}。"
    "只输出一个 JSON 对象，键是设施名，值是 true 或 false，例如 "
    + json.dumps({name: False for name in FACILITIES.values()}, ensure_ascii=False)
)


@dataclass
class Answer:
    text: str
    input_tokens: int
    output_tokens: int
    seconds: float


def build_model(thinking: bool = False):
    """Create the DeepSeek model. DeepSeek turns thinking on by default, so always set it."""
    load_dotenv(ROOT / ".env")
    return init_chat_model(
        model="deepseek:deepseek-flash",
        api_key=os.environ["OPENAI_API_KEY"],
        api_base=os.environ["OPENAI_BASE_URL"],
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
    )


def image_block(path: Path, detail: str = "auto") -> dict:
    """Encode a local image as an image_url content block."""
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}", "detail": detail}}


def ask(model, image_path: Path, question: str, detail: str = "auto") -> Answer:
    """Ask one question about one image; return the answer, token use and latency."""
    message = HumanMessage([{"type": "text", "text": question}, image_block(image_path, detail)])
    start = time.perf_counter()
    response = model.invoke([message])
    seconds = time.perf_counter() - start
    usage = response.usage_metadata or {}
    return Answer(response.content.strip(), usage.get("input_tokens", 0), usage.get("output_tokens", 0), seconds)


def list_images(folder: Path, only: list[str] | None = None) -> list[Path]:
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    return [p for p in images if not only or p.stem in only]


def read_labels(image_path: Path) -> Counter:
    """Count objects per DIOR class in the XML next to the image folder."""
    xml_path = image_path.parent.parent / "annotations" / f"{image_path.stem}.xml"
    root = ET.parse(xml_path).getroot()
    return Counter((obj.findtext("name") or "").strip() for obj in root.findall("object"))


def parse_count(text: str) -> int | None:
    """First integer in the answer, or None."""
    match = re.search(r"\d+", text)
    return int(match.group()) if match else None


def parse_json(text: str) -> dict | None:
    """Parse a JSON object, tolerating a ```json fence around it."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


@contextmanager
def csv_writer(name: str, fields: list[str]):
    """Write rows as they come, so a failed call keeps the earlier results."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        yield writer
    print(f"saved {path.relative_to(ROOT)}")


def usage_fields(answer: Answer) -> dict:
    return {
        "input_tokens": answer.input_tokens,
        "output_tokens": answer.output_tokens,
        "seconds": round(answer.seconds, 2),
    }


def run_one(model, args):
    answer = ask(model, args.image, args.question, args.detail)
    print(answer.text)
    print(usage_fields(answer))


def run_describe(model, args):
    fields = ["image", "question", "answer", "input_tokens", "output_tokens", "seconds"]
    with csv_writer(f"describe_{args.detail}", fields) as writer:
        for image in list_images(args.images, args.only):
            for question in DESCRIBE_QUESTIONS:
                answer = ask(model, image, question, args.detail)
                writer.writerow({"image": image.name, "question": question, "answer": answer.text, **usage_fields(answer)})
                print(f"{image.stem} | {answer.text[:60]}")


def run_count(model, args):
    fields = ["image", "target", "label_count", "run", "answer", "count",
              "input_tokens", "output_tokens", "seconds"]
    with csv_writer(f"count_{args.detail}", fields) as writer:
        for image in list_images(TEST_DIR / "images", args.only):
            labels = read_labels(image)
            for target, question in COUNT_QUESTIONS.items():
                if labels[target] == 0:
                    continue
                for run in range(1, args.repeats + 1):
                    answer = ask(model, image, question, args.detail)
                    count = parse_count(answer.text)
                    writer.writerow({"image": image.name, "target": target, "label_count": labels[target],
                                     "run": run, "answer": answer.text, "count": count, **usage_fields(answer)})
                    print(f"{image.stem} {target}: said {count}, labeled {labels[target]}")


def run_facility(model, args):
    """Yes/no for each facility type, scored against the DIOR labels."""
    images = list_images(FACILITY_DIR / "images", args.only) + list_images(TEST_DIR / "images", args.only)
    fields = ["image", "answer", "parsed"] + [f"{key}_{kind}" for key in FACILITIES for kind in ("label", "said")]
    fields += ["input_tokens", "output_tokens", "seconds"]
    tally = {key: Counter() for key in FACILITIES}
    failed = 0
    with csv_writer(f"facility_{args.detail}", fields) as writer:
        for image in images:
            labels = read_labels(image)
            answer = ask(model, image, FACILITY_QUESTION, args.detail)
            said = parse_json(answer.text)
            row = {"image": image.name, "answer": answer.text, "parsed": said is not None, **usage_fields(answer)}
            if said is None:
                failed += 1
            for key, name in FACILITIES.items():
                has_it = labels[key] > 0
                row[f"{key}_label"] = int(has_it)
                if said is None:
                    continue
                said_yes = said.get(name) is True
                row[f"{key}_said"] = int(said_yes)
                tally[key]["with" if has_it else "without"] += 1
                tally[key]["hit" if has_it else "false_alarm"] += int(said_yes)
            writer.writerow(row)
            print(f"{image.stem} | {answer.text[:80]}")
    print(f"\nanswers that were not valid JSON: {failed}/{len(images)}")
    for key, name in FACILITIES.items():
        t = tally[key]
        print(f"{name}: yes on {t['hit']}/{t['with']} images that have it, "
              f"yes on {t['false_alarm']}/{t['without']} images that do not")


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--thinking", action="store_true", help="turn thinking mode on (off by default)")
    common.add_argument("--detail", choices=["auto", "low"], default="auto")
    common.add_argument("--only", nargs="*", help="image ids to run, e.g. 00007 00013")

    parser = argparse.ArgumentParser(description="Probe DeepSeek vision on remote-sensing images.")
    tasks = parser.add_subparsers(dest="task", required=True)
    one = tasks.add_parser("one", parents=[common], help="ask one question about one image")
    one.add_argument("image", type=Path)
    one.add_argument("question")
    describe = tasks.add_parser("describe", parents=[common], help="scene and object questions")
    describe.add_argument("--images", type=Path, default=TEST_DIR / "images")
    count = tasks.add_parser("count", parents=[common], help="count labeled objects on the step-5 images")
    count.add_argument("--repeats", type=int, default=3)
    tasks.add_parser("facility", parents=[common], help="yes/no for five facility types")

    args = parser.parse_args()
    model = build_model(args.thinking)
    {"one": run_one, "describe": run_describe, "count": run_count, "facility": run_facility}[args.task](model, args)


if __name__ == "__main__":
    main()
