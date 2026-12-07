"""Call the SAM 3 service from the Mac (week 2, step 5, items 4-6).

First open the tunnel, in a terminal that stays open:
    ssh -N -L 8101:127.0.0.1:8101 double_4090
Then, from anywhere, in the rsask env:
    python playground/sam3_client.py health
    python playground/sam3_client.py compare      # week-1 counts and the recommended prompts
    python playground/sam3_client.py timing       # where the time goes, masks on and off, prompts together
    python playground/sam3_client.py errors       # bad requests and what comes back
    python playground/sam3_client.py concurrent   # four requests at once
Every command but health also writes outputs/sam3_service/<command>.csv.
"""

import argparse
import base64
import csv
import statistics
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data/sam3_test/images"
OUTPUT_DIR = ROOT / "outputs/sam3_service"
WEEK1_CSV = ROOT / "outputs/sam3_test/predictions.csv"  # week 1: SAM 3 run on the server, no service
WEEK1_THRESHOLD = 0.35  # that run's threshold (checked 11-30: 00007 boat 129, lowest score 0.36)

# Week-1 test record, section 3.3, SAM 3 column: image, prompt, threshold, count.
RECOMMENDED = [
    ("00008.jpg", "airplane", 0.5, 7),
    ("00011.jpg", "airplane", 0.5, 5),
    ("00015.jpg", "airplane", 0.5, 2),
    ("00005.jpg", "storage tank", 0.35, 1),
    ("00014.jpg", "storage tank", 0.35, 4),
]


@dataclass
class Reply:
    body: dict  # the DetectResponse, as parsed JSON
    total_ms: float  # measured on the Mac: base64, the round trip and reading the JSON
    size: int  # bytes in the response body

    @property
    def inference_ms(self) -> float:
        return self.body["inference_ms"]

    def counts(self) -> dict[str, int]:
        return {result["prompt"]: result["count"] for result in self.body["results"]}


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def detect(client: httpx.Client, image: Path, prompts: list[str], threshold: float = 0.5,
           return_masks: bool = True) -> Reply:
    """POST one image file to /detect and time it here; any status but 200 raises."""
    data = image.read_bytes()  # before the timer: reading the disk is not the service's time
    started = time.perf_counter()
    response = client.post("/detect", json={
        "image": b64(data), "prompts": prompts, "threshold": threshold, "return_masks": return_masks,
    })
    body = response.json()
    total_ms = (time.perf_counter() - started) * 1000
    if response.status_code != 200:
        raise RuntimeError(f"{image.name} {prompts}: {response.status_code} {body}")
    return Reply(body, round(total_ms, 1), len(response.content))


def write_csv(name: str, rows: list[dict]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"-> {path.relative_to(ROOT)}")


def run_health(client: httpx.Client) -> None:
    print(client.get("/health").json())


def run_compare(client: httpx.Client) -> None:
    """Item 4: the 60 week-1 rows, then the 5 recommended prompts; every count should match."""
    with WEEK1_CSV.open(encoding="utf-8-sig") as file:  # utf-8-sig drops the BOM the file starts with
        week1 = list(csv.DictReader(file))
    checks = []  # (check, image, prompt, threshold, expected count, week-1 lowest and highest score, result)
    # One request per image with all four prompts, so set_image runs once per image, as in week 1.
    for image in dict.fromkeys(row["image"] for row in week1):
        expected = [row for row in week1 if row["image"] == image]
        reply = detect(client, IMAGES / image, [row["prompt"] for row in expected], WEEK1_THRESHOLD,
                       return_masks=False)
        for row, result in zip(expected, reply.body["results"]):
            checks.append(("week1", image, row["prompt"], WEEK1_THRESHOLD, int(row["detection_count"]),
                           row["min_score"], row["max_score"], result))
    for image, prompt, threshold, count in RECOMMENDED:
        reply = detect(client, IMAGES / image, [prompt], threshold, return_masks=False)
        checks.append(("recommended", image, prompt, threshold, count, "", "", reply.body["results"][0]))

    rows = []
    for check, image, prompt, threshold, expected, week1_min, week1_max, result in checks:
        scores = [instance["score"] for instance in result["instances"]]
        rows.append({
            "check": check, "image": image, "prompt": prompt, "threshold": threshold,
            "expected": expected, "count": result["count"], "match": result["count"] == expected,
            "week1_min_score": week1_min, "min_score": min(scores, default=""),
            "week1_max_score": week1_max, "max_score": max(scores, default=""),
        })
    write_csv("compare", rows)
    for check in ("week1", "recommended"):
        group = [row for row in rows if row["check"] == check]
        print(f"{check}: {sum(row['match'] for row in group)}/{len(group)} counts match")
    for row in rows:
        if not row["match"]:  # first suspect: a score sitting right at the threshold
            print(f"  {row['image']} {row['prompt']} at {row['threshold']}: expected {row['expected']}, "
                  f"got {row['count']}; scores {row['min_score']}-{row['max_score']}, "
                  f"week 1 {row['week1_min_score']}-{row['week1_max_score']}")


def run_timing(client: httpx.Client) -> None:
    """Item 5: where the time goes, what masks cost, and what sending prompts together saves."""
    rows = []

    def record(case: str, variant: str, run: int, replies: list[Reply]) -> None:
        rows.append({
            "case": case, "variant": variant, "run": run,
            "inference_ms": round(sum(reply.inference_ms for reply in replies), 1),
            "total_ms": round(sum(reply.total_ms for reply in replies), 1),
            "bytes": sum(reply.size for reply in replies),
        })

    # 1. The same image ten times, after one that is not counted (it also opens the connection).
    detect(client, IMAGES / "00008.jpg", ["airplane"])
    for run in range(10):
        record("repeat", "00008 airplane", run, [detect(client, IMAGES / "00008.jpg", ["airplane"])])
    # 2. Masks on and off, on the image with the most instances (00007 boat: 123 at 0.5).
    for run in range(5):
        for return_masks in (True, False):
            reply = detect(client, IMAGES / "00007.jpg", ["boat"], return_masks=return_masks)
            record("masks", "on" if return_masks else "off", run, [reply])
    # 3. Three prompts in one request, against one request per prompt.
    prompts = ["airplane", "car", "truck"]
    for run in range(5):
        record("prompts", "together", run, [detect(client, IMAGES / "00008.jpg", prompts)])
        record("prompts", "separate", run, [detect(client, IMAGES / "00008.jpg", [prompt]) for prompt in prompts])
    write_csv("timing", rows)

    print(f"{'case':8} {'variant':15} {'GPU ms':>7} {'total ms':>9} {'rest ms':>8} {'KB':>7}   (medians)")
    for case, variant in dict.fromkeys((row["case"], row["variant"]) for row in rows):
        group = [row for row in rows if (row["case"], row["variant"]) == (case, variant)]
        gpu = statistics.median(row["inference_ms"] for row in group)
        total = statistics.median(row["total_ms"] for row in group)
        rest = statistics.median(row["total_ms"] - row["inference_ms"] for row in group)
        size = statistics.median(row["bytes"] for row in group) / 1000
        print(f"{case:8} {variant:15} {gpu:7.1f} {total:9.1f} {rest:8.1f} {size:7.1f}")
    print("rest = total - GPU: base64, the network, JSON, RLE encoding and waiting inside the service")


def blank_png(width: int, height: int) -> bytes:
    """A real all-black grayscale PNG, built by hand because the Mac has no Pillow. All zeros
    compress well, so even 5000 x 5000 is about 25 KB."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)  # 8 bits per pixel, grayscale
    pixels = bytes(height * (width + 1))  # each row: filter type 0, then one zero byte per pixel
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels))
            + chunk(b"IEND", b""))


def run_errors(client: httpx.Client) -> None:
    """Item 5: each bad request should get its own status and error code, in the usual format."""
    jpeg = (IMAGES / "00008.jpg").read_bytes()
    good = {"image": b64(jpeg), "prompts": ["airplane"], "return_masks": False}
    cases = [  # what is wrong, the request body, the expected status and error
        ("image is a made-up string", {**good, "image": "hello, SAM 3"}, 400, "invalid_image"),
        ("image is a text file", {**good, "image": b64((ROOT / "requirements.txt").read_bytes())}, 400, "invalid_image"),
        ("image is cut off halfway", {**good, "image": b64(jpeg[: len(jpeg) // 2])}, 400, "invalid_image"),
        ("image is 5000 x 5000", {**good, "image": b64(blank_png(5000, 5000))}, 400, "invalid_image"),
        ("image has a data: prefix", {**good, "image": "data:image/jpeg;base64," + good["image"]}, 422, "invalid_request"),
        ("prompts is empty", {**good, "prompts": []}, 422, "invalid_request"),
        ("threshold is 2", {**good, "threshold": 2}, 422, "invalid_request"),
        ("no image field", {"prompts": ["airplane"]}, 422, "invalid_request"),
    ]
    rows = []
    for problem, body, status, error in cases:
        response = client.post("/detect", json=body)
        reply = response.json()
        ok = response.status_code == status and reply.get("error") == error
        rows.append({"problem": problem, "expected": f"{status} {error}",
                     "got": f"{response.status_code} {reply.get('error')}", "ok": ok, "message": reply.get("message")})
        print(f"{'ok ' if ok else 'BAD'} {problem}: {response.status_code} {reply}")
    write_csv("errors", rows)


def run_concurrent(client: httpx.Client) -> None:
    """Item 6: four requests at once. Each should get the same counts as when sent one at a time;
    the lock makes them take turns on the GPU, so together they take about as long as in a row."""
    image, prompts = IMAGES / "00008.jpg", ["airplane", "car"]
    # Different thresholds on purpose: the threshold lives on the one processor all requests share.
    thresholds = [0.3, 0.4, 0.5, 0.6]
    detect(client, image, prompts)  # not counted: the first request also opens the connection
    print(f"before: {client.get('/health').json()}")
    print("(on the server, `watch -n 0.5 nvidia-smi` shows whether GPU memory grows meanwhile)")

    started = time.perf_counter()
    one_by_one = [detect(client, image, prompts, threshold) for threshold in thresholds]
    one_by_one_ms = (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(thresholds)) as pool:
        at_once = list(pool.map(lambda threshold: detect(client, image, prompts, threshold), thresholds))
    at_once_ms = (time.perf_counter() - started) * 1000
    print(f"after:  {client.get('/health').json()}")

    rows = []
    for mode, replies in (("one by one", one_by_one), ("at once", at_once)):
        for threshold, reply in zip(thresholds, replies):
            rows.append({"mode": mode, "threshold": threshold, **reply.counts(),
                         "inference_ms": reply.inference_ms, "total_ms": reply.total_ms})
            print(f"{mode:10} {threshold}: {reply.counts()}  GPU {reply.inference_ms:.1f} ms, "
                  f"total {reply.total_ms:.1f} ms")
    write_csv("concurrent", rows)
    same = all(a.counts() == b.counts() for a, b in zip(one_by_one, at_once))
    print(f"same counts at once as one by one: {same}")
    print(f"all four: one by one {one_by_one_ms:.0f} ms, at once {at_once_ms:.0f} ms")


COMMANDS = {
    "health": run_health,
    "compare": run_compare,
    "timing": run_timing,
    "errors": run_errors,
    "concurrent": run_concurrent,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Call the SAM 3 service.")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--url", default="http://127.0.0.1:8101",
                        help="the tunnel's end on the Mac (default), or the service itself on the server")
    args = parser.parse_args()
    # timeout: httpx waits 5 s by default, too little for a big image or the first request.
    # trust_env=False: ignore http_proxy and the like, so 127.0.0.1 is never sent through a proxy.
    with httpx.Client(base_url=args.url, timeout=30, trust_env=False) as client:
        try:
            COMMANDS[args.command](client)
        except httpx.ConnectError:
            raise SystemExit(f"cannot reach {args.url}: is the SSH tunnel open, "
                             "and is the service running in tmux?") from None


if __name__ == "__main__":
    main()
