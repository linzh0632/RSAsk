"""The tool server in memory, with fake SAM 3 and RemoteSAM services and a fake vision
model.

These tests check the wiring between the tools: ids passed along, errors the model can act
on. The geometry, the store and the category table have their own tests.
"""

import inspect
import io
import json
from contextlib import asynccontextmanager

import httpx
import numpy as np
import pytest
import uvicorn
from langchain_core.messages import AIMessage
from mcp.shared.memory import create_connected_server_and_client_session
from PIL import Image
from pycocotools import mask as mask_utils

from services.common import MAX_IMAGE_BYTES
from tools.server import KEEP_IDLE_SECONDS, Deps, build_server
from tools.store import Store

WIDTH, HEIGHT = 120, 100


def found(box: list[int], score: float) -> dict:
    """One instance as the SAM 3 service returns it, with a mask that fills its box."""
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    x_min, y_min, x_max, y_max = box
    mask[y_min:y_max, x_min:x_max] = 1
    encoded = mask_utils.encode(np.asfortranarray(mask))
    rle = {"size": encoded["size"], "counts": encoded["counts"].decode("ascii")}
    return {"box": box, "score": score, "mask": rle}


# What the fake service finds per prompt: two boats, and one car that both prompts find.
FOUND = {
    "boat": [found([10, 10, 30, 20], 0.9), found([70, 50, 90, 60], 0.8)],
    "car": [found([40, 40, 60, 50], 0.6)],
    "truck": [found([40, 40, 60, 50], 0.7)],
}


class FakeSam3:
    """Stands in for POST /detect: keeps every request body, answers from FOUND."""

    def __init__(self) -> None:
        self.bodies: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        results = [
            {"prompt": p, "instances": FOUND.get(p, [])} for p in body["prompts"]
        ]
        return httpx.Response(
            200,
            json={
                "width": WIDTH,
                "height": HEIGHT,
                "threshold": body["threshold"],
                "inference_ms": 1.0,
                "results": results,
            },
        )


class FakeRemoteSam:
    """Stands in for POST /ground: two regions when the sentence has "airplane" in it,
    none otherwise. Keeps every request body."""

    def __init__(self) -> None:
        self.bodies: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        words = body["sentence"].split()
        regions = FOUND["boat"] if "airplane" in words else []
        return httpx.Response(
            200,
            json={
                "width": WIDTH,
                "height": HEIGHT,
                "sentence": body["sentence"],
                "tokens": len(words) + 2,  # [CLS] and [SEP]
                "inference_ms": 1.0,
                "regions": regions,
            },
        )


class RecordingModel:
    """Stands in for the vision model: keeps the messages, answers a fixed text."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.messages: list = []

    async def ainvoke(self, messages: list) -> AIMessage:
        self.messages = messages
        return AIMessage(self.answer)


def new_store(tmp_path) -> tuple[Store, str]:
    """A store in tmp_path holding one real, black PNG of WIDTH x HEIGHT."""
    buffer = io.BytesIO()
    Image.new("RGB", (WIDTH, HEIGHT)).save(buffer, format="PNG")
    store = Store(tmp_path)
    return store, store.add_image(buffer.getvalue(), ".png")


@asynccontextmanager
async def connect(
    store: Store,
    sam3: httpx.AsyncClient | None,
    vision=None,
    remotesam: httpx.AsyncClient | None = None,
):
    """An MCP client session with the tool server, both in this process."""
    deps = Deps(store=store, sam3=sam3, remotesam=remotesam, vision=vision)
    async with create_connected_server_and_client_session(build_server(deps)) as client:
        yield client


def fake_client(handler) -> httpx.AsyncClient:
    """An HTTP client whose requests never leave the process: handler answers them."""
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://sam3"
    )


def text(result) -> str:
    return result.content[0].text


@pytest.mark.anyio
async def test_five_tools_with_descriptions(tmp_path):
    async with connect(Store(tmp_path), None) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    assert set(tools) == {
        "detect_objects",
        "ground_object",
        "ask_image",
        "box_geometry",
        "draw_overlay",
    }
    assert all(tool.description for tool in tools.values())
    # Generated from the category table, so the two cannot disagree.
    assert "飞机 (airplane)" in tools["detect_objects"].description
    # Each of the two finders says when to use the other.
    assert "use ground_object" in tools["detect_objects"].description
    assert "use detect_objects" in tools["ground_object"].description


@pytest.mark.anyio
async def test_result_id_goes_from_detection_to_geometry_and_overlay(tmp_path):
    store, image_id = new_store(tmp_path)
    fake = FakeSam3()
    async with fake_client(fake) as sam3, connect(store, sam3) as client:
        args = {"image_id": image_id, "category": "船"}
        detected = await client.call_tool("detect_objects", args)
        result_id = detected.structuredContent["result_id"]
        args = {"result_id": result_id, "gsd": 0.5}
        geometry = await client.call_tool("box_geometry", args)
        args = {"result_id": result_id, "indices": [1]}
        overlay = await client.call_tool("draw_overlay", args)
    assert fake.bodies[0]["prompts"] == ["boat"] and fake.bodies[0]["threshold"] == 0.5
    assert detected.structuredContent["count"] == 2
    assert detected.structuredContent["reliability"] == "count"
    assert geometry.structuredContent["distance_unit"] == "m"
    assert geometry.structuredContent["nearest"]["indices"] == [0, 1]
    assert geometry.structuredContent["extremes"]["bottommost"]["by_edge"] == 1
    assert overlay.structuredContent["count"] == 1
    assert Image.open(overlay.structuredContent["path"]).size == (WIDTH, HEIGHT)


@pytest.mark.anyio
async def test_vehicle_found_by_both_prompts_counts_once(tmp_path):
    store, image_id = new_store(tmp_path)
    async with fake_client(FakeSam3()) as sam3, connect(store, sam3) as client:
        args = {"image_id": image_id, "category": "车辆"}
        detected = await client.call_tool("detect_objects", args)
    assert detected.structuredContent["count"] == 1
    assert detected.structuredContent["objects"][0]["prompt"] == "truck"  # higher score


@pytest.mark.anyio
async def test_errors_say_what_to_do_next(tmp_path):
    store, image_id = new_store(tmp_path)
    async with fake_client(FakeSam3()) as sam3, connect(store, sam3) as client:
        args = {"image_id": image_id, "category": "船"}
        detected = await client.call_tool("detect_objects", args)
        result_id = detected.structuredContent["result_id"]
        calls = {
            "detect_objects": {"image_id": "img_000000000000", "category": "船"},
            "box_geometry": {"result_id": "det_00000000"},
            "draw_overlay": {"result_id": result_id, "indices": [5]},
        }
        results = {
            name: await client.call_tool(name, args) for name, args in calls.items()
        }
        args = {"image_id": image_id, "category": "机场"}
        airport = await client.call_tool("detect_objects", args)
    assert all(result.isError for result in [*results.values(), airport])
    assert "image ids are given in the user's message" in text(
        results["detect_objects"]
    )
    assert "returned by detect_objects" in text(results["box_geometry"])
    assert "no object 5" in text(results["draw_overlay"])
    assert "use ask_image" in text(airport)


@pytest.mark.anyio
async def test_service_failures_become_tool_errors(tmp_path):
    store, image_id = new_store(tmp_path)
    args = {"image_id": image_id, "category": "船"}
    # Nobody listens on port 9; trust_env=False keeps the Mac's system proxy out of it.
    async with (
        httpx.AsyncClient(base_url="http://127.0.0.1:9", trust_env=False) as down,
        connect(store, down) as client,
    ):
        unreachable = await client.call_tool("detect_objects", args)

    def out_of_memory(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "out_of_memory", "message": "CUDA"})

    async with fake_client(out_of_memory) as sam3, connect(store, sam3) as client:
        busy = await client.call_tool("detect_objects", args)
    assert unreachable.isError and "unreachable" in text(unreachable)
    assert busy.isError and "try again" in text(busy)


@pytest.mark.anyio
async def test_ask_image_sends_the_question_with_the_image(tmp_path):
    store, image_id = new_store(tmp_path)
    vision = RecordingModel("机场")
    async with connect(store, None, vision) as client:
        args = {"image_id": image_id, "question": "这是什么类型的场景？"}
        answer = await client.call_tool("ask_image", args)
    assert not answer.isError and text(answer) == "机场"
    question, image = vision.messages[0].content
    assert question["text"].endswith("这是什么类型的场景？")
    assert image["image_url"]["url"].startswith("data:image/png;base64,")


@pytest.mark.anyio
async def test_ground_object_result_works_with_geometry_and_overlay(tmp_path):
    store, image_id = new_store(tmp_path)
    fake = FakeRemoteSam()
    async with (
        fake_client(fake) as remotesam,
        connect(store, None, remotesam=remotesam) as client,
    ):
        args = {"image_id": image_id, "description": " the airplane on the far left "}
        grounded = await client.call_tool("ground_object", args)
        result_id = grounded.structuredContent["result_id"]
        geometry = await client.call_tool("box_geometry", {"result_id": result_id})
        args = {"result_id": result_id, "indices": [0]}
        overlay = await client.call_tool("draw_overlay", args)
    summary = grounded.structuredContent
    assert not grounded.isError and result_id.startswith("gnd_")
    assert summary["found"] is True
    assert summary["description"] == "the airplane on the far left"  # stripped
    boxes = [region["box"] for region in summary["regions"]]
    assert boxes == [[10, 10, 30, 20], [70, 50, 90, 60]]
    assert "Region 0 matches best" in summary["note"]
    assert fake.bodies[0]["return_mask"] is True  # the stored result needs the masks
    # A gnd_ result is stored like a detection, so the other tools take it as it is.
    assert geometry.structuredContent["count"] == 2
    assert overlay.structuredContent["count"] == 1


@pytest.mark.anyio
async def test_ground_object_not_found_is_not_an_error(tmp_path):
    store, image_id = new_store(tmp_path)
    async with (
        fake_client(FakeRemoteSam()) as remotesam,
        connect(store, None, remotesam=remotesam) as client,
    ):
        args = {"image_id": image_id, "description": "the red bus next to the school"}
        grounded = await client.call_tool("ground_object", args)
    assert not grounded.isError
    assert grounded.structuredContent["found"] is False
    assert grounded.structuredContent["regions"] == []
    assert "does not prove it is absent" in grounded.structuredContent["note"]


@pytest.mark.anyio
async def test_ground_object_wants_a_short_english_sentence(tmp_path):
    store, image_id = new_store(tmp_path)
    fake = FakeRemoteSam()
    long = " ".join(["the", "airplane", *["very"] * 20, "far", "left"])  # 26 tokens
    async with (
        fake_client(fake) as remotesam,
        connect(store, None, remotesam=remotesam) as client,
    ):
        args = {"image_id": image_id, "description": "最左边的飞机"}
        chinese = await client.call_tool("ground_object", args)
        args = {"image_id": image_id, "description": long}
        too_long = await client.call_tool("ground_object", args)
    assert chinese.isError and "must be English" in text(chinese)
    assert len(fake.bodies) == 1  # the Chinese description never reached the service
    assert not too_long.isError
    assert "shorten it" in too_long.structuredContent["note"]


@pytest.mark.anyio
async def test_a_file_too_large_for_the_services_is_named_and_not_sent(tmp_path):
    # Week 6: a 23 MB PNG failed in the request model's length check, and
    # ground_object called that a bad description.
    store = Store(tmp_path)
    image_id = store.add_image(bytes(MAX_IMAGE_BYTES + 1), ".png")
    sam3, remotesam = FakeSam3(), FakeRemoteSam()
    async with (
        fake_client(sam3) as sam3_client,
        fake_client(remotesam) as remotesam_client,
        connect(store, sam3_client, remotesam=remotesam_client) as client,
    ):
        args = {"image_id": image_id, "category": "飞机"}
        detected = await client.call_tool("detect_objects", args)
        args = {"image_id": image_id, "description": "the airplane on the left"}
        grounded = await client.call_tool("ground_object", args)
    for result in (detected, grounded):
        assert result.isError and image_id in text(result)
        assert "over the 15 MB that the SAM 3 and RemoteSAM services take" in text(
            result
        )
    assert "description" not in text(grounded)
    assert sam3.bodies == remotesam.bodies == []  # nothing was sent


def test_service_clients_drop_idle_connections_before_uvicorn_does():
    # Week 6: with both at 5 s, a request sent at 4.9 s idle crossed the services'
    # close in the tunnel and got no answer. The margin covers the tunnel's delay.
    parameters = inspect.signature(uvicorn.Config).parameters
    assert KEEP_IDLE_SECONDS <= parameters["timeout_keep_alive"].default - 2
