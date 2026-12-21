"""The RSAsk tool server: five MCP tools over the SAM 3 and RemoteSAM services, the
vision model and the store.

The agent starts it as a stdio subprocess with `python -m tools.server`. The tools are
defined inside build_server and get everything from outside through Deps, so the tests
can pass fake model services and a fake vision model.
"""

import asyncio
import base64
import mimetypes
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import httpx
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field, ValidationError

from services.common import MAX_IMAGE_BYTES
from services.remotesam.schemas import MAX_TOKENS, GroundRequest, GroundResponse
from services.sam3.schemas import DetectRequest, DetectResponse
from tools.categories import (
    MEANING,
    Category,
    CategoryError,
    Reliability,
    describe_table,
    lookup,
)
from tools.geometry import measure, merge_duplicates
from tools.overlay import draw
from tools.store import ROOT, NotFound, Store

MAX_RETURNED = 20  # detect_objects lists at most this many; the rest stay in the store
# uvicorn closes a connection after 5 s idle. Through the tunnel, a request sent on it
# at 4.9 s arrived after the close and got no answer (RemoteProtocolError, week 6), so
# the clients drop idle connections well before the services do.
KEEP_IDLE_SECONDS = 2

# Parameter types carry their descriptions; FastMCP puts them into the JSON Schema
# that the model sees.
ImageId = Annotated[
    str,
    Field(description="Image id from the user's message, such as img_0123456789ab."),
]
ResultId = Annotated[
    str,
    Field(
        description="result_id returned by detect_objects or ground_object, such as "
        "det_1a2b3c4d or gnd_5e6f7a8b."
    ),
]
CategoryName = Annotated[
    str,
    Field(description="What to find: a Chinese or English name, such as 船 or ship."),
]
Description = Annotated[
    str,
    Field(
        min_length=1,
        description="One short English sentence that singles out the target, such as "
        "'the airplane on the far left'.",
    ),
]
Question = Annotated[
    str,
    Field(min_length=1, description="One question about the image."),
]
Indices = Annotated[
    list[int] | None,
    Field(description="Only these objects, by index; all of them when omitted."),
]
Gsd = Annotated[
    float | None,
    Field(gt=0, description="Meters per pixel, only if the user gave it; never guess."),
]

DETECT_INTRO = """Find every object of one category in an image: count them and give a box for each.

Use it for "how many X", "is there any X", "where are the X". For one object that a
description singles out, such as "the airplane on the far left", use ground_object.
For the scene type or large facilities (airport, golf course, train station, toll
station), use ask_image.

category: a Chinese or English name. Verified categories, and how far to trust them:
"""
DETECT_OUTRO = """
Anything else: a short English noun phrase such as "swimming pool" (unverified).

Returns result_id (pass it to box_geometry or draw_overlay), count, reliability, and up to 20
objects with index, box [x_min, y_min, x_max, y_max] in pixels and score, highest score first."""

# Put in front of every question to the vision model (planning section 3.4).
VISION_RULES = (
    "Answer only the question below, briefly. Do not count objects or give "
    "coordinates; other tools do that. Never name a real place; describe the type "
    "of scene instead."
)


class DetectedObject(BaseModel):
    index: int
    box: tuple[int, int, int, int] = Field(description="[x_min, y_min, x_max, y_max]")
    score: float
    prompt: str = Field(description="The SAM 3 prompt that found it.")


class DetectSummary(BaseModel):
    result_id: str
    category: str
    prompts: list[str]
    threshold: float
    reliability: Reliability
    reliability_meaning: str
    count: int = Field(description="All objects found, listed or not.")
    image_width: int
    image_height: int
    objects: list[DetectedObject] = Field(description="Highest score first.")
    note: str


class GroundedRegion(BaseModel):
    index: int
    box: tuple[int, int, int, int] = Field(description="[x_min, y_min, x_max, y_max]")
    score: float


class GroundSummary(BaseModel):
    result_id: str
    description: str
    found: bool
    image_width: int
    image_height: int
    regions: list[GroundedRegion] = Field(description="Best match first.")
    note: str


class ObjectGeometry(BaseModel):
    index: int
    box: tuple[int, int, int, int]
    center: tuple[float, float]
    area: float


class PairDistance(BaseModel):
    indices: tuple[int, int]
    distance: float


class Extreme(BaseModel):
    by_edge: int  # the object whose box edge reaches furthest that way
    by_center: int  # the object whose box center lies furthest that way


class Extremes(BaseModel):
    leftmost: Extreme
    rightmost: Extreme
    topmost: Extreme
    bottommost: Extreme


class GeometryReport(BaseModel):
    """What tools.geometry.measure returns, as a model FastMCP can describe and check."""

    distance_unit: str
    area_unit: str
    count: int
    total_area: float
    largest: ObjectGeometry | None
    nearest: PairDistance | None
    farthest: PairDistance | None
    extremes: Extremes | None
    objects: list[ObjectGeometry] | None
    distances: list[PairDistance] | None


class OverlayResult(BaseModel):
    overlay_id: str
    path: str
    count: int


@dataclass
class Deps:
    """Everything the tools need from outside; the tests pass fakes."""

    store: Store
    sam3: httpx.AsyncClient
    remotesam: httpx.AsyncClient  # for ground_object
    vision: BaseChatModel  # DeepSeek with image input, for ask_image


def build_server(deps: Deps) -> FastMCP:
    mcp = FastMCP("rsask", log_level="WARNING")

    @mcp.tool(description=detect_description())
    async def detect_objects(
        image_id: ImageId, category: CategoryName
    ) -> DetectSummary:
        try:
            entry = lookup(category)
        except CategoryError as error:  # airports and the like, or unknown Chinese
            raise ToolError(str(error)) from error
        request = DetectRequest(
            image=image_base64(deps.store, image_id),
            prompts=list(entry.prompts),
            threshold=entry.threshold,
            return_masks=True,  # merging, areas and overlays all need the masks
        )
        data = await post_json(deps.sam3, "SAM 3", "/detect", request.model_dump())
        response = DetectResponse.model_validate(data)
        instances = [
            {
                "box": list(found.box),
                "score": found.score,
                "prompt": per_prompt.prompt,
                "mask": found.mask.model_dump(),
            }
            for per_prompt in response.results
            for found in per_prompt.instances
        ]
        if len(entry.prompts) > 1:  # car and truck may both find the same vehicle
            instances = merge_duplicates(instances)
        else:
            instances.sort(key=lambda instance: instance["score"], reverse=True)
        # An object's index is its place in this list, from here to the last tool.
        result_id = deps.store.add_result(
            "det",
            {
                "image_id": image_id,
                "category": entry.name,
                "prompts": list(entry.prompts),
                "threshold": entry.threshold,
                "reliability": entry.reliability,
                "width": response.width,
                "height": response.height,
                "instances": instances,
            },
        )
        return summarize(result_id, entry, response, instances)

    @mcp.tool()
    async def ground_object(
        image_id: ImageId, description: Description
    ) -> GroundSummary:
        """Find the one object or area that a description singles out, such as "the
        airplane on the far left" or "the white ship next to the bridge", and give its
        box.

        Use it when the user points to one particular thing by its position, color or
        neighbors. To count, or to find every object of a category, use detect_objects;
        to compare sizes or distances, use detect_objects and then box_geometry.

        description: one short English sentence, at most about 15 words, that names
        the object and what singles it out. Translate Chinese first, and say where it
        is with left, right, top and bottom.

        Returns result_id (pass it to box_geometry or draw_overlay), found, and the
        matching regions with index, box [x_min, y_min, x_max, y_max] in pixels and
        score, best match first.
        """
        image = image_base64(deps.store, image_id)  # its size is checked here
        try:  # the service's rules for the description, checked before uploading
            request = GroundRequest(image=image, sentence=description)
        except ValidationError as error:
            problems = "; ".join(
                problem["msg"].removeprefix("Value error, ")
                for problem in error.errors()
            )
            raise ToolError(f"cannot use this description: {problems}") from error
        data = await post_json(
            deps.remotesam, "RemoteSAM", "/ground", request.model_dump()
        )
        response = GroundResponse.model_validate(data)
        # Stored like a detection, so box_geometry and draw_overlay work on it as well.
        instances = [
            {
                "box": list(region.box),
                "score": region.score,
                "mask": region.mask.model_dump(),
            }
            for region in response.regions
        ]
        result_id = deps.store.add_result(
            "gnd",
            {
                "image_id": image_id,
                "description": response.sentence,
                "tokens": response.tokens,
                "width": response.width,
                "height": response.height,
                "instances": instances,
            },
        )
        return summarize_grounding(result_id, response)

    @mcp.tool()
    async def ask_image(image_id: ImageId, question: Question) -> str:
        """Ask the vision model one question about an image; returns its text answer.

        Use it for the type of scene, and for large facilities that detect_objects cannot
        find: airport, golf course, train station, toll station. Never use it to count or
        locate objects: its counts and coordinates are unreliable; use detect_objects.
        Ask what type of scene it is, never which place it is: it invents place names.
        """
        path = image_path(deps.store, image_id)
        text = {"type": "text", "text": f"{VISION_RULES}\n\n{question}"}
        response = await deps.vision.ainvoke([HumanMessage([text, image_block(path)])])
        return response.text

    @mcp.tool()
    async def box_geometry(
        result_id: ResultId, indices: Indices = None, gsd: Gsd = None
    ) -> GeometryReport:
        """Measure objects from one detect_objects or ground_object result: their areas,
        the total area, the largest one, the nearest and the farthest pair, the
        leftmost, rightmost, topmost and bottommost one, and the distances between them.

        Use it for "how big", "how far apart", "which is the largest", "which two are
        farthest apart", "which is leftmost or at the bottom". It reads the stored
        result, so it never detects again.

        Distances are between box centers. Areas come from the masks, and total_area
        counts overlaps once. extremes names each side's object twice, by its box edge
        and by its box center; when the two differ, say which one you mean. Pass gsd
        only if the user gave meters per pixel; without it every number is in pixels.
        Each object is listed up to 30 objects, and every pairwise distance up to 10.
        """
        instances = load_result(deps.store, result_id)["instances"]
        chosen = pick(instances, indices)
        report = measure([instances[i] for i in chosen], chosen, gsd)
        return GeometryReport.model_validate(report)

    @mcp.tool()
    async def draw_overlay(
        result_id: ResultId, indices: Indices = None
    ) -> OverlayResult:
        """Draw the masks, boxes and index numbers of objects from one detect_objects or
        ground_object result on the image and save it as a PNG.

        Use it when the user wants to see the objects. Returns overlay_id and the file
        path.
        """
        result = load_result(deps.store, result_id)
        chosen = pick(result["instances"], indices)
        instances = [result["instances"][i] for i in chosen]
        png = draw(image_path(deps.store, result["image_id"]), instances, chosen)
        overlay_id, path = deps.store.add_overlay(png)
        return OverlayResult(overlay_id=overlay_id, path=str(path), count=len(chosen))

    return mcp


def detect_description() -> str:
    """detect_objects' description; the category lines come from the table."""
    return DETECT_INTRO + describe_table() + DETECT_OUTRO


def summarize(
    result_id: str, entry: Category, response: DetectResponse, instances: list[dict]
) -> DetectSummary:
    """The short answer for the model: no masks, at most MAX_RETURNED objects."""
    listed = [
        DetectedObject(
            index=index,
            box=tuple(round(value) for value in instance["box"]),
            score=round(instance["score"], 2),
            prompt=instance["prompt"],
        )
        for index, instance in enumerate(instances[:MAX_RETURNED])
    ]
    if not instances:
        note = "Nothing found."
    elif len(instances) > MAX_RETURNED:
        note = (
            f"Listed the {MAX_RETURNED} highest-scoring of {len(instances)} objects; "
            "box_geometry and draw_overlay can use all of them by index."
        )
    else:
        note = f"All {len(instances)} objects are listed."
    return DetectSummary(
        result_id=result_id,
        category=entry.name,
        prompts=list(entry.prompts),
        threshold=entry.threshold,
        reliability=entry.reliability,
        reliability_meaning=MEANING[entry.reliability],
        count=len(instances),
        image_width=response.width,
        image_height=response.height,
        objects=listed,
        note=note,
    )


def summarize_grounding(result_id: str, response: GroundResponse) -> GroundSummary:
    """The short answer for the model: boxes and scores, no masks."""
    regions = [
        GroundedRegion(
            index=index,
            box=tuple(round(value) for value in region.box),
            score=round(region.score, 2),
        )
        for index, region in enumerate(response.regions[:MAX_RETURNED])
    ]
    count = len(response.regions)
    if count == 0:
        note = (
            "Nothing matches the description. That does not prove it is absent; "
            "for a whole category, try detect_objects."
        )
    elif count == 1:
        note = "One region matches."
    else:
        note = f"Region 0 matches best; the other {count - 1} matched less well."
        if count > MAX_RETURNED:
            note += f" Listed the best {MAX_RETURNED}."
    if response.truncated:
        note += (
            f" The description is {response.tokens} tokens long, and RemoteSAM read "
            f"only the first {MAX_TOKENS}; if the result looks wrong, shorten it."
        )
    return GroundSummary(
        result_id=result_id,
        description=response.sentence,
        found=count > 0,
        image_width=response.width,
        image_height=response.height,
        regions=regions,
        note=note,
    )


def image_path(store: Store, image_id: str) -> Path:
    """The stored image; a bad id becomes an error that says where ids come from."""
    try:
        return store.image_path(image_id)
    except NotFound as error:
        raise ToolError(
            f"{error}; image ids are given in the user's message, such as img_0123456789ab"
        ) from error


def image_base64(store: Store, image_id: str) -> str:
    """A stored image as the model services take it: the file's bytes in base64.

    A larger file would fail the request model's length check, in an error that names
    neither the image nor its size; ground_object took it for a bad description.
    """
    path = image_path(store, image_id)
    size = path.stat().st_size
    if size > MAX_IMAGE_BYTES:
        raise ToolError(
            f"{image_id} is a {size / 1_000_000:.1f} MB file, over the "
            f"{MAX_IMAGE_BYTES / 1_000_000:g} MB that the SAM 3 and RemoteSAM services "
            "take; detect_objects and ground_object cannot use it, and trying again "
            "will not help"
        )
    return base64.b64encode(path.read_bytes()).decode("ascii")


def load_result(store: Store, result_id: str) -> dict:
    try:
        return store.result(result_id)
    except NotFound as error:
        raise ToolError(
            f"{error}; use a result_id returned by detect_objects or ground_object"
        ) from error


def pick(instances: list[dict], indices: list[int] | None) -> list[int]:
    """The chosen objects' indices, all of them by default; repeats dropped."""
    if indices is None:
        return list(range(len(instances)))
    for index in indices:
        if not 0 <= index < len(instances):
            raise ToolError(
                f"no object {index}: this result has {len(instances)} objects, "
                f"numbered from 0 to {len(instances) - 1}"
            )
    return list(dict.fromkeys(indices))


async def post_json(
    client: httpx.AsyncClient, service: str, path: str, body: dict
) -> dict:
    """POST to a model service; every failure becomes a ToolError the model can read."""
    try:
        response = await client.post(path, json=body)
    except httpx.TransportError as error:  # refused, timed out, tunnel down
        raise ToolError(
            f"{service} service unreachable at {client.base_url}: "
            f"{type(error).__name__}; is the SSH tunnel open?"
        ) from error
    if response.status_code == 200:
        return response.json()
    # The services answer every error as {"error": ..., "message": ...} (week 2);
    # anything else came from somewhere else, such as a proxy.
    try:
        payload = response.json()
        detail = f"{payload['error']}: {payload['message']}"
    except (ValueError, KeyError, TypeError):
        payload, detail = {}, f"HTTP {response.status_code}"
    if payload.get("error") == "out_of_memory":
        detail += "; try again in a moment"
    raise ToolError(f"{service} service answered {detail}")


def image_block(path: Path) -> dict:
    """A local image as an image_url content block (copied from playground/vision_probe.py,
    because tools/ does not import playground/)."""
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def build_vision_model() -> BaseChatModel:
    """DeepSeek with thinking off, as in playground/vision_probe.py (week 1)."""
    return init_chat_model(
        model="deepseek:deepseek-flash",
        api_key=os.environ["OPENAI_API_KEY"],
        api_base=os.environ["OPENAI_BASE_URL"],
        extra_body={"thinking": {"type": "disabled"}},
    )


@asynccontextmanager
async def real_deps() -> AsyncIterator[Deps]:
    """The real services and model. The HTTP clients are opened once and closed on exit."""
    # A stdio subprocess inherits only HOME, PATH and a few more, so read .env here.
    load_dotenv(ROOT / ".env")
    sam3_url = os.environ.get("RSASK_SAM3_URL", "http://127.0.0.1:8101")
    remotesam_url = os.environ.get("RSASK_REMOTESAM_URL", "http://127.0.0.1:8102")
    async with (
        service_client(sam3_url) as sam3,
        service_client(remotesam_url) as remotesam,
    ):
        yield Deps(Store(), sam3, remotesam, build_vision_model())


def service_client(base_url: str) -> httpx.AsyncClient:
    """An HTTP client for one model service.

    trust_env=False: on the Mac the system proxy would catch 127.0.0.1 too (week 2,
    step 5).
    """
    return httpx.AsyncClient(
        base_url=base_url,
        timeout=60,
        trust_env=False,
        limits=httpx.Limits(keepalive_expiry=KEEP_IDLE_SECONDS),
    )


async def main() -> None:
    async with real_deps() as deps:
        await build_server(deps).run_stdio_async()


if __name__ == "__main__":
    asyncio.run(main())
