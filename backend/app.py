"""The RSAsk backend: uploads, sessions, and answers streamed step by step (week 4),
plus the web page in web/, served at "/" (week 5).

Run from the project root, with the SSH tunnel open and the model services up:
    fastapi dev backend/app.py
or  uvicorn backend.app:app --port 8000
then open http://127.0.0.1:8000/. The tool server starts in the lifespan, not when
this file is imported: fastapi dev imports it twice.
"""

import asyncio
import io
import logging
import uuid
from collections.abc import AsyncIterable, AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Annotated

import anyio
import fastapi
import openai
from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.staticfiles import StaticFiles
from langgraph.errors import GraphRecursionError
from PIL import Image
from starlette.datastructures import State

from agent.runtime import Agent, open_agent
from agent.steps import (
    RECURSION_LIMIT,
    ErrorStep,
    Step,
    run_question,
    steps_of,
    with_images,
)
from backend.schemas import AskRequest, Health, ImageInfo, SessionHistory, SessionInfo
from services.common import (  # the model services take no more
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
)
from tools.store import NotFound, Store

logger = logging.getLogger(__name__)

FORM_BYTES = 64 * 1024  # the multipart form around the file: boundary and headers
SUFFIXES = {"JPEG": ".jpg", "PNG": ".png"}  # Pillow's format name -> the stored suffix
# fastapi.Path, a path parameter; pathlib's Path is for files.
SessionId = Annotated[str, fastapi.Path(pattern=r"^[0-9a-f]{32}$")]
WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def create_app(
    open_agent: Callable[[], AbstractAsyncContextManager[Agent]],
    store: Store,
    web_dir: Path | None = None,
) -> FastAPI:
    """The backend for one agent and one store; the tests pass fakes for both.

    web_dir: the folder of the web page, served at "/"; None serves no page.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with open_agent() as agent:  # the tool server starts here
            app.state.agent = agent
            app.state.running = set()  # ids of the sessions answering right now
            app.state.tasks = set()  # the background runs; the set keeps them alive
            yield
            # Stop unfinished runs and wait for them before the tool server goes. A
            # stopped question is closed the next time its session asks.
            tasks = list(app.state.tasks)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    app = FastAPI(title="RSAsk backend", lifespan=lifespan)

    @app.post("/images", max_body_size=MAX_IMAGE_BYTES + FORM_BYTES)
    async def upload_image(file: UploadFile) -> ImageInfo:
        """Store a JPEG or PNG image; the same bytes always get the same id."""
        data = await file.read()
        if len(data) > MAX_IMAGE_BYTES:  # max_body_size counts the form as well
            message = f"the image is {len(data):,} bytes, over {MAX_IMAGE_BYTES:,}"
            raise HTTPException(413, message)
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.verify()  # reads the whole file without decoding the pixels
                kind, (width, height) = image.format, image.size
        except (OSError, SyntaxError, Image.DecompressionBombError) as error:
            # verify() raises SyntaxError for a PNG with a bad checksum. Pillow's
            # message can show a Python object, so it goes to the log, not the client;
            # as a warning, since uvicorn prints no info lines from the app's loggers.
            logger.warning("upload rejected: %s", error)
            raise HTTPException(400, "not an image this service can read") from error
        if kind not in SUFFIXES:
            raise HTTPException(
                415, f"{kind} images are not supported; send JPEG or PNG"
            )
        if width * height > MAX_IMAGE_PIXELS:
            message = f"the image is {width}x{height}, over {MAX_IMAGE_PIXELS:,} pixels"
            raise HTTPException(400, message)
        image_id = store.add_image(data, SUFFIXES[kind])
        return ImageInfo(image_id=image_id, width=width, height=height)

    @app.get("/images/{image_id}")
    async def get_image(image_id: str) -> FileResponse:
        return FileResponse(found(store.image_path, image_id))

    @app.get("/overlays/{overlay_id}")
    async def get_overlay(overlay_id: str) -> FileResponse:
        """An overlay drawn by draw_overlay; its id is in the tool_result's data."""
        return FileResponse(found(store.overlay_path, overlay_id))

    @app.post("/sessions", status_code=201)
    async def new_session() -> SessionInfo:
        """A new session id; LangGraph keeps the session from its first question on."""
        return SessionInfo(session_id=uuid.uuid4().hex)

    @app.get("/sessions/{session_id}")
    async def session_history(
        session_id: SessionId, request: Request
    ) -> SessionHistory:
        """Every step of the session so far, and whether it is still answering."""
        state = request.app.state
        config = {"configurable": {"thread_id": session_id}}
        snapshot = await state.agent.graph.aget_state(config)
        if snapshot.created_at is None:  # a thread LangGraph has never seen
            raise HTTPException(404, f"no session {session_id}")
        messages = snapshot.values["messages"]
        steps = [step for message in messages for step in steps_of(message)]
        return SessionHistory(steps=steps, running=session_id in state.running)

    async def start_run(
        session_id: SessionId, body: AskRequest, request: Request
    ) -> asyncio.Queue[Step | None]:
        """Every check that can answer 4xx, before the response starts; then the run.

        No await between the busy check and the mark: the event loop switches only at
        an await, so two questions to one session cannot both get through.
        """
        state = request.app.state
        if session_id in state.running:
            raise HTTPException(
                409, "this session is still answering its last question"
            )
        for image_id in body.image_ids:
            found(store.image_path, image_id)
        state.running.add(session_id)
        queue: asyncio.Queue[Step | None] = asyncio.Queue()
        question = with_images(body.text, body.image_ids)
        task = asyncio.create_task(produce(state, session_id, question, queue))
        state.tasks.add(task)
        task.add_done_callback(state.tasks.discard)
        return queue

    @app.post("/sessions/{session_id}/messages", response_class=EventSourceResponse)
    async def ask(
        queue: Annotated[asyncio.Queue[Step | None], Depends(start_run)],
    ) -> AsyncIterable[ServerSentEvent]:
        """Ask a question; its steps come back as server-sent events named by type."""
        # Only passes steps on. A client that leaves cancels this generator, not the
        # run in the background (week 4, step 1).
        while (step := await queue.get()) is not None:
            yield ServerSentEvent(data=step, event=step.type)

    @app.get("/health")
    async def health(request: Request) -> Health:
        return Health(tools=request.app.state.agent.tools)

    if web_dir is not None:
        # Last: a mount at "/" matches every path, so a route added after it would
        # never be reached.
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return app


def found(lookup: Callable[[str], Path], item_id: str) -> Path:
    """The stored file for an id; 404 for a malformed or unknown one."""
    try:
        return lookup(item_id)
    except NotFound as error:
        raise HTTPException(404, str(error)) from error


async def produce(
    state: State, session_id: str, question: str, queue: asyncio.Queue[Step | None]
) -> None:
    """Run one question in the background: its steps into the queue, then None."""
    try:
        async for step in run_question(state.agent.graph, session_id, question):
            queue.put_nowait(step)
    except GraphRecursionError:
        message = f"stopped after {RECURSION_LIMIT} steps; ask again to go on"
        queue.put_nowait(ErrorStep(error="too_many_steps", message=message))
    except openai.OpenAIError as error:  # DeepSeek: key, rate limit, network, 400
        queue.put_nowait(ErrorStep(error="model_error", message=str(error)))
    except anyio.ClosedResourceError:  # the tool server subprocess has exited
        message = "the tool server stopped; restart the backend"
        queue.put_nowait(ErrorStep(error="tool_server_down", message=message))
    except Exception:
        logger.exception("question in session %s failed", session_id)
        message = "unexpected error; see the backend log"
        queue.put_nowait(ErrorStep(error="internal_error", message=message))
    finally:
        state.running.discard(session_id)
        queue.put_nowait(None)


# For fastapi dev and uvicorn; creating the app starts nothing.
app = create_app(open_agent, Store(), WEB_DIR)
