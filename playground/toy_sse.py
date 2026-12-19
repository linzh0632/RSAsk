"""Week 4, step 1: Server-Sent Events with FastAPI, and what a client leaving does.

From the project root: uvicorn playground.toy_sse:app --port 8765
then watch it with curl -N, as in the week-4 guide.
"""

import asyncio
import time
from collections.abc import AsyncIterable
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel

app = FastAPI()
started = time.monotonic()
tasks: set[asyncio.Task] = set()  # asyncio keeps only weak references to tasks


def log(text: str) -> None:
    """Print to the uvicorn terminal, with the seconds since the server started."""
    print(f"{time.monotonic() - started:6.2f} s  {text}", flush=True)


class Tick(BaseModel):
    i: int
    text: str


@app.post("/formats", response_class=EventSourceResponse)
async def formats():
    """The same Chinese text in four ways; compare the data lines."""
    yield {"i": 0, "text": "字典"}
    yield Tick(i=1, text="模型")
    yield ServerSentEvent(data=Tick(i=2, text="模型，带事件名"), event="tick")
    yield ServerSentEvent(raw_data="原样的文字，不转 JSON", event="raw")


@app.post("/typed", response_class=EventSourceResponse)
async def typed() -> AsyncIterable[Tick]:
    """With the item type declared, FastAPI checks each item against it."""
    yield Tick(i=0, text="声明了类型")


@app.post("/direct", response_class=EventSourceResponse)
async def direct() -> AsyncIterable[ServerSentEvent]:
    """The work runs inside the generator, so a client leaving stops it."""
    try:
        for i in range(5):
            await asyncio.sleep(1)  # stands for a call to DeepSeek or a tool
            log(f"direct: step {i}")
            yield ServerSentEvent(data=Tick(i=i, text="做完一步"), event="tick")
        log("direct: finished")
    except asyncio.CancelledError:
        log("direct: cancelled")
        raise


@app.post("/background", response_class=EventSourceResponse)
async def background() -> AsyncIterable[ServerSentEvent]:
    """The work runs in a task; the generator only passes on what the task puts in
    the queue. A client leaving stops the generator, not the task."""
    queue: asyncio.Queue[Tick | None] = asyncio.Queue()

    async def work() -> None:
        for i in range(5):
            await asyncio.sleep(1)
            log(f"task: step {i}")
            queue.put_nowait(Tick(i=i, text="做完一步"))
        log("task: finished")
        queue.put_nowait(None)  # tells the generator that the work is over

    task = asyncio.create_task(work())
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    try:
        while (tick := await queue.get()) is not None:
            yield ServerSentEvent(data=tick, event="tick")
    finally:
        log("background: stream closed")


@app.post("/slow", response_class=EventSourceResponse)
async def slow() -> AsyncIterable[ServerSentEvent]:
    """Nothing to send for 20 seconds: FastAPI sends a ': ping' comment at 15."""
    await asyncio.sleep(20)
    yield ServerSentEvent(data=Tick(i=0, text="终于好了"), event="tick")


def session_is_busy() -> None:
    raise HTTPException(409, "this session is still answering")


@app.post("/busy", response_class=EventSourceResponse)
async def busy(
    _: Annotated[None, Depends(session_is_busy)],
) -> AsyncIterable[ServerSentEvent]:
    """Checked in a dependency, before the response starts: a real 409."""
    yield ServerSentEvent(data=Tick(i=0, text="不会到这里"))


@app.post("/late-error", response_class=EventSourceResponse)
async def late_error() -> AsyncIterable[ServerSentEvent]:
    """Raised inside the generator, after the 200 has gone out."""
    raise HTTPException(409, "too late for a status code")
    yield ServerSentEvent(data=Tick(i=0, text="不会到这里"))
