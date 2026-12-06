"""Toy FastAPI service for week 2, step 2: validation, one error format, def vs async def, testing.

Run from the project root, then open http://127.0.0.1:8000/docs
    fastapi dev playground/toy_service.py
"""

import asyncio
import time
from typing import Annotated

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

Box = tuple[float, float, float, float]  # [x_min, y_min, x_max, y_max]
Seconds = Annotated[float, Query(gt=0, le=10)]

app = FastAPI(title="RSAsk toy service")


class AreaRequest(BaseModel):
    boxes: list[Box] = Field(min_length=1)

    @field_validator("boxes")
    @classmethod
    def check_corners(cls, boxes: list[Box]) -> list[Box]:
        for index, (x_min, y_min, x_max, y_max) in enumerate(boxes):
            if x_max <= x_min:
                raise ValueError(f"box {index}: x_max must be greater than x_min")
            if y_max <= y_min:
                raise ValueError(f"box {index}: y_max must be greater than y_min")
        return boxes


class AreaResponse(BaseModel):
    count: int
    total_area: float


class ErrorResponse(BaseModel):
    error: str
    message: str


# Without this, /docs shows FastAPI's default 422 body, which the handler below no longer returns.
INVALID_REQUEST = {422: {"model": ErrorResponse, "description": "Invalid request"}}


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Turn FastAPI's default 422 body into {"error", "message"}, keeping where each error is."""
    message = "; ".join(
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors()
    )
    return JSONResponse(status_code=422, content={"error": "invalid_request", "message": message})


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/area", responses=INVALID_REQUEST)
async def calculate_area(body: AreaRequest) -> AreaResponse:
    # async def is fine here: the work is tiny and nothing blocks.
    total_area = sum((x_max - x_min) * (y_max - y_min) for x_min, y_min, x_max, y_max in body.boxes)
    return AreaResponse(count=len(body.boxes), total_area=total_area)


# Experiment for step 2, item 4: request one of these, then /health, and compare how long /health waits.
@app.get("/sleep_sync", responses=INVALID_REQUEST)
def sleep_sync(seconds: Seconds = 3.0) -> dict[str, float]:
    """Plain def runs in a worker thread, so other requests are still served."""
    time.sleep(seconds)
    return {"slept": seconds}


@app.get("/sleep_async", responses=INVALID_REQUEST)
async def sleep_async(seconds: Seconds = 3.0) -> dict[str, float]:
    """A blocking call inside async def stops the event loop, so every other request waits."""
    time.sleep(seconds)
    return {"slept": seconds}


@app.get("/sleep_await", responses=INVALID_REQUEST)
async def sleep_await(seconds: Seconds = 3.0) -> dict[str, float]:
    """await hands control back to the event loop, so other requests are served meanwhile."""
    await asyncio.sleep(seconds)
    return {"slept": seconds}
