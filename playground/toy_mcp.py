"""Week 3, step 2: the week-1 area tool as an MCP server.

A client starts this file as a subprocess and talks to it over stdin and stdout,
so stdout belongs to the protocol: never print() here, log to stderr instead.
"""

import asyncio
import time
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field

# WARNING: at the default INFO, every call writes a "Processing request" line to stderr.
mcp = FastMCP("toy", log_level="WARNING")

Box = tuple[float, float, float, float]  # [x_min, y_min, x_max, y_max] in pixels


class AreaResult(BaseModel):
    count: int
    total_area: float


@mcp.tool()
def get_area(
    boxes: Annotated[
        list[Box],
        Field(
            min_length=1, description="Boxes as [x_min, y_min, x_max, y_max] in pixels."
        ),
    ],
) -> AreaResult:
    """Add up the areas of some boxes. Overlaps are counted twice."""
    for index, (x_min, y_min, x_max, y_max) in enumerate(boxes):
        if x_max <= x_min or y_max <= y_min:
            raise ToolError(f"box {index} has x_max <= x_min or y_max <= y_min")
    return AreaResult(
        count=len(boxes), total_area=sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
    )


@mcp.tool()
def sleep_sync(seconds: float) -> str:
    """Experiment only: block for a while, as a synchronous HTTP or GPU call would."""
    time.sleep(seconds)
    return "done"


@mcp.tool()
async def sleep_async(seconds: float) -> str:
    """Experiment only: wait for a while without blocking, as an awaited HTTP call would."""
    await asyncio.sleep(seconds)
    return "done"


if __name__ == "__main__":
    mcp.run()  # stdio by default
