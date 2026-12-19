"""Request and response bodies of the backend; the steps are in agent/steps.py."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from agent.steps import Step
from tools.store import IMAGE_ID

ImageId = Annotated[str, Field(pattern=f"^{IMAGE_ID.pattern}$")]


class ImageInfo(BaseModel):
    image_id: str
    width: int
    height: int


class SessionInfo(BaseModel):
    session_id: str


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=2000)
    image_ids: list[ImageId] = Field(default=[], max_length=2)  # one or two images


class SessionHistory(BaseModel):
    steps: list[Step]
    running: bool  # still answering its last question


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    tools: list[str]
