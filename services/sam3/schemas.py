"""Request and response models for the SAM 3 model service.

No torch: app.py uses these on the GPU server, and the tools import them on the Mac to
build requests and parse responses, so both sides share one definition. What the two
model services share (the image field, Instance, the error format) lives in
services/common.py.
"""

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

# Defined here in week 2 and moved to common.py in week 3; imported here as well, so
# code that imports them from this module, such as the week-2 tests, keeps working.
from ..common import (  # noqa: F401
    MAX_IMAGE_BASE64_CHARS,
    STATUS_CODES,
    Box,
    ErrorCode,
    ErrorResponse,
    HealthResponse,
    ImageBase64,
    Instance,
    Rle,
    ServiceError,
)

MAX_PROMPTS = 8
# SAM 3 reads at most 32 text tokens and silently cuts the rest; prompts are short noun
# phrases.
MAX_PROMPT_CHARS = 64


class DetectRequest(BaseModel):
    """Request body for POST /detect."""

    # Unknown fields are errors, so a typo such as "return_mask" is not ignored.
    model_config = ConfigDict(extra="forbid")

    image: ImageBase64
    prompts: list[str] = Field(
        min_length=1,
        max_length=MAX_PROMPTS,
        description="Short English noun phrases, e.g. ['car', 'truck']; results keep "
        "this order.",
    )
    threshold: float = Field(
        default=0.5,
        ge=0.1,
        le=1.0,
        description="Minimum score, shared by all prompts in this request.",
    )
    return_masks: bool = Field(
        default=True, description="False returns boxes and scores only."
    )

    @field_validator("prompts")
    @classmethod
    def strip_and_check_prompts(cls, prompts: list[str]) -> list[str]:
        # Trim whitespace first, then reject blank, non-English and overly long prompts.
        prompts = [prompt.strip() for prompt in prompts]
        for index, prompt in enumerate(prompts):
            if not prompt:
                raise ValueError(f"prompt {index} is blank")
            if not prompt.isascii():
                raise ValueError(f"prompt {index} must be English: {prompt!r}")
            if len(prompt) > MAX_PROMPT_CHARS:
                raise ValueError(
                    f"prompt {index} is longer than {MAX_PROMPT_CHARS} characters"
                )
        # SAM 3 lowercases prompts, so "Car" and "car" would run the same search twice.
        lowered = [prompt.lower() for prompt in prompts]
        repeated = sorted({prompt for prompt in lowered if lowered.count(prompt) > 1})
        if repeated:
            raise ValueError(f"repeated prompts: {', '.join(repeated)}")
        return prompts


class PromptResult(BaseModel):
    """Detections for one prompt."""

    prompt: str
    instances: list[Instance]

    # Computed from instances, so the two never disagree; it still appears in the JSON.
    @computed_field
    @property
    def count(self) -> int:
        return len(self.instances)


class DetectResponse(BaseModel):
    """Complete response for POST /detect."""

    width: int = Field(gt=0, description="Width of the original image in pixels.")
    height: int = Field(gt=0, description="Height of the original image in pixels.")
    threshold: float
    inference_ms: float = Field(
        ge=0.0,
        description="GPU time for set_image and all prompts; excludes decoding and RLE "
        "encoding.",
    )
    results: list[PromptResult] = Field(
        description="One entry per prompt, in request order."
    )
