"""Request, response and error models for the SAM 3 model service.

Pydantic only, no torch: app.py uses these on the GPU server, and the week-3 tools import them
on the Mac to build requests and parse responses, so both sides share one definition.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

# About a 15 MB image file once base64-encoded; a DIOR image is 100-200 KB.
MAX_IMAGE_BASE64_CHARS = 20_000_000
MAX_PROMPTS = 8
# SAM 3 reads at most 32 text tokens and silently cuts the rest; prompts are short noun phrases.
MAX_PROMPT_CHARS = 64

Box = tuple[float, float, float, float]  # [x_min, y_min, x_max, y_max] in pixels of the original image

ErrorCode = Literal["invalid_request", "invalid_image", "out_of_memory", "internal_error"]

# The one place that maps error codes to HTTP status codes; ServiceError and app.py both read it.
STATUS_CODES: dict[ErrorCode, int] = {
    "invalid_request": 422,  # the JSON body fails DetectRequest; Pydantic finds it
    "invalid_image": 400,  # the body is valid, but the image cannot be decoded; found in the endpoint
    "out_of_memory": 503,  # CUDA out of memory; the caller may retry later
    "internal_error": 500,  # anything unexpected; the full traceback goes to the server log
}


class DetectRequest(BaseModel):
    """Request body for POST /detect."""

    # Unknown fields are errors, so a typo such as "return_mask" is not silently ignored.
    model_config = ConfigDict(extra="forbid")

    # Accept raw image bytes as base64; the service checks whether they decode to an image.
    # repr=False keeps the long string out of printed requests and logs.
    image: str = Field(
        min_length=1,
        max_length=MAX_IMAGE_BASE64_CHARS,
        repr=False,
        description="Base64 of the image file's raw bytes, without a data: prefix.",
    )
    prompts: list[str] = Field(
        min_length=1,
        max_length=MAX_PROMPTS,
        description="Short English noun phrases, e.g. ['car', 'truck']; results keep this order.",
    )
    threshold: float = Field(
        default=0.5, ge=0.1, le=1.0, description="Minimum score, shared by all prompts in this request."
    )
    return_masks: bool = Field(default=True, description="False returns boxes and scores only.")

    @field_validator("image")
    @classmethod
    def reject_data_url(cls, image: str) -> str:
        # Week 1 sent images to DeepSeek as data URLs; here the prefix would only fail later, at decoding.
        if image.startswith("data:"):
            raise ValueError("send plain base64, without the 'data:image/...;base64,' prefix")
        return image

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
                raise ValueError(f"prompt {index} is longer than {MAX_PROMPT_CHARS} characters")
        # SAM 3 lowercases prompts, so "Car" and "car" would run the same search twice.
        lowered = [prompt.lower() for prompt in prompts]
        repeated = sorted({prompt for prompt in lowered if lowered.count(prompt) > 1})
        if repeated:
            raise ValueError(f"repeated prompts: {', '.join(repeated)}")
        return prompts


class Rle(BaseModel):
    """COCO RLE mask as pycocotools encodes it; size is ordered as [height, width]."""

    size: tuple[int, int] = Field(description="[height, width] of the original image.")
    counts: str = Field(description="COCO compressed RLE; pycocotools returns bytes, sent as an ASCII string.")


class Instance(BaseModel):
    """One detected object; mask is None when masks are not requested."""

    box: Box = Field(description="[x_min, y_min, x_max, y_max] in pixels of the original image.")
    score: float = Field(ge=0.0, le=1.0)
    mask: Rle | None = None


class PromptResult(BaseModel):
    """Detections for one prompt."""

    prompt: str
    instances: list[Instance]

    # Computed from instances, so the two can never disagree; it still appears in the JSON.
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
        ge=0.0, description="GPU time for set_image and all prompts; excludes decoding and RLE encoding."
    )
    results: list[PromptResult] = Field(description="One entry per prompt, in request order.")


class HealthResponse(BaseModel):
    """Service and GPU status for GET /health."""

    status: Literal["ok"] = "ok"
    gpu_model: str = Field(description="torch.cuda.get_device_name(), e.g. 'NVIDIA GeForce RTX 4090'.")
    # Use decimal GB; convert from bytes by dividing by 1_000_000_000.
    gpu_memory_allocated_gb: float = Field(
        description="torch.cuda.memory_allocated() of this service; nvidia-smi shows more, "
        "because it also counts the CUDA context and PyTorch's cache."
    )


class ErrorResponse(BaseModel):
    """Body of every error response; the HTTP status comes from STATUS_CODES."""

    error: ErrorCode
    message: str


class ServiceError(Exception):
    """Expected error raised by predictor.py and app.py; app.py turns it into an ErrorResponse."""

    def __init__(self, error: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.error = error
        self.message = message
        self.status_code = STATUS_CODES[error]
