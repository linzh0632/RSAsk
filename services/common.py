"""What the two model services share: the image field, the instance and error formats,
image decoding and the error handlers.

SAM 3 (week 2) and RemoteSAM (week 3) answer in the same formats, so the tools treat
them alike: an Instance from either can go to box_geometry and draw_overlay, and every
error is {"error", "message"} with the same status codes. No torch here: the tools on
the Mac import these models too.
"""

import base64
import io
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import AfterValidator, BaseModel, Field

# About a 15 MB image file once base64-encoded; a DIOR image is 100-200 KB.
MAX_IMAGE_BASE64_CHARS = 20_000_000
# The largest file whose base64 fits (4 characters for every 3 bytes), so the backend
# and the tool server can turn a larger one away themselves (week 6).
MAX_IMAGE_BYTES = MAX_IMAGE_BASE64_CHARS // 4 * 3  # 15,000,000
# A DIOR image is 800 x 800. SAM 3 returns every mask at full image size, so memory
# grows with the pixel count; a larger image gets a 400 here, not a GPU out of memory.
MAX_IMAGE_PIXELS = 4096 * 4096

Box = tuple[float, float, float, float]  # [x_min, y_min, x_max, y_max] in image pixels

ErrorCode = Literal[
    "invalid_request", "invalid_image", "out_of_memory", "internal_error"
]

# The one place that maps error codes to HTTP status codes; ServiceError and the error
# handlers both read it.
STATUS_CODES: dict[ErrorCode, int] = {
    "invalid_request": 422,  # the JSON body fails the request model; Pydantic finds it
    "invalid_image": 400,  # the body is valid, but the image cannot be decoded
    "out_of_memory": 503,  # CUDA out of memory; the caller may retry later
    "internal_error": 500,  # anything unexpected; the traceback goes to the service log
}


def reject_data_url(image: str) -> str:
    # Week 1 sent images to DeepSeek as data URLs; here the prefix would only fail
    # later, at decoding.
    if image.startswith("data:"):
        raise ValueError(
            "send plain base64, without the 'data:image/...;base64,' prefix"
        )
    return image


# The image field of every request. repr=False keeps the long string out of printed
# requests and logs.
ImageBase64 = Annotated[
    str,
    Field(
        min_length=1,
        max_length=MAX_IMAGE_BASE64_CHARS,
        repr=False,
        description="Base64 of the image file's raw bytes, without a data: prefix.",
    ),
    AfterValidator(reject_data_url),
]


class Rle(BaseModel):
    """COCO RLE mask as pycocotools encodes it; size is ordered as [height, width]."""

    size: tuple[int, int] = Field(description="[height, width] of the original image.")
    counts: str = Field(
        description="COCO compressed RLE; pycocotools returns bytes, sent as ASCII."
    )


class Instance(BaseModel):
    """One object found by SAM 3, or one region found by RemoteSAM; mask is None when
    masks are not requested."""

    box: Box = Field(
        description="[x_min, y_min, x_max, y_max] in pixels of the original image."
    )
    score: float = Field(ge=0.0, le=1.0)
    mask: Rle | None = None


class HealthResponse(BaseModel):
    """Service and GPU status for GET /health."""

    status: Literal["ok"] = "ok"
    gpu_model: str = Field(
        description="torch.cuda.get_device_name(), e.g. 'NVIDIA GeForce RTX 4090'."
    )
    # Use decimal GB; convert from bytes by dividing by 1_000_000_000.
    gpu_memory_allocated_gb: float = Field(
        description="torch.cuda.memory_allocated() of this service; nvidia-smi shows "
        "more, because it also counts the CUDA context and PyTorch's cache."
    )


class ErrorResponse(BaseModel):
    """Body of every error response; the HTTP status comes from STATUS_CODES."""

    error: ErrorCode
    message: str


class ServiceError(Exception):
    """Expected error raised by a predictor or an endpoint; the handler below turns it
    into an ErrorResponse."""

    def __init__(self, error: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.error = error
        self.message = message
        self.status_code = STATUS_CODES[error]


def decode_image(data: str) -> Image.Image:
    """Base64 text -> RGB PIL image.

    The JSON was valid, so an unusable image is a 400 invalid_image, not a 422
    invalid_request.
    """
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError as error:  # binascii.Error and non-ASCII text are ValueErrors
        raise ServiceError(
            "invalid_image", f"image is not valid base64: {error}"
        ) from error
    try:
        with Image.open(io.BytesIO(raw)) as image:
            width, height = image.size  # open() has read only the file header so far
            if width * height > MAX_IMAGE_PIXELS:
                raise ServiceError(
                    "invalid_image",
                    f"image is {width}x{height}, more than {MAX_IMAGE_PIXELS:,} pixels",
                )
            # convert() decodes every pixel, so a cut-off file fails here rather than
            # inside the model.
            return image.convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        # UnidentifiedImageError (the bytes are no image at all) is an OSError too.
        raise ServiceError(
            "invalid_image", f"image cannot be opened: {error}"
        ) from error


# For /docs: every error has the same ErrorResponse body; the status codes come from
# STATUS_CODES. Pass it as responses= on each endpoint.
ERROR_RESPONSES = {
    status: {"model": ErrorResponse, "description": f'"error": "{error}"'}
    for error, status in STATUS_CODES.items()
}


def error_response(error: ErrorCode, message: str) -> JSONResponse:
    """Every error leaves a service as {"error", "message"}, with its status from
    STATUS_CODES."""
    body = ErrorResponse(error=error, message=message)
    return JSONResponse(status_code=STATUS_CODES[error], content=body.model_dump())


async def service_error_handler(request: Request, exc: ServiceError) -> JSONResponse:
    """Errors raised on purpose: invalid_image in decode_image, out_of_memory in a
    predictor."""
    return error_response(exc.error, exc.message)


async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """The body does not fit the request model: say where each problem is."""
    message = "; ".join(
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
        for error in exc.errors()
    )
    return error_response("invalid_request", message)


async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Anything else is a bug or a broken GPU: answer 500 internal_error.

    Not logged here: after this response is sent, Starlette raises the exception again,
    and uvicorn logs it with the full traceback under "Exception in ASGI application".
    """
    return error_response(
        "internal_error",
        f"unexpected {type(exc).__name__}; the traceback is in the service log",
    )


def add_error_handlers(app: FastAPI) -> None:
    """Give a service the three handlers above, so all errors share one format."""
    app.add_exception_handler(ServiceError, service_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(Exception, unexpected_error_handler)
