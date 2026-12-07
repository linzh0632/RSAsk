"""SAM 3 model service: POST /detect finds what English text prompts name in one image,
GET /health reports the GPU.

Runs on the GPU server in the sam3 env. From the project root, inside tmux:

    CUDA_VISIBLE_DEVICES=0 uvicorn services.sam3.app:app --host 127.0.0.1 --port 8101

Only 127.0.0.1, because the service has no login; the Mac reaches it through an SSH tunnel,
`ssh -N -L 8101:127.0.0.1:8101 double_4090`. One worker (uvicorn's default), because every
worker is a separate process that would load its own copy of the model.
"""

import base64
import io
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Protocol

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from PIL import Image

from .schemas import (
    STATUS_CODES,
    DetectRequest,
    DetectResponse,
    ErrorCode,
    ErrorResponse,
    HealthResponse,
    ServiceError,
)

logger = logging.getLogger(__name__)

# A DIOR image is 800 x 800. SAM 3 returns every mask at full image size, so memory grows with the
# pixel count; a larger image gets a 400 here rather than an out-of-memory error inside SAM 3.
MAX_IMAGE_PIXELS = 4096 * 4096


class Predictor(Protocol):
    """What the endpoints use of Sam3Predictor. Any object with these two methods will do, so
    app.py needs neither torch nor SAM 3 until lifespan loads the real one."""

    def predict(self, image: Image.Image, prompts: list[str], threshold: float,
                return_masks: bool = True) -> DetectResponse: ...

    def info(self) -> HealthResponse: ...


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load SAM 3 once, before the first request: uvicorn starts accepting requests after this."""
    # uvicorn sets up only its own loggers. Without this line, the INFO lines of services.sam3
    # (the load time, one line per request) would not show up in the tmux window.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Imported here rather than at the top, so importing app.py needs no torch.
    from .predictor import Sam3Predictor

    app.state.predictor = Sam3Predictor.load()  # build the model, load the weights, warm up
    yield
    # Nothing to free by hand: when uvicorn stops, the process exits and its GPU memory goes with it.


app = FastAPI(title="RSAsk SAM 3 service", lifespan=lifespan)

# For /docs: every error has the same ErrorResponse body; the status codes come from STATUS_CODES.
ERROR_RESPONSES = {
    status: {"model": ErrorResponse, "description": f'"error": "{error}"'}
    for error, status in STATUS_CODES.items()
}


async def get_predictor(request: Request) -> Predictor:
    """The predictor lifespan loaded; a test can swap it with app.dependency_overrides.

    async def although nothing is awaited: FastAPI runs a plain def dependency in a worker
    thread, so /health would have to wait for a free thread behind busy /detect requests.
    """
    return request.app.state.predictor


PredictorDep = Annotated[Predictor, Depends(get_predictor)]


def error_response(error: ErrorCode, message: str) -> JSONResponse:
    """Every error leaves the service as {"error", "message"}, with its status from STATUS_CODES."""
    body = ErrorResponse(error=error, message=message)
    return JSONResponse(status_code=STATUS_CODES[error], content=body.model_dump())


@app.exception_handler(ServiceError)
async def service_error_handler(request: Request, exc: ServiceError) -> JSONResponse:
    """Errors raised on purpose: invalid_image in decode_image, out_of_memory in the predictor."""
    return error_response(exc.error, exc.message)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """The body does not fit DetectRequest: say where each problem is, as in step 2."""
    message = "; ".join(
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors()
    )
    return error_response("invalid_request", message)


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Anything else is a bug or a broken GPU: answer 500 internal_error.

    Not logged here: after this response is sent, Starlette raises the exception again, and uvicorn
    logs it with the full traceback under "Exception in ASGI application".
    """
    return error_response("internal_error", f"unexpected {type(exc).__name__}; the traceback is in the service log")


def decode_image(data: str) -> Image.Image:
    """Base64 text -> RGB PIL image.

    The JSON was valid, so an unusable image is a 400 invalid_image, not a 422 invalid_request.
    """
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError as error:  # binascii.Error, and text that is not ASCII, are both ValueErrors
        raise ServiceError("invalid_image", f"image is not valid base64: {error}") from error
    try:
        with Image.open(io.BytesIO(raw)) as image:
            width, height = image.size  # open() has read only the file header so far
            if width * height > MAX_IMAGE_PIXELS:
                raise ServiceError("invalid_image", f"image is {width}x{height}, more than {MAX_IMAGE_PIXELS:,} pixels")
            # convert() decodes every pixel, so a cut-off file fails here rather than inside SAM 3.
            return image.convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        # UnidentifiedImageError (the bytes are no image at all) is an OSError too.
        raise ServiceError("invalid_image", f"image cannot be opened: {error}") from error


@app.post("/detect", responses=ERROR_RESPONSES)
def detect(body: DetectRequest, predictor: PredictorDep) -> DetectResponse:
    """Find the objects each prompt names in one image.

    A plain def: FastAPI runs it in a worker thread, so decoding the image and waiting for the GPU
    do not block the event loop. The predictor's lock makes requests that arrive together take turns.
    """
    image = decode_image(body.image)
    response = predictor.predict(image, body.prompts, body.threshold, body.return_masks)
    counts = ", ".join(f"{result.prompt} {result.count}" for result in response.results)
    logger.info("detect %dx%d at %.2f: %s; GPU %.1f ms",
                response.width, response.height, response.threshold, counts, response.inference_ms)
    return response


@app.get("/health")
async def health(predictor: PredictorDep) -> HealthResponse:
    """GPU name and the memory this service has allocated.

    async def on purpose: info() returns at once and never waits for the GPU, so /health runs on
    the event loop and still answers while every worker thread is busy with /detect.
    """
    return predictor.info()
