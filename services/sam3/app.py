"""SAM 3 model service: POST /detect finds what English text prompts name in one image,
GET /health reports the GPU.

Runs on the GPU server in the sam3 env. From the project root, inside tmux:

    CUDA_VISIBLE_DEVICES=0 uvicorn services.sam3.app:app --host 127.0.0.1 --port 8101

Only 127.0.0.1, because the service has no login; the Mac reaches it through an SSH
tunnel, `ssh -N -L 8101:127.0.0.1:8101 double_4090`. One worker (uvicorn's default),
because every worker is a separate process that would load its own copy of the model.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Protocol

from fastapi import Depends, FastAPI, Request
from PIL import Image

from ..common import ERROR_RESPONSES, HealthResponse, add_error_handlers, decode_image
from .schemas import DetectRequest, DetectResponse

logger = logging.getLogger(__name__)


class Predictor(Protocol):
    """What the endpoints use of Sam3Predictor. Any object with these two methods will
    do, so app.py needs neither torch nor SAM 3 until lifespan loads the real one."""

    def predict(
        self,
        image: Image.Image,
        prompts: list[str],
        threshold: float,
        return_masks: bool = True,
    ) -> DetectResponse: ...

    def info(self) -> HealthResponse: ...


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load SAM 3 once, before the first request: uvicorn starts accepting requests
    after this."""
    # uvicorn sets up only its own loggers. Without this line, the INFO lines of
    # services.sam3 (the load time, one line per request) would not show up in tmux.
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # Imported here rather than at the top, so importing app.py needs no torch.
    from .predictor import Sam3Predictor

    app.state.predictor = Sam3Predictor.load()  # build the model, load weights, warm up
    yield
    # Nothing to free by hand: when uvicorn stops, the process exits and its GPU memory
    # goes with it.


app = FastAPI(title="RSAsk SAM 3 service", lifespan=lifespan)
add_error_handlers(app)  # every error as {"error", "message"}; see services/common.py


async def get_predictor(request: Request) -> Predictor:
    """The predictor lifespan loaded; a test can swap it with app.dependency_overrides.

    async def although nothing is awaited: FastAPI runs a plain def dependency in a
    worker thread, so /health would have to wait for a free thread behind busy /detect
    requests.
    """
    return request.app.state.predictor


PredictorDep = Annotated[Predictor, Depends(get_predictor)]


@app.post("/detect", responses=ERROR_RESPONSES)
def detect(body: DetectRequest, predictor: PredictorDep) -> DetectResponse:
    """Find the objects each prompt names in one image.

    A plain def: FastAPI runs it in a worker thread, so decoding the image and waiting
    for the GPU do not block the event loop. The predictor's lock makes requests that
    arrive together take turns.
    """
    image = decode_image(body.image)
    response = predictor.predict(image, body.prompts, body.threshold, body.return_masks)
    counts = ", ".join(f"{result.prompt} {result.count}" for result in response.results)
    logger.info(
        "detect %dx%d at %.2f: %s; GPU %.1f ms",
        response.width,
        response.height,
        response.threshold,
        counts,
        response.inference_ms,
    )
    return response


@app.get("/health")
async def health(predictor: PredictorDep) -> HealthResponse:
    """GPU name and the memory this service has allocated.

    async def on purpose: info() returns at once and never waits for the GPU, so /health
    runs on the event loop and still answers while every worker thread is busy with
    /detect.
    """
    return predictor.info()
