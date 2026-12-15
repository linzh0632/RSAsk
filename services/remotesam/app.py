"""RemoteSAM grounding service: POST /ground finds the region one English sentence
describes in one image, GET /health reports the GPU.

Runs on the GPU server in the remotesam env. From the project root, inside tmux:

    CUDA_VISIBLE_DEVICES=1 uvicorn services.remotesam.app:app --host 127.0.0.1 --port 8102

As with the SAM 3 service: only 127.0.0.1, reached from the Mac through the SSH tunnel,
and one worker, because every worker would load its own copy of the model.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Protocol

from fastapi import Depends, FastAPI, Request
from PIL import Image

from ..common import ERROR_RESPONSES, HealthResponse, add_error_handlers, decode_image
from .schemas import GroundRequest, GroundResponse

logger = logging.getLogger(__name__)


class Predictor(Protocol):
    """What the endpoints use of RemoteSamPredictor; the tests pass a fake."""

    def predict(
        self, image: Image.Image, sentence: str, return_mask: bool = True
    ) -> GroundResponse: ...

    def info(self) -> HealthResponse: ...


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load RemoteSAM once, before the first request."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # Imported here rather than at the top, so importing app.py needs no torch.
    from .predictor import RemoteSamPredictor

    app.state.predictor = RemoteSamPredictor.load()
    yield


app = FastAPI(title="RSAsk RemoteSAM service", lifespan=lifespan)
add_error_handlers(app)  # the same error format as the SAM 3 service


async def get_predictor(request: Request) -> Predictor:
    """The predictor lifespan loaded; async def for the same reason as in the SAM 3 app:
    a plain def would wait for a worker thread behind busy /ground requests."""
    return request.app.state.predictor


PredictorDep = Annotated[Predictor, Depends(get_predictor)]


@app.post("/ground", responses=ERROR_RESPONSES)
def ground(body: GroundRequest, predictor: PredictorDep) -> GroundResponse:
    """Segment what the sentence describes; one region per connected part of the mask.

    A plain def, like /detect: it runs in a worker thread, so waiting for the GPU does
    not block the event loop.
    """
    image = decode_image(body.image)
    response = predictor.predict(image, body.sentence, body.return_mask)
    logger.info(
        "ground %dx%d %r (%d tokens): %d regions; GPU %.1f ms",
        response.width,
        response.height,
        response.sentence,
        response.tokens,
        len(response.regions),
        response.inference_ms,
    )
    return response


@app.get("/health")
async def health(predictor: PredictorDep) -> HealthResponse:
    """GPU name and allocated memory; async def, so it answers while /ground is busy."""
    return predictor.info()
