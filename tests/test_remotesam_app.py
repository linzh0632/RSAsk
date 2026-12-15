"""The RemoteSAM service's HTTP layer with a fake predictor: what /ground and /health
answer, and that every error has the shared format from services/common.py.

No torch: app.py imports the predictor only in lifespan, and TestClient runs lifespan
only inside a with block, so these run on the Mac.
"""

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from services.common import HealthResponse, Instance, ServiceError
from services.remotesam.app import app, get_predictor
from services.remotesam.schemas import GroundResponse


class FakePredictor:
    """Stands in for RemoteSamPredictor: keeps what it gets, answers one region."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple] = []

    def predict(self, image, sentence, return_mask=True) -> GroundResponse:
        self.calls.append((image.mode, image.size, sentence, return_mask))
        if self.error:
            raise self.error
        return GroundResponse(
            width=image.width,
            height=image.height,
            sentence=sentence,
            tokens=len(sentence.split()) + 2,
            inference_ms=12.5,
            regions=[Instance(box=(1, 2, 30, 20), score=0.9)],
        )

    def info(self) -> HealthResponse:
        return HealthResponse(
            gpu_model="NVIDIA GeForce RTX 4090", gpu_memory_allocated_gb=1.2
        )


def png(mode: str = "RGB", size: tuple[int, int] = (40, 30)) -> str:
    buffer = io.BytesIO()
    Image.new(mode, size).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


NOT_AN_IMAGE = base64.b64encode(b"hello").decode("ascii")  # valid base64, no image


@pytest.fixture
def use_predictor():
    """Put a fake predictor in place of the real one for one test."""

    def install(predictor: FakePredictor) -> FakePredictor:
        app.dependency_overrides[get_predictor] = lambda: predictor
        return predictor

    yield install
    app.dependency_overrides.clear()


def ground(body: dict, raise_server_exceptions: bool = True):
    # No with block, so lifespan never runs and the real model is never loaded.
    client = TestClient(app, raise_server_exceptions=raise_server_exceptions)
    return client.post("/ground", json=body)


def test_ground_decodes_the_image_and_passes_the_sentence(use_predictor):
    fake = use_predictor(FakePredictor())
    response = ground({"image": png(mode="L"), "sentence": " the ship near the dock "})
    assert response.status_code == 200
    data = response.json()
    assert data["regions"][0]["box"] == [1, 2, 30, 20]
    assert data["truncated"] is False
    # Grayscale in, RGB out; the sentence arrives stripped; masks are on by default.
    assert fake.calls == [("RGB", (40, 30), "the ship near the dock", True)]


def test_invalid_bodies_say_where_the_problem_is(use_predictor):
    fake = use_predictor(FakePredictor())
    chinese = ground({"image": png(), "sentence": "最左边的飞机"})
    typo = ground({"image": png(), "sentence": "a ship", "return_masks": False})
    assert chinese.status_code == typo.status_code == 422
    assert chinese.json()["error"] == "invalid_request"
    assert "body.sentence" in chinese.json()["message"]
    assert "body.return_masks" in typo.json()["message"]
    assert fake.calls == []  # rejected before the predictor


def test_undecodable_images_get_400(use_predictor, monkeypatch):
    use_predictor(FakePredictor())
    not_base64 = ground({"image": "not base64!", "sentence": "a ship"})
    not_an_image = ground({"image": NOT_AN_IMAGE, "sentence": "a ship"})
    monkeypatch.setattr("services.common.MAX_IMAGE_PIXELS", 100)  # 40 x 30 is too big
    too_large = ground({"image": png(), "sentence": "a ship"})
    for response, text in [
        (not_base64, "not valid base64"),
        (not_an_image, "cannot be opened"),
        (too_large, "more than 100 pixels"),
    ]:
        assert response.status_code == 400
        assert response.json()["error"] == "invalid_image"
        assert text in response.json()["message"]


def test_out_of_memory_gets_503(use_predictor):
    use_predictor(FakePredictor(ServiceError("out_of_memory", "the GPU ran out")))
    response = ground({"image": png(), "sentence": "a ship"})
    assert response.status_code == 503
    assert response.json() == {"error": "out_of_memory", "message": "the GPU ran out"}


def test_unexpected_errors_get_500_without_details(use_predictor):
    use_predictor(FakePredictor(RuntimeError("secret detail")))
    response = ground(
        {"image": png(), "sentence": "a ship"}, raise_server_exceptions=False
    )
    assert response.status_code == 500
    assert response.json()["error"] == "internal_error"
    assert "secret detail" not in response.json()["message"]


def test_health_reports_the_gpu(use_predictor):
    use_predictor(FakePredictor())
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json()["gpu_model"] == "NVIDIA GeForce RTX 4090"
