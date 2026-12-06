"""Tests for services/sam3/schemas.py: which requests are rejected, and what responses look like.

Pydantic only, so they run on the Mac. From the project root: python -m pytest tests -q
"""

import json
from typing import get_args

import pytest
from pydantic import ValidationError

from services.sam3.schemas import (
    MAX_IMAGE_BASE64_CHARS,
    MAX_PROMPT_CHARS,
    STATUS_CODES,
    DetectRequest,
    DetectResponse,
    ErrorCode,
    ErrorResponse,
    HealthResponse,
    Instance,
    PromptResult,
    Rle,
    ServiceError,
)

IMAGE = "aGVsbG8="  # any non-empty base64; the schemas never decode it


def make_request(**changes) -> DetectRequest:
    body = {"image": IMAGE, "prompts": ["car", "truck"]}
    body.update(changes)
    return DetectRequest.model_validate(body)


def test_defaults_and_stripped_prompts():
    request = make_request(prompts=["  storage tank ", "ship"])
    assert request.prompts == ["storage tank", "ship"]
    assert request.threshold == 0.5
    assert request.return_masks is True


def test_printed_request_hides_the_image():
    assert IMAGE not in repr(make_request())


@pytest.mark.parametrize(
    ("changes", "field", "text"),
    [
        ({"image": ""}, "image", "at least 1 character"),
        ({"image": "data:image/jpeg;base64," + IMAGE}, "image", "without the 'data:"),
        ({"prompts": []}, "prompts", "at least 1 item"),
        ({"prompts": [f"word{i}" for i in range(9)]}, "prompts", "at most 8 items"),
        ({"prompts": "car"}, "prompts", "valid list"),
        ({"prompts": ["car", "  "]}, "prompts", "prompt 1 is blank"),
        ({"prompts": ["飞机"]}, "prompts", "must be English"),
        ({"prompts": ["a" * (MAX_PROMPT_CHARS + 1)]}, "prompts", "longer than"),
        ({"prompts": ["car", "Car "]}, "prompts", "repeated prompts: car"),
        ({"threshold": 0.05}, "threshold", "greater than or equal to"),
        ({"threshold": 2}, "threshold", "less than or equal to"),
        ({"return_mask": False}, "return_mask", "Extra inputs are not permitted"),  # typo of return_masks
    ],
)
def test_invalid_requests_are_rejected(changes, field, text):
    with pytest.raises(ValidationError) as info:
        make_request(**changes)
    error = info.value.errors()[0]
    assert error["loc"][0] == field
    assert text in error["msg"]


def test_missing_image_is_rejected():
    with pytest.raises(ValidationError) as info:
        DetectRequest.model_validate({"prompts": ["car"]})
    assert info.value.errors()[0]["loc"] == ("image",)


def test_image_length_is_capped():
    with pytest.raises(ValidationError) as info:
        make_request(image="A" * (MAX_IMAGE_BASE64_CHARS + 1))
    assert info.value.errors()[0]["type"] == "string_too_long"


def make_response() -> DetectResponse:
    return DetectResponse(
        width=800,
        height=800,
        threshold=0.5,
        inference_ms=95.3,
        results=[
            PromptResult(
                prompt="airplane",
                instances=[
                    Instance(box=(312.5, 101.2, 371.0, 160.8), score=0.95, mask=Rle(size=(800, 800), counts="abc")),
                    Instance(box=(10, 10, 20, 20), score=0.6),
                ],
            ),
            PromptResult(prompt="car", instances=[]),
        ],
    )


def test_count_is_computed_from_instances():
    data = json.loads(make_response().model_dump_json())
    assert [result["count"] for result in data["results"]] == [2, 0]
    assert data["results"][0]["instances"][1]["mask"] is None


def test_response_survives_a_json_round_trip():
    # What the week-3 tool does with the reply: parse the JSON back into the same models.
    response = make_response()
    assert DetectResponse.model_validate_json(response.model_dump_json()) == response


def test_scores_must_be_probabilities():
    with pytest.raises(ValidationError):
        Instance(box=(0, 0, 1, 1), score=3.2)


def test_health_status_defaults_to_ok():
    health = HealthResponse(gpu_model="NVIDIA GeForce RTX 4090", gpu_memory_allocated_gb=3.6)
    assert health.status == "ok"


def test_every_error_code_has_a_status():
    assert set(STATUS_CODES) == set(get_args(ErrorCode))


def test_service_error_takes_its_status_from_the_table():
    error = ServiceError("invalid_image", "cannot decode the image")
    assert (error.status_code, error.error, str(error)) == (400, "invalid_image", "cannot decode the image")


def test_unknown_error_codes_are_rejected():
    with pytest.raises(ValidationError):
        ErrorResponse(error="not_found", message="no such thing")
