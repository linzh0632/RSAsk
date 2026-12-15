"""Tests for services/remotesam/schemas.py: which requests are rejected, and what
responses look like. Pydantic only, so they run on the Mac.
"""

import json

import pytest
from pydantic import ValidationError

from services.common import Instance, Rle
from services.remotesam.schemas import (
    MAX_SENTENCE_CHARS,
    MAX_TOKENS,
    GroundRequest,
    GroundResponse,
)

IMAGE = "aGVsbG8="  # any non-empty base64; the schemas never decode it


def make_request(**changes) -> GroundRequest:
    body = {"image": IMAGE, "sentence": "the airplane on the far left"}
    body.update(changes)
    return GroundRequest.model_validate(body)


def test_defaults_and_stripped_sentence():
    request = make_request(sentence="  the ship next to the bridge ")
    assert request.sentence == "the ship next to the bridge"
    assert request.return_mask is True
    assert IMAGE not in repr(request)  # the shared image field hides itself


@pytest.mark.parametrize(
    ("changes", "field", "text"),
    [
        ({"sentence": ""}, "sentence", "at least 1 character"),
        ({"sentence": "   "}, "sentence", "the sentence is blank"),
        ({"sentence": "最左边的飞机"}, "sentence", "must be English"),
        ({"sentence": "a" * (MAX_SENTENCE_CHARS + 1)}, "sentence", "at most 200"),
        ({"image": "data:image/png;base64," + IMAGE}, "image", "without the 'data:"),
        ({"return_masks": False}, "return_masks", "Extra inputs are not permitted"),
    ],
)
def test_invalid_requests_are_rejected(changes, field, text):
    with pytest.raises(ValidationError) as info:
        make_request(**changes)
    error = info.value.errors()[0]
    assert error["loc"][0] == field
    assert text in error["msg"]


def make_response(tokens: int) -> GroundResponse:
    return GroundResponse(
        width=800,
        height=600,
        sentence="the airplane on the far left",
        tokens=tokens,
        inference_ms=120.5,
        regions=[
            Instance(
                box=(12, 300, 80, 362),
                score=0.91,
                mask=Rle(size=(600, 800), counts="abc"),
            )
        ],
    )


def test_truncated_is_computed_from_tokens():
    assert make_response(MAX_TOKENS).truncated is False  # exactly 20 fits
    assert make_response(MAX_TOKENS + 1).truncated is True


def test_response_survives_a_json_round_trip():
    # What ground_object does with the reply: parse the JSON back into the same models.
    response = make_response(8)
    data = json.loads(response.model_dump_json())
    assert data["truncated"] is False  # computed fields are in the JSON
    assert GroundResponse.model_validate(data) == response
