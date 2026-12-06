"""Tests for playground/toy_service.py. Run from the project root: python -m pytest tests -q"""

import pytest
from fastapi.testclient import TestClient

from playground.toy_service import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_area():
    response = client.post("/area", json={"boxes": [[0, 0, 2, 2], [1, 1, 3, 3]]})
    assert response.status_code == 200
    assert response.json() == {"count": 2, "total_area": 8.0}


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"boxes": [[0, 0, 2]]}, "body.boxes.0.3: Field required"),  # only three numbers
        ({"boxes": [["a", 0, 2, 2]]}, "body.boxes.0.0: Input should be a valid number"),
        ({"boxes": []}, "body.boxes: List should have at least 1 item"),
        ({"boxes": [[2, 0, 0, 2]]}, "box 0: x_max must be greater than x_min"),
        ({}, "body.boxes: Field required"),
    ],
)
def test_invalid_requests_share_one_error_format(body, expected):
    response = client.post("/area", json=body)
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request"
    assert expected in response.json()["message"]


def test_broken_json_uses_the_same_format():
    response = client.post("/area", content="{bad json", headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request"
    assert "JSON decode error" in response.json()["message"]


def test_numeric_strings_are_converted():
    # Pydantic's default (lax) mode turns "2" into 2.0; only text like "a" is rejected.
    response = client.post("/area", json={"boxes": [["0", "0", "2", "2"]]})
    assert response.status_code == 200
    assert response.json()["total_area"] == 4.0


def test_query_parameters_are_validated_too():
    response = client.get("/sleep_sync", params={"seconds": 20})
    assert response.status_code == 422
    assert "query.seconds" in response.json()["message"]


@pytest.mark.parametrize(
    ("method", "path"),
    [("post", "/area"), ("get", "/sleep_sync"), ("get", "/sleep_async"), ("get", "/sleep_await")],
)
def test_docs_show_the_custom_error_format(method, path):
    responses = app.openapi()["paths"][path][method]["responses"]
    assert responses["422"]["content"]["application/json"]["schema"]["$ref"].endswith("/ErrorResponse")
