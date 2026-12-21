"""The backend with a scripted model and the toy tools: no API key, GPU or tunnel."""

import base64
import io
import json

import pytest
from fastapi.testclient import TestClient
from langchain.messages import AIMessage
from PIL import Image

from backend.app import create_app
from services.common import MAX_IMAGE_BASE64_CHARS, MAX_IMAGE_BYTES
from tests.fakes import call, fake_agent
from tools.store import Store


@pytest.fixture
def make_client(tmp_path):
    """A client for the given scripted replies. Use it in a with block, or the lifespan
    does not run and app.state has no agent (FastAPI docs, Testing Lifespan Events)."""

    def make(replies: list[AIMessage]) -> TestClient:
        return TestClient(create_app(fake_agent(replies), Store(tmp_path)))

    return make


def image(kind: str = "PNG", size: tuple[int, int] = (80, 60), mode="RGB") -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, size).save(buffer, kind)
    return buffer.getvalue()


def upload(client: TestClient, data: bytes):
    return client.post("/images", files={"file": ("upload", data)})


def ask(client: TestClient, session_id: str, text: str, image_ids=()) -> str:
    """Ask a question; return the whole event stream as text."""
    body = {"text": text, "image_ids": list(image_ids)}
    url = f"/sessions/{session_id}/messages"
    with client.stream("POST", url, json=body) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        return response.read().decode()


def events(stream: str) -> list[tuple[str, dict]]:
    """(event name, data) for each event in the stream."""
    found, name = [], None
    for line in stream.splitlines():
        if line.startswith("event: "):
            name = line.removeprefix("event: ")
        elif line.startswith("data: "):
            found.append((name, json.loads(line.removeprefix("data: "))))
    return found


def test_uploads_are_checked_by_their_content(make_client, tmp_path):
    png = image()
    with make_client([]) as client:
        first = upload(client, png)
        assert first.status_code == 200
        info = first.json()
        assert info["image_id"].startswith("img_")
        assert (info["width"], info["height"]) == (80, 60)
        assert upload(client, png).json() == info  # the same bytes, the same id
        assert client.get(f"/images/{info['image_id']}").content == png
        broken = bytearray(png)
        broken[-13] ^= 0xFF  # in the checksum of the last data chunk
        too_big = image(size=(4097, 4096), mode="1")
        for bad in [b"not an image", bytes(broken), too_big]:
            assert upload(client, bad).status_code == 400
        # A fixed message: Pillow's own names a Python object, like <_io.BytesIO ...>.
        refused = upload(client, b"not an image").json()
        assert refused == {"detail": "not an image this service can read"}
        assert upload(client, image("GIF")).status_code == 415
        overlay_id, _ = Store(tmp_path).add_overlay(png)
        assert client.get(f"/overlays/{overlay_id}").content == png


def test_uploads_stop_at_the_largest_file_the_model_services_take(make_client):
    # Week 6: 18.5 MB passed the old 20 MiB limit, then the services refused it.
    assert len(base64.b64encode(bytes(MAX_IMAGE_BYTES))) == MAX_IMAGE_BASE64_CHARS
    with make_client([]) as client:
        # At the limit the form around the file is let through: it fails as no image.
        assert upload(client, bytes(MAX_IMAGE_BYTES)).status_code == 400
        assert upload(client, bytes(MAX_IMAGE_BYTES + 1)).status_code == 413


def test_questions_stream_their_steps_and_stay_in_the_history(make_client):
    replies = [
        AIMessage("", tool_calls=[call("get_area", "c1", boxes=[[0, 0, 10, 20]])]),
        AIMessage("面积是 200。"),
        AIMessage("还是 200。"),
    ]
    with make_client(replies) as client:
        tools = ["get_area", "sleep_sync", "sleep_async"]
        assert client.get("/health").json() == {"status": "ok", "tools": tools}
        image_id = upload(client, image()).json()["image_id"]
        created = client.post("/sessions")
        assert created.status_code == 201
        session_id = created.json()["session_id"]
        first = ask(client, session_id, "面积？", [image_id])
        second = ask(client, session_id, "再说一遍")
        history = client.get(f"/sessions/{session_id}").json()
    assert "面积是 200。" in first  # Chinese as it is, not escaped
    first_events = events(first)
    names = [name for name, _ in first_events]
    assert names == ["tool_call", "tool_result", "text", "done"]
    assert all(name == data["type"] for name, data in first_events)
    assert first_events[1][1]["data"] == {"count": 1, "total_area": 200.0}
    assert [name for name, _ in events(second)] == ["text", "done"]
    assert history["running"] is False
    kinds = [step["type"] for step in history["steps"]]
    assert kinds == ["question", "tool_call", "tool_result", "text", "question", "text"]
    question = {"type": "question", "text": "面积？", "image_ids": [image_id]}
    assert history["steps"][0] == question


def test_a_busy_session_gets_409_before_the_stream(make_client):
    with make_client([]) as client:
        session_id = client.post("/sessions").json()["session_id"]
        client.app.state.running.add(session_id)  # as if a question were running
        busy = client.post(f"/sessions/{session_id}/messages", json={"text": "x"})
    assert busy.status_code == 409
    detail = "this session is still answering its last question"
    assert busy.json() == {"detail": detail}


def test_bad_ids_and_bodies_are_refused_before_the_stream(make_client):
    with make_client([]) as client:
        session_id = client.post("/sessions").json()["session_id"]
        url = f"/sessions/{session_id}/messages"
        unknown_image = {"text": "x", "image_ids": ["img_0123456789ab"]}
        assert client.post(url, json=unknown_image).status_code == 404
        malformed_image = {"text": "x", "image_ids": ["../../.env"]}
        assert client.post(url, json=malformed_image).status_code == 422
        assert client.post(url, json={"text": ""}).status_code == 422
        assert client.post(url, json={"text": "x", "other": 1}).status_code == 422
        assert (
            client.post("/sessions/abc/messages", json={"text": "x"}).status_code == 422
        )
        assert client.get(f"/sessions/{session_id}").status_code == 404  # never asked
        assert client.get("/sessions/abc").status_code == 422
        assert client.get("/images/img_0123456789ab").status_code == 404
        assert client.get("/overlays/ovl_01234567").status_code == 404
        assert client.app.state.running == set()  # none of them started a run


def test_a_failed_run_ends_its_stream_with_an_error_event(make_client):
    with make_client([AIMessage("唯一的回答。")]) as client:
        session_id = client.post("/sessions").json()["session_id"]
        first = events(ask(client, session_id, "第一问"))
        second = events(ask(client, session_id, "第二问"))  # no replies left
        running = set(client.app.state.running)
    assert [name for name, _ in first] == ["text", "done"]
    ((name, data),) = second
    assert (name, data["error"]) == ("error", "internal_error")
    assert running == set()  # the session can ask again


def test_the_page_is_served_at_the_root_behind_the_api(tmp_path):
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<title>RSAsk</title>")
    app = create_app(fake_agent([]), Store(tmp_path / "store"), web)
    with TestClient(app) as client:
        page = client.get("/")
        health = client.get("/health")
        created = client.post("/sessions")
        missing = client.get("/nothing.js")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert page.text == "<title>RSAsk</title>"
    assert health.json()["status"] == "ok"  # routes added before the mount still win
    assert created.status_code == 201
    assert missing.status_code == 404
