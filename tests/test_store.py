import pytest

from tools.store import IMAGE_ID, OVERLAY_ID, RESULT_ID, NotFound, Store


def test_same_bytes_get_the_same_id(tmp_path):
    store = Store(tmp_path)
    first = store.add_image(b"fake image bytes", ".png")
    again = store.add_image(b"fake image bytes", ".PNG")
    other = store.add_image(b"other image bytes", ".png")
    assert first == again != other
    assert IMAGE_ID.fullmatch(first)
    assert store.image_path(first).read_bytes() == b"fake image bytes"
    assert len(list((tmp_path / "images").iterdir())) == 2  # each image stored once


@pytest.mark.parametrize(
    "bad_id",
    ["../../.env", "img_0123456789ab/../../x", "img_0123456789AB", "det_1234", ""],
)
def test_malformed_ids_are_rejected_before_any_path(tmp_path, bad_id):
    store = Store(tmp_path)
    with pytest.raises(NotFound, match="is not"):
        store.image_path(bad_id)
    with pytest.raises(NotFound, match="is not"):
        store.result(bad_id)


def test_unknown_ids_raise_not_found(tmp_path):
    store = Store(tmp_path)
    with pytest.raises(NotFound, match="no image"):
        store.image_path("img_0123456789ab")
    with pytest.raises(NotFound, match="no result"):
        store.result("det_01234567")


def test_results_come_back_unchanged(tmp_path):
    store = Store(tmp_path)
    data = {"category": "船", "instances": [{"box": [1, 2, 3, 4], "score": 0.9}]}
    result_id = store.add_result("det", data)
    assert RESULT_ID.fullmatch(result_id) and result_id.startswith("det_")
    assert store.result(result_id) == data


def test_overlays_get_new_ids(tmp_path):
    store = Store(tmp_path)
    first_id, first_path = store.add_overlay(b"png 1")
    second_id, _ = store.add_overlay(b"png 2")
    assert OVERLAY_ID.fullmatch(first_id) and first_id != second_id
    assert first_path.read_bytes() == b"png 1"


def test_overlays_are_found_by_id(tmp_path):
    store = Store(tmp_path)
    overlay_id, path = store.add_overlay(b"png 1")
    assert store.overlay_path(overlay_id) == path
    with pytest.raises(NotFound, match="is not"):
        store.overlay_path("../overlays/x")
    with pytest.raises(NotFound, match="no overlay"):
        store.overlay_path("ovl_01234567")


@pytest.mark.parametrize("bad_suffix", ["", "png", "/../../x", ".toolongsuffix"])
def test_bad_suffixes_are_refused(tmp_path, bad_suffix):
    with pytest.raises(ValueError):
        Store(tmp_path).add_image(b"bytes", bad_suffix)
