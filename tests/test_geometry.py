import numpy as np
import pytest
from pycocotools import mask as mask_utils

from tools.geometry import (
    box_centers,
    extreme_pairs,
    mask_areas,
    measure,
    merge_duplicates,
)

SHAPE = (100, 120)  # height, width of the fake image


def rle(mask: np.ndarray) -> dict:
    """COCO RLE of a 0/1 array, with counts as str, as the service sends it."""
    encoded = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": encoded["size"], "counts": encoded["counts"].decode("ascii")}


def rect(x_min, y_min, x_max, y_max, score=0.9, prompt="boat") -> dict:
    """An instance whose mask fills its box."""
    mask = np.zeros(SHAPE, dtype=np.uint8)
    mask[y_min:y_max, x_min:x_max] = 1
    return {
        "box": [x_min, y_min, x_max, y_max],
        "score": score,
        "prompt": prompt,
        "mask": rle(mask),
    }


def diagonal_boat(offset: int, score: float) -> dict:
    """A thin boat at 45 degrees: the pixels with offset <= y - x < offset + 6, for 10 <= x < 80."""
    y, x = np.indices(SHAPE)
    mask = rle((y - x >= offset) & (y - x < offset + 6) & (x >= 10) & (x < 80))
    # pycocotools boxes are [x, y, width, height]; the project uses corners.
    x0, y0, w, h = mask_utils.toBbox(mask)
    return {
        "box": [x0, y0, x0 + w, y0 + h],
        "score": score,
        "prompt": "boat",
        "mask": mask,
    }


# Centers (5, 5), (35, 45) and (105, 5); each mask has 100 pixels.
THREE = [rect(0, 0, 10, 10), rect(30, 40, 40, 50), rect(100, 0, 110, 10)]


def test_nearest_and_farthest_pair():
    nearest, farthest = extreme_pairs(
        box_centers([instance["box"] for instance in THREE])
    )
    assert nearest == pytest.approx((0, 1, 50.0))
    assert farthest == pytest.approx((0, 2, 100.0))


def test_report_names_objects_by_their_stored_indices():
    report = measure(THREE, indices=[4, 7, 9])
    assert report["nearest"] == {"indices": [4, 7], "distance": 50.0}
    assert report["farthest"] == {"indices": [4, 9], "distance": 100.0}


def test_extremes_by_box_edge_and_by_center():
    # Like the two airplanes at the far left of 00008: the wide one reaches further
    # left, the narrow one has its center further left.
    wide, narrow, far = rect(5, 0, 45, 20), rect(10, 40, 30, 60), rect(80, 70, 90, 80)
    extremes = measure([wide, narrow, far], indices=[4, 1, 7])["extremes"]
    assert extremes["leftmost"] == {"by_edge": 4, "by_center": 1}
    assert extremes["topmost"] == {"by_edge": 4, "by_center": 4}
    far_corner = {"by_edge": 7, "by_center": 7}
    assert extremes["rightmost"] == extremes["bottommost"] == far_corner


def test_gsd_halves_distances_and_quarters_areas():
    pixels, meters = measure(THREE), measure(THREE, gsd=0.5)
    assert (pixels["distance_unit"], meters["distance_unit"]) == ("px", "m")
    assert meters["nearest"]["distance"] == pixels["nearest"]["distance"] / 2 == 25.0
    assert meters["total_area"] == pixels["total_area"] / 4 == 75.0
    # Centers are positions in the image, so they stay in pixels.
    assert (
        meters["objects"][1]["center"] == pixels["objects"][1]["center"] == [35.0, 45.0]
    )


def test_total_area_counts_overlaps_once():
    # 200 and 300 pixels, of which 100 are shared.
    overlapping = [rect(0, 0, 20, 10), rect(10, 0, 40, 10)]
    assert mask_areas([instance["mask"] for instance in overlapping]).sum() == 500
    report = measure(overlapping)
    assert report["total_area"] == 400.0
    assert report["largest"]["index"] == 1


def test_duplicate_from_two_prompts_keeps_the_higher_score():
    car = rect(0, 0, 20, 10, score=0.6, prompt="car")
    truck = rect(0, 0, 20, 10, score=0.9, prompt="truck")
    kept = merge_duplicates([car, truck])
    assert len(kept) == 1 and kept[0]["prompt"] == "truck"


def test_diagonal_neighbours_both_stay():
    boats = [diagonal_boat(0, score=0.8), diagonal_boat(10, score=0.9)]
    # Their boxes overlap so much that NMS on boxes would drop one of them.
    xywh = [mask_utils.toBbox(boat["mask"]) for boat in boats]
    assert mask_utils.iou(xywh[:1], xywh[1:], [0])[0, 0] > 0.7
    # Their masks do not overlap, so both stay, highest score first.
    kept = merge_duplicates(boats)
    assert [boat["score"] for boat in kept] == [0.9, 0.8]


@pytest.mark.parametrize("n", [10, 11, 30, 31])
def test_long_lists_are_left_out(n):
    grid = [(12 * (k % 10), 12 * (k // 10)) for k in range(n)]
    report = measure([rect(x, y, x + 5, y + 5) for x, y in grid])
    assert report["count"] == n
    assert (report["objects"] is not None) == (n <= 30)
    assert (report["distances"] is not None) == (n <= 10)
    if n == 10:
        assert len(report["distances"]) == 45


def test_zero_and_one_object():
    empty = measure([])
    assert empty["count"] == 0 and empty["total_area"] == 0.0
    assert (
        empty["largest"] is None and empty["nearest"] is None and empty["objects"] == []
    )
    assert empty["extremes"] is None
    single = measure(THREE[:1])
    assert single["largest"]["area"] == 100.0
    assert single["nearest"] is None and single["distances"] == []
    assert single["extremes"]["bottommost"] == {"by_edge": 0, "by_center": 0}
