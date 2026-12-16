"""Plain geometry on detection results: merging duplicates, centers, distances and areas.

An instance is a dict as the SAM 3 service returns it and the store keeps it: "box" is
[x_min, y_min, x_max, y_max] in pixels, "score" is between 0 and 1, and "mask" is a COCO RLE dict
whose "counts" is a str. pycocotools takes that str as it is, so no mask is ever decoded here.
"""

from collections.abc import Sequence

import numpy as np
from pycocotools import mask as mask_utils

Pair = tuple[int, int, float]  # (i, j, distance) with i < j

# measure() lists each object's box, center and area up to MAX_LISTED objects,
# and every pairwise distance up to MAX_PAIRWISE (10 objects make 45 pairs).
MAX_LISTED = 30
MAX_PAIRWISE = 10

# For each side of the image: the box column of that edge, the center column, and
# whether that side has the larger values. y grows downwards, so the top is smallest.
SIDES = {
    "leftmost": (0, 0, False),
    "rightmost": (2, 0, True),
    "topmost": (1, 1, False),
    "bottommost": (3, 1, True),
}


def merge_duplicates(instances: list[dict], iou_threshold: float = 0.5) -> list[dict]:
    """Greedy NMS on masks: of two instances whose masks overlap by IoU >= iou_threshold,
    keep the one with the higher score.

    instances: dicts with "score" and "mask" (COCO RLE as the service returns it).
    Returns the kept instances, highest score first.
    """
    ordered = sorted(instances, key=lambda instance: instance["score"], reverse=True)
    if len(ordered) < 2:
        return ordered
    rles = [instance["mask"] for instance in ordered]
    # n x n: every mask against every mask. The third argument is iscrowd, 0 for each.
    ious = mask_utils.iou(rles, rles, [0] * len(rles))
    kept: list[int] = []
    for i in range(len(ordered)):
        if all(ious[i, j] < iou_threshold for j in kept):
            kept.append(i)
    return [ordered[i] for i in kept]


def box_centers(boxes: Sequence[Sequence[float]]) -> np.ndarray:
    """Centers of [x_min, y_min, x_max, y_max] boxes, shape (n, 2)."""
    corners = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return (corners[:, :2] + corners[:, 2:]) / 2


def distance_matrix(points: np.ndarray) -> np.ndarray:
    """Distance between every two points, shape (n, n)."""
    # (n, 1, 2) minus (1, n, 2) broadcasts to (n, n, 2): every point minus every point.
    return np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)


def extreme_pairs(centers: np.ndarray) -> tuple[Pair, Pair]:
    """The nearest and the farthest pair of points, each as (i, j, distance).

    centers: shape (n, 2) with n >= 2.
    """
    if len(centers) < 2:
        raise ValueError("need at least two points")
    dist = distance_matrix(centers)
    # Every pair once, i < j; k=1 leaves out each point paired with itself, at distance 0.
    i, j = np.triu_indices(len(centers), k=1)
    d = dist[i, j]
    near, far = int(d.argmin()), int(d.argmax())
    nearest = (int(i[near]), int(j[near]), float(d[near]))
    farthest = (int(i[far]), int(j[far]), float(d[far]))
    return nearest, farthest


def extreme_objects(boxes: Sequence[Sequence[float]]) -> dict[str, tuple[int, int]]:
    """For each side of the image, the object that reaches furthest that way: by its
    box edge and by its box center, as positions in boxes. Ties go to the earlier one.

    boxes: at least one [x_min, y_min, x_max, y_max].
    """
    corners = np.asarray(boxes, dtype=float).reshape(-1, 4)
    centers = box_centers(corners)
    found = {}
    for side, (edge, axis, larger) in SIDES.items():
        pick = np.argmax if larger else np.argmin
        found[side] = (int(pick(corners[:, edge])), int(pick(centers[:, axis])))
    return found


def mask_areas(masks: Sequence[dict]) -> np.ndarray:
    """Pixels in each mask, shape (n,)."""
    if not masks:
        return np.zeros(0)
    return mask_utils.area(list(masks)).astype(float)


def union_area(masks: Sequence[dict]) -> float:
    """Pixels covered by at least one of the masks, so overlaps count once."""
    if not masks:
        return 0.0
    return float(mask_utils.area(mask_utils.merge(list(masks))))


def measure(
    instances: Sequence[dict],
    indices: Sequence[int] | None = None,
    gsd: float | None = None,
) -> dict:
    """Everything box_geometry reports about some objects, ready to send as JSON.

    instances: dicts with "box" and "mask".
    indices: each object's index in the stored result, which names it in the report;
        0, 1, 2, ... by default.
    gsd: ground sample distance in meters per pixel. With it, distances are in meters and areas
        in square meters; without it, both stay in pixels. Boxes and centers are always pixel
        positions in the image.

    Distances are between box centers. Areas come from the masks; total_area is the area of
    their union, so overlaps count once. Each object is listed up to MAX_LISTED objects, and
    every pairwise distance up to MAX_PAIRWISE; above that, the field is None.

    extremes names, for each side of the image, the object that reaches furthest that
    way, once by its box edge and once by its box center. The two can differ: a wide
    object can reach further left while a narrow one has its center further left.
    """
    n = len(instances)
    indices = list(range(n)) if indices is None else list(indices)
    if len(indices) != n:
        raise ValueError("give one index per instance")
    if gsd is not None and gsd <= 0:
        raise ValueError("gsd must be positive")
    scale = 1.0 if gsd is None else gsd
    centers = box_centers([instance["box"] for instance in instances])
    masks = [instance["mask"] for instance in instances]
    areas = mask_areas(masks) * scale**2  # an area grows with the square of the length
    dist = distance_matrix(centers) * scale

    def entry(k: int) -> dict:
        return {
            "index": indices[k],
            "box": [round(value) for value in instances[k]["box"]],
            "center": [round(float(value), 1) for value in centers[k]],
            "area": round(float(areas[k]), 1),
        }

    def pair(i: int, j: int) -> dict:
        return {
            "indices": [indices[i], indices[j]],
            "distance": round(float(dist[i, j]), 1),
        }

    report = {
        "distance_unit": "px" if gsd is None else "m",
        "area_unit": "px²" if gsd is None else "m²",
        "count": n,
        "total_area": round(union_area(masks) * scale**2, 1),
        "largest": entry(int(areas.argmax())) if n else None,
        "nearest": None,
        "farthest": None,
        "extremes": None,
        "objects": [entry(k) for k in range(n)] if n <= MAX_LISTED else None,
        "distances": (
            [pair(i, j) for i in range(n) for j in range(i + 1, n)]
            if n <= MAX_PAIRWISE
            else None
        ),
    }
    if n >= 2:
        (i, j, _), (k, m, _) = extreme_pairs(centers)
        report["nearest"], report["farthest"] = pair(i, j), pair(k, m)
    if n:
        sides = extreme_objects([instance["box"] for instance in instances])
        report["extremes"] = {
            side: {"by_edge": indices[edge], "by_center": indices[center]}
            for side, (edge, center) in sides.items()
        }
    return report
