"""Tests for services/sam3/predictor.py.

Two kinds of tests:
- The first ones wrap FakeProcessor, which has Sam3Processor's four methods but draws rectangles
  instead of running a model. They need torch, numpy, Pillow and pycocotools, but no GPU,
  SAM 3 repo or weights.
- The gpu ones load the real model once and check it against week 1. They run only where CUDA,
  the sam3 package, weights/sam3/sam3.pt and data/sam3_test/images all exist.

On the server, from the project root in the sam3 env:

    CUDA_VISIBLE_DEVICES=0 python -m pytest tests/test_sam3_predictor.py -v

The Mac's rsask env has no torch, so there the whole file is skipped.
"""

import importlib.util
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
mask_utils = pytest.importorskip("pycocotools.mask")

from services.sam3.predictor import DEFAULT_CHECKPOINT, Sam3Predictor  # noqa: E402
from services.sam3.schemas import ServiceError  # noqa: E402

# ---------- the predictor's own logic, around a fake processor ----------

WIDTH, HEIGHT = 300, 120  # not square, so masks with height and width mixed up would not decode right
# What the fake finds for each prompt: (box, score), listed out of score order on purpose.
DETECTIONS = {
    "airplane": [((10, 20, 50, 40), 0.6), ((100, 30, 160, 90), 0.9), ((200, 5, 230, 60), 0.4)],
    "car": [],
}


class FakeProcessor:
    """Stands in for Sam3Processor: the four methods the predictor calls, rectangles as masks."""

    def __init__(self):
        self.confidence_threshold = 0.5

    def set_confidence_threshold(self, threshold, state=None):
        self.confidence_threshold = threshold

    def set_image(self, image, state=None):
        assert image.mode == "RGB", "SAM 3 normalizes exactly three channels"
        return {"original_width": image.width, "original_height": image.height}

    def reset_all_prompts(self, state):
        for key in ("boxes", "scores", "masks"):
            state.pop(key, None)

    def set_text_prompt(self, prompt, state):
        if prompt == "oom":
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (fake)")
        time.sleep(0.01)  # without the lock, another thread could change the threshold meanwhile
        found = [(box, score) for box, score in DETECTIONS[prompt] if score > self.confidence_threshold]
        masks = torch.zeros(len(found), 1, state["original_height"], state["original_width"], dtype=torch.bool)
        for index, ((x0, y0, x1, y1), _) in enumerate(found):
            masks[index, 0, y0:y1, x0:x1] = True
        state["boxes"] = torch.tensor([box for box, _ in found], dtype=torch.float32).reshape(-1, 4)
        state["scores"] = torch.tensor([score for _, score in found], dtype=torch.bfloat16)  # bf16, as under autocast
        state["masks"] = masks  # (N, 1, H, W), as SAM 3 returns them
        return state


@pytest.fixture
def predictor():
    return Sam3Predictor(FakeProcessor(), device="cpu")


@pytest.fixture
def image():
    return Image.new("RGB", (WIDTH, HEIGHT))


def test_counts_follow_the_threshold(predictor, image):
    response = predictor.predict(image, ["airplane", "car"], threshold=0.5)
    assert (response.width, response.height, response.threshold) == (WIDTH, HEIGHT, 0.5)
    assert [(result.prompt, result.count) for result in response.results] == [("airplane", 2), ("car", 0)]
    assert predictor.predict(image, ["airplane"], threshold=0.3).results[0].count == 3


def test_instances_are_sorted_by_score(predictor, image):
    instances = predictor.predict(image, ["airplane"], threshold=0.3).results[0].instances
    assert [instance.box for instance in instances] == [(100, 30, 160, 90), (10, 20, 50, 40), (200, 5, 230, 60)]
    assert [instance.score for instance in instances] == pytest.approx([0.9, 0.6, 0.4], abs=0.01)


def test_masks_decode_back_to_the_same_pixels(predictor, image):
    for instance in predictor.predict(image, ["airplane"], threshold=0.3).results[0].instances:
        assert instance.mask.size == (HEIGHT, WIDTH)
        expected = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        x0, y0, x1, y1 = (int(value) for value in instance.box)
        expected[y0:y1, x0:x1] = 1
        assert np.array_equal(mask_utils.decode(instance.mask.model_dump()), expected)


def test_masks_can_be_left_out(predictor, image):
    instances = predictor.predict(image, ["airplane"], threshold=0.3, return_masks=False).results[0].instances
    assert len(instances) == 3
    assert all(instance.mask is None for instance in instances)


def test_grayscale_images_are_converted_to_rgb(predictor):
    response = predictor.predict(Image.new("L", (WIDTH, HEIGHT)), ["airplane"], threshold=0.5)
    assert response.results[0].count == 2


def test_concurrent_requests_keep_their_own_threshold(predictor, image):
    thresholds = [0.3, 0.5, 0.7] * 4
    expected = {0.3: 3, 0.5: 2, 0.7: 1}
    with ThreadPoolExecutor(max_workers=len(thresholds)) as pool:
        responses = list(pool.map(lambda t: predictor.predict(image, ["airplane"], t, return_masks=False), thresholds))
    assert [response.results[0].count for response in responses] == [expected[t] for t in thresholds]


def test_out_of_memory_becomes_a_503_and_releases_the_lock(predictor, image):
    with pytest.raises(ServiceError) as info:
        predictor.predict(image, ["airplane", "oom"], threshold=0.5)
    assert (info.value.error, info.value.status_code) == ("out_of_memory", 503)
    assert not predictor._lock.locked()
    assert predictor.predict(image, ["airplane"], threshold=0.5).results[0].count == 2


def test_missing_checkpoint_fails_before_loading_anything(tmp_path):
    with pytest.raises(FileNotFoundError):
        Sam3Predictor.load(tmp_path / "missing.pt")


# ---------- gpu: the real model, checked against week 1 ----------

IMAGES = Path(__file__).resolve().parents[1] / "data/sam3_test/images"
gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() and importlib.util.find_spec("sam3")
         and DEFAULT_CHECKPOINT.is_file() and IMAGES.is_dir()),
    reason="needs CUDA, the sam3 package, weights/sam3/sam3.pt and data/sam3_test/images",
)


@pytest.fixture(scope="module")
def real_predictor():
    """The real model, loaded once for all gpu tests."""
    return Sam3Predictor.load()


def open_image(image_id):
    with Image.open(IMAGES / f"{image_id}.jpg") as image:
        return image.convert("RGB")


@gpu
@pytest.mark.parametrize(
    ("image_id", "prompt", "expected"),
    [("00008", "airplane", 7), ("00008", "car", 4), ("00007", "boat", 123)],
)
def test_counts_match_week_1(real_predictor, image_id, prompt, expected):
    result = real_predictor.predict(open_image(image_id), [prompt], threshold=0.5, return_masks=False).results[0]
    # Off by one? Look for a score right at the threshold.
    lowest = [round(instance.score, 3) for instance in result.instances[-5:]]
    assert result.count == expected, f"lowest scores: {lowest}"


@gpu
def test_real_masks_sit_on_their_boxes(real_predictor):
    image = open_image("00008")
    for instance in real_predictor.predict(image, ["airplane"], threshold=0.5).results[0].instances:
        mask = mask_utils.decode(instance.mask.model_dump())
        assert mask.shape == (image.height, image.width)
        ys, xs = np.nonzero(mask)
        x0, y0, x1, y1 = instance.box
        # A mask with rows and columns swapped would land somewhere else on the image.
        assert len(xs) > 0 and x0 <= xs.mean() <= x1 and y0 <= ys.mean() <= y1


@gpu
def test_threshold_one_finds_nothing(real_predictor):
    # Scores never exceed 1, so this takes the empty path on real tensors: masks shaped (0, 1, H, W).
    assert real_predictor.predict(open_image("00008"), ["airplane"], threshold=1.0).results[0].count == 0


@gpu
def test_concurrent_requests_match_sequential_ones(real_predictor):
    image = open_image("00008")

    def counts(threshold):
        response = real_predictor.predict(image, ["airplane", "car"], threshold, return_masks=False)
        return [result.count for result in response.results]

    thresholds = [0.3, 0.5, 0.7]
    sequential = [counts(threshold) for threshold in thresholds]
    with ThreadPoolExecutor(max_workers=6) as pool:
        assert list(pool.map(counts, thresholds * 2)) == sequential * 2


@gpu
def test_info_reports_the_gpu(real_predictor):
    health = real_predictor.info()
    assert "NVIDIA" in health.gpu_model
    assert health.gpu_memory_allocated_gb > 1  # SAM 3's weights alone take a few GB
