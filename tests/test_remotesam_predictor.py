"""Tests for services/remotesam/predictor.py.

Two kinds of tests, as for SAM 3:
- The first ones wrap FakeModel and FakeTokenizer, which mark rectangles as the
  target instead of running RemoteSAM. They need torch, torchvision, OpenCV and
  pycocotools, but no GPU, RemoteSAM's code or its weights.
- The gpu ones load the real model once. They run only where CUDA, RemoteSAM's
  repository, both weights and data/sam3_test/images all exist.

On the server, from the project root in the remotesam env:

    CUDA_VISIBLE_DEVICES=1 python -m pytest tests/test_remotesam_predictor.py -v

The Mac's rsask env has no torch, so there the whole file is skipped.
"""

import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
mask_utils = pytest.importorskip("pycocotools.mask")
pytest.importorskip("cv2")
pytest.importorskip("torchvision")

from services.common import ServiceError  # noqa: E402
from services.remotesam.predictor import (  # noqa: E402
    DEFAULT_BERT,
    DEFAULT_CHECKPOINT,
    REMOTESAM_DIR,
    RemoteSamPredictor,
)

# ---------- the predictor's own logic, around a fake model ----------

# Half and a quarter of the 896 x 896 input, so resizing back is exact: input rows 4r to
# 4r+3 become image row r, input columns 2c and 2c+1 become image column c.
WIDTH, HEIGHT = 448, 224
# Targets: ((top, bottom, left, right) in the input, probability).
BIG = ((400, 480, 100, 300), 0.9)  # image rows 100-119, columns 50-149: 2000 pixels
WIDE = ((800, 896, 700, 896), 0.7)  # rows 200-223, columns 350-447: 2352 pixels
SPECK = ((0, 40, 600, 640), 0.95)  # rows 0-9, columns 300-319: 200 pixels
BIG_BOX = (50, 100, 150, 120)


class FakeModel:
    """Stands in for RemoteSAM: each target rectangle gets its probability, the rest
    0.5, which is not the target."""

    def __init__(self, *targets, delay: float = 0.0, error: Exception | None = None):
        self.targets = targets
        self.delay = delay
        self.error = error
        self.inputs: list[tuple] = []  # (ids, l_mask) of every call
        self.running = 0
        self.most_running = 0

    def __call__(self, pixels, ids, l_mask):
        assert pixels.shape == (1, 3, 896, 896)  # RGB, resized to the input size
        if self.error:
            raise self.error
        self.inputs.append((ids.tolist(), l_mask.tolist()))
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        time.sleep(self.delay)
        self.running -= 1
        logits = torch.zeros(1, 2, 896, 896)
        for (top, bottom, left, right), probability in self.targets:
            # Softmax over (0, x) gives the target 1 / (1 + e^-x): x is the log-odds.
            log_odds = math.log(probability / (1 - probability))
            logits[0, 1, top:bottom, left:right] = log_odds
        return logits


class FakeTokenizer:
    """Stands in for BertTokenizer: [CLS] (101), one id per word, [SEP] (102)."""

    def encode(self, sentence: str) -> list[int]:
        return [101, *range(1000, 1000 + len(sentence.split())), 102]


def make_predictor(model: FakeModel) -> RemoteSamPredictor:
    return RemoteSamPredictor(model, FakeTokenizer(), device="cpu")


def blank(mode: str = "RGB"):
    return Image.new(mode, (WIDTH, HEIGHT))


def test_a_region_maps_back_to_the_original_image():
    response = make_predictor(FakeModel(BIG)).predict(blank(), "the big one")
    assert (response.width, response.height) == (WIDTH, HEIGHT)
    [region] = response.regions
    assert region.box == BIG_BOX
    assert region.score == pytest.approx(0.9, abs=1e-5)
    mask = mask_utils.decode(region.mask.model_dump())
    assert mask.shape == (HEIGHT, WIDTH) and mask.sum() == 2000
    assert mask[100:120, 50:150].all()


def test_fragments_are_dropped_and_regions_sorted_by_score():
    response = make_predictor(FakeModel(WIDE, SPECK, BIG)).predict(blank(), "planes")
    # SPECK scores highest, but it is under 20% of WIDE, the largest, so it is dropped.
    boxes = [region.box for region in response.regions]
    assert boxes == [BIG_BOX, (350, 200, 448, 224)]
    assert [round(region.score, 2) for region in response.regions] == [0.9, 0.7]


def test_nothing_found_and_masks_left_out():
    nothing = make_predictor(FakeModel()).predict(blank(), "a tennis court")
    boxes_only = make_predictor(FakeModel(BIG)).predict(
        blank(), "the big one", return_mask=False
    )
    assert nothing.regions == []
    assert boxes_only.regions[0].box == BIG_BOX
    assert boxes_only.regions[0].mask is None


def test_tokens_are_padded_and_long_sentences_cut():
    model = FakeModel()
    predictor = make_predictor(model)
    short = predictor.predict(blank(), "the airplane on the far left")  # 6 words
    long = predictor.predict(blank(), " ".join(["word"] * 25))
    (short_ids, short_mask), (long_ids, long_mask) = model.inputs
    assert short_ids == [[101, *range(1000, 1006), 102, *[0] * 12]]
    assert short_mask == [[1] * 8 + [0] * 12]
    assert (short.tokens, short.truncated) == (8, False)
    # As in RemoteSAM: the first 20 ids, so the end of the sentence and [SEP] are gone.
    assert long_ids == [[101, *range(1000, 1019)]]
    assert long_mask == [[1] * 20]
    assert (long.tokens, long.truncated) == (27, True)


def test_grayscale_images_are_converted():
    # FakeModel checks for three channels, as RemoteSAM's normalization needs.
    response = make_predictor(FakeModel(BIG)).predict(blank("L"), "the big one")
    assert [region.box for region in response.regions] == [BIG_BOX]


def test_requests_take_turns():
    model = FakeModel(BIG, delay=0.05)
    predictor = make_predictor(model)

    def ground(_):
        return predictor.predict(blank(), "the big one")

    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(ground, range(4)))
    assert model.most_running == 1
    assert all(response.regions[0].box == BIG_BOX for response in responses)


def test_out_of_memory_becomes_a_service_error():
    model = FakeModel(error=torch.cuda.OutOfMemoryError("CUDA out of memory"))
    with pytest.raises(ServiceError) as info:
        make_predictor(model).predict(blank(), "the big one")
    assert (info.value.error, info.value.status_code) == ("out_of_memory", 503)


def test_missing_files_fail_before_loading_anything(tmp_path):
    with pytest.raises(FileNotFoundError):
        RemoteSamPredictor.load(checkpoint=tmp_path / "missing.pth", repo=tmp_path)


# ---------- gpu: the real model ----------

IMAGES = Path(__file__).resolve().parents[1] / "data/sam3_test/images"
gpu = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and REMOTESAM_DIR.is_dir()
        and DEFAULT_CHECKPOINT.is_file()
        and DEFAULT_BERT.is_dir()
        and IMAGES.is_dir()
    ),
    reason="needs CUDA, RemoteSAM's repository, both weights and data/sam3_test/images",
)
# The airplane at the bottom of 00008, as SAM 3 boxed it (week 3 step 5, det_f0e2ec36).
BOTTOM_AIRPLANE = (193.6, 649.0, 305.2, 737.9)


@pytest.fixture(scope="module")
def real_predictor():
    """The real model, loaded once for all gpu tests."""
    return RemoteSamPredictor.load()


def open_image(image_id: str):
    with Image.open(IMAGES / f"{image_id}.jpg") as image:
        return image.convert("RGB")


def iou(a, b) -> float:
    overlap_w = max(min(a[2], b[2]) - max(a[0], b[0]), 0)
    overlap_h = max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    overlap = overlap_w * overlap_h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)


@gpu
def test_loads_strictly_and_reports_the_gpu(real_predictor):
    # Getting here is the strict check: a tensor that does not fit raises in load().
    health = real_predictor.info()
    assert "NVIDIA" in health.gpu_model
    assert health.gpu_memory_allocated_gb > 0.9  # 242M float32 parameters: 0.97 GB


@gpu
def test_finds_the_airplane_at_the_bottom_of_00008(real_predictor):
    response = real_predictor.predict(open_image("00008"), "the airplane at the bottom")
    assert response.regions, "found nothing"
    best = response.regions[0].box
    assert iou(best, BOTTOM_AIRPLANE) > 0.5, f"best box {best}"


@gpu
def test_real_masks_sit_on_their_boxes(real_predictor):
    image = open_image("00008")
    response = real_predictor.predict(image, "the airplane at the bottom")
    for region in response.regions:
        mask = mask_utils.decode(region.mask.model_dump())
        assert mask.shape == (image.height, image.width)
        ys, xs = np.nonzero(mask)
        # The box is the box around the region's pixels, right and bottom exclusive.
        assert region.box == (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


@gpu
def test_concurrent_requests_match_sequential_ones(real_predictor):
    image = open_image("00008")
    sentences = ["the airplane at the bottom", "the airplane at the top", "the car"]

    def boxes(sentence):
        response = real_predictor.predict(image, sentence, return_mask=False)
        return [region.box for region in response.regions]

    sequential = [boxes(sentence) for sentence in sentences]
    with ThreadPoolExecutor(max_workers=6) as pool:
        assert list(pool.map(boxes, sentences * 2)) == sequential * 2
