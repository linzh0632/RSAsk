"""RemoteSAM behind one object: load the model once, then segment what one English
sentence describes and split the mask into regions.

Everything that needs torch or RemoteSAM lives here, so app.py stays a thin HTTP layer:
it calls RemoteSamPredictor.load() at startup, then predict() for /ground and info()
for /health. Runs on the GPU server in the remotesam env, with RemoteSAM's repository
cloned next to RSAsk and one import in its lib/backbone.py moved (docs/guide.md). To
try it without the service, from the project root:

    CUDA_VISIBLE_DEVICES=1 python -m services.remotesam.predictor IMAGE SENTENCE

for example IMAGE data/sam3_test/images/00008.jpg and SENTENCE "the airplane at the
bottom", in quotes. (python -m, because of the relative imports below.)
"""

import argparse
import logging
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_utils
from torchvision.transforms import functional as TF

from ..common import HealthResponse, Instance, Rle, ServiceError
from .schemas import MAX_TOKENS, GroundResponse

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]  # two levels up from services/remotesam/
# RemoteSAM's repository has no license, so its code stays out of RSAsk; by default it
# is cloned next to it, as ~/project/RemoteSAM beside ~/project/RSAsk.
REMOTESAM_DIR = Path(os.environ.get("RSASK_REMOTESAM_DIR", ROOT.parent / "RemoteSAM"))
DEFAULT_CHECKPOINT = ROOT / "weights/remotesam/RemoteSAMv1.pth"
DEFAULT_BERT = ROOT / "weights/bert-base-uncased"

# As get_transform() in RemoteSAM's tasks/code/model.py: every image is resized to
# 896 x 896, whatever its size, and normalized with the ImageNet mean and std.
INPUT_SIZE = 896
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
# A region smaller than this share of the largest one is dropped as a fragment, so a few
# stray pixels cannot rank first. RemoteSAM uses the same share when it splits a mask
# (area_threshold in its utils.M2B).
MIN_REGION_SHARE = 0.2


class RemoteSamPredictor:
    """One RemoteSAM model shared by all requests; a lock lets one request at a time use
    it."""

    def __init__(self, model, tokenizer, device: str = "cuda") -> None:
        """Wrap a loaded model and its tokenizer. load() builds the real ones; the tests
        pass fakes, so they run without a GPU, RemoteSAM's code or its weights."""
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        # One GPU, so requests take turns, as in Sam3Predictor. The tokenizer runs
        # under the lock too: in transformers 5 it is Rust-backed, and one tokenizer
        # used by two threads at once can fail with "Already borrowed".
        self._lock = threading.Lock()

    @classmethod
    def load(
        cls,
        checkpoint: Path = DEFAULT_CHECKPOINT,
        bert: Path = DEFAULT_BERT,
        repo: Path = REMOTESAM_DIR,
        device: str = "cuda",
    ) -> "RemoteSamPredictor":
        """Build RemoteSAM from local files only, load its weights strictly and warm
        it up."""
        for path in (Path(checkpoint), Path(bert), Path(repo)):
            if not path.exists():
                raise FileNotFoundError(f"not found: {path}")
        started = time.perf_counter()
        segmentation, get_parser = import_remotesam(Path(repo).resolve())
        from transformers import BertTokenizer

        # [], not sys.argv: inside uvicorn, those are uvicorn's own arguments.
        args = get_parser().parse_args([])
        # Trained with 12 x 12 windows: the bias tables have (2*12-1)^2 = 529 rows.
        args.window12 = True
        args.ck_bert = str(bert)  # a local folder, so BertModel never goes online
        model = segmentation.lavt_one(pretrained="", args=args)
        # The checkpoint also stores the training args; allow just that one class.
        with torch.serialization.safe_globals([argparse.Namespace]):
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        # Strict loading catches every missing, extra or misshapen tensor, but not the
        # number of fusion heads (mha), which only splits the same weights differently.
        trained_mha = getattr(saved["args"], "mha", args.mha)
        if trained_mha != args.mha:
            raise RuntimeError(
                f"the checkpoint was trained with mha={trained_mha!r}, "
                f"but the model is built with mha={args.mha!r}"
            )
        # strict=True (the default): the original code passes strict=False, which
        # skips whatever does not fit without a word; the model then runs on random
        # weights.
        model.load_state_dict(saved["model"])
        model.to(device).eval()
        predictor = cls(model, BertTokenizer.from_pretrained(str(bert)), device)
        # The first run sets up CUDA kernels and memory and is slow. Pay that here, on a
        # black image the size of a DIOR one, rather than in the first real request.
        predictor.predict(Image.new("RGB", (800, 800)), "the airplane")
        logger.info(
            "RemoteSAM loaded and warmed up in %.1f s", time.perf_counter() - started
        )
        return predictor

    def predict(
        self, image: Image.Image, sentence: str, return_mask: bool = True
    ) -> GroundResponse:
        """Segment what one English sentence describes in one PIL image; safe to call
        from several threads.

        Raises ServiceError("out_of_memory") when the GPU runs out of memory.
        """
        if image.mode != "RGB":
            image = image.convert("RGB")
        width, height = image.size
        pixels = preprocess(image)  # CPU work, so before taking the lock
        with self._lock:
            ids, attention, tokens = self._tokenize(sentence)
            out_of_memory = False
            try:
                probs, inference_ms = self._run_model(
                    pixels, ids, attention, (height, width)
                )
            except torch.cuda.OutOfMemoryError:
                out_of_memory = True
            if out_of_memory:
                # Outside the except block, as in Sam3Predictor: in there, the traceback
                # still holds the failed run's tensors, so their memory is not free yet.
                torch.cuda.empty_cache()
                logger.warning("CUDA out of memory: %dx%d image", width, height)
                raise ServiceError(
                    "out_of_memory",
                    "the GPU ran out of memory; try again later or with a smaller "
                    "image",
                )
        # Splitting the mask and RLE encoding are CPU work: after the lock is released.
        return GroundResponse(
            width=width,
            height=height,
            sentence=sentence,
            tokens=tokens,
            inference_ms=inference_ms,
            regions=find_regions(probs, return_mask),
        )

    def info(self) -> HealthResponse:
        """GPU name and the memory this process has allocated, for /health."""
        allocated = torch.cuda.memory_allocated(self.device)
        return HealthResponse(
            gpu_model=torch.cuda.get_device_name(self.device),
            gpu_memory_allocated_gb=round(allocated / 1_000_000_000, 2),
        )

    def _tokenize(self, sentence: str) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Token ids padded with 0 to MAX_TOKENS and their attention mask, both shaped
        (1, MAX_TOKENS), plus the number of tokens in the whole sentence.

        As embed_sentences in RemoteSAM: [CLS] and [SEP] are added first, then the ids
        are cut to MAX_TOKENS, so a long sentence loses its end, [SEP] included.
        """
        token_ids = self.tokenizer.encode(sentence)  # adds [CLS] and [SEP]
        kept = token_ids[:MAX_TOKENS]
        ids = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
        attention = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
        ids[0, : len(kept)] = torch.tensor(kept)
        attention[0, : len(kept)] = 1  # 1 for a real token, 0 for padding
        return ids, attention, len(token_ids)

    def _run_model(
        self,
        pixels: torch.Tensor,
        ids: torch.Tensor,
        attention: torch.Tensor,
        size: tuple[int, int],
    ) -> tuple[np.ndarray, float]:
        """The GPU part of predict; the caller holds the lock.

        Returns the probability that each pixel of the original image belongs to the
        target, as an (H, W) float32 array, and the milliseconds the GPU work took.
        """
        # The original code runs the model with autograd on, which keeps every
        # intermediate result for a backward pass that never comes.
        with torch.inference_mode():
            self._synchronize()
            started = time.perf_counter()
            logits = self.model(
                pixels.to(self.device),
                ids.to(self.device),
                l_mask=attention.to(self.device),
            )  # (1, 2, 896, 896): background and target
            probs = logits.softmax(dim=1)[:, 1:]  # (1, 1, 896, 896)
            # Back to the original size, nearest neighbour as in the original code.
            probs = F.interpolate(probs, size=size, mode="nearest")
            probs = probs[0, 0].cpu().numpy()  # .cpu() waits for the GPU to finish
            inference_ms = round((time.perf_counter() - started) * 1000, 1)
        return probs, inference_ms

    def _synchronize(self) -> None:
        """Wait for queued GPU work, so the timer starts when the GPU is free."""
        if self.device.type == "cuda":  # nothing to wait for on the CPU, in the tests
            torch.cuda.synchronize(self.device)


def import_remotesam(repo: Path):
    """RemoteSAM's model builder (lib.segmentation) and its argument parser."""
    # BERT comes from a local folder; never let transformers try the Hugging Face Hub.
    # Set before transformers is first imported, which lib/_utils.py does.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    # RemoteSAM's modules are top-level (args, lib, transforms, utils), so its folder
    # goes first: a module of the same name elsewhere on sys.path must not win.
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    try:
        from args import get_parser
        from lib import segmentation
    except ModuleNotFoundError as error:
        if error.name == "mmcv":
            raise RuntimeError(
                f"{repo / 'lib/backbone.py'} still imports mmcv at the top; "
                "move that import into init_weights (see docs/guide.md)"
            ) from error
        raise
    return segmentation, get_parser


def preprocess(image: Image.Image) -> torch.Tensor:
    """RGB PIL image -> (1, 3, 896, 896) normalized tensor.

    The same steps as get_transform() in RemoteSAM, which also transforms a label image
    that inference does not have.
    """
    resized = TF.resize(image, [INPUT_SIZE, INPUT_SIZE])  # bilinear, as RemoteSAM's
    return TF.normalize(TF.to_tensor(resized), MEAN, STD).unsqueeze(0)


def find_regions(probs: np.ndarray, return_mask: bool) -> list[Instance]:
    """Split the predicted mask into connected regions, highest score first.

    The mask is every pixel whose target probability is above 0.5: the same pixels as
    the argmax over the two classes in the original code. As in RemoteSAM's utils.M2B, a
    region's box is the box around its pixels, and its score is the mean probability
    inside it. Regions smaller than MIN_REGION_SHARE of the largest are dropped.
    """
    mask = (probs > 0.5).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count == 1:  # label 0 is the background: no region at all
        return []
    smallest = MIN_REGION_SHARE * stats[1:, cv2.CC_STAT_AREA].max()
    regions = []
    for label in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[label])
        if area < smallest:
            continue
        pixels = labels == label
        regions.append(
            Instance(
                box=(x, y, x + w, y + h),
                score=float(probs[pixels].mean(dtype=np.float64)),
                mask=encode_mask(pixels) if return_mask else None,
            )
        )
    regions.sort(key=lambda region: region.score, reverse=True)
    return regions


def encode_mask(mask: np.ndarray) -> Rle:
    """One (H, W) boolean mask -> COCO RLE, the format Sam3Predictor sends too."""
    rle = mask_utils.encode(np.asfortranarray(mask, dtype=np.uint8))
    return Rle(size=rle["size"], counts=rle["counts"].decode("ascii"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run RemoteSAM on one image, without the HTTP service."
    )
    parser.add_argument("image", type=Path, help="e.g. data/sam3_test/images/00008.jpg")
    parser.add_argument("sentence", help="one English sentence, in quotes")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    predictor = RemoteSamPredictor.load()
    with Image.open(args.image) as image:
        image = image.convert("RGB")
    torch.cuda.reset_peak_memory_stats()  # so the peak below is that of predict() alone
    started = time.perf_counter()
    response = predictor.predict(image, args.sentence)
    total_ms = (time.perf_counter() - started) * 1000
    cut = f", cut to {MAX_TOKENS}" if response.truncated else ""
    size = f"{response.width}x{response.height}"
    print(f"{args.image.name}: {size}, {response.tokens} tokens{cut}")
    for index, region in enumerate(response.regions):
        box = [round(value) for value in region.box]
        print(f"  region {index}: box {box}, score {region.score:.2f}")
    if not response.regions:
        print("  no region")
    # inference_ms is the GPU part; the rest is resizing, tokenizing, regions and RLE.
    print(
        f"inference {response.inference_ms:.1f} ms, predict() {total_ms:.1f} ms in all"
    )
    health = predictor.info()
    peak = torch.cuda.max_memory_allocated() / 1_000_000_000
    print(
        f"{health.gpu_model}: {health.gpu_memory_allocated_gb} GB allocated, "
        f"{peak:.2f} GB at the peak of predict()"
    )


if __name__ == "__main__":
    main()
