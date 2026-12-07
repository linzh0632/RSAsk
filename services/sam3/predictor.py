"""SAM 3 behind one object: load the model once, then find objects with English text prompts.

Everything that needs torch or SAM 3 lives here, so app.py stays a thin HTTP layer: it calls
Sam3Predictor.load() at startup, then predict() for /detect and info() for /health.
Runs on the GPU server in the sam3 env. To try it without the service, from the project root:

    CUDA_VISIBLE_DEVICES=0 python -m services.sam3.predictor data/sam3_test/images/00008.jpg airplane car

(python -m, because of the relative import below.)
"""

import argparse
import logging
import threading
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils

from .schemas import DetectResponse, HealthResponse, Instance, PromptResult, Rle, ServiceError

logger = logging.getLogger(__name__)

# Two levels up from services/sam3/ is the project root, so this works from any directory.
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "weights/sam3/sam3.pt"


def encode_masks(masks: torch.Tensor) -> list[Rle]:
    """Encode (N, H, W) boolean CPU masks as N COCO RLEs."""
    if len(masks) == 0:
        return []  # nothing found: the masks are (0, H, W) and there is nothing to encode
    # pycocotools wants uint8 in Fortran order, shaped (H, W, N).
    array = np.asfortranarray(masks.numpy().astype(np.uint8).transpose(1, 2, 0))
    # counts comes back as bytes; JSON needs str, and pycocotools decodes either.
    return [Rle(size=rle["size"], counts=rle["counts"].decode("ascii")) for rle in mask_utils.encode(array)]


class Sam3Predictor:
    """One SAM 3 model shared by all requests; a lock lets one request at a time use it."""

    def __init__(self, processor, device: str = "cuda") -> None:
        """Wrap a ready Sam3Processor. load() builds the real one; the tests pass a fake
        with the same four methods, so they run without a GPU."""
        self.processor = processor
        self.device = torch.device(device)
        # The confidence threshold is an attribute of the one shared processor, not part of a
        # request's state, so two requests at once would overwrite each other's threshold.
        # Taking turns also keeps two requests from competing for the same GPU.
        self._lock = threading.Lock()

    @classmethod
    def load(cls, checkpoint: Path = DEFAULT_CHECKPOINT, device: str = "cuda") -> "Sam3Predictor":
        """Build SAM 3 from the local checkpoint (never downloading it) and warm it up."""
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"SAM 3 checkpoint not found: {checkpoint}")
        # Imported here, not at the top, so the tests can use this module with a fake processor
        # on a machine without the SAM 3 repo.
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        started = time.perf_counter()
        # TF32 for the matmuls and convolutions left in float32, as in week 1. Unlike autocast,
        # these are process-wide settings, so setting them once here is enough.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        model = build_sam3_image_model(checkpoint_path=str(checkpoint), device=device, load_from_HF=False)
        predictor = cls(Sam3Processor(model, device=device), device)
        # Week 1: the first set_text_prompt took over 400 ms, later ones about 20 ms. Pay that once
        # here, with a black image the size of a DIOR one, rather than in the first real request.
        predictor.predict(Image.new("RGB", (800, 800)), ["airplane"], threshold=0.5)
        logger.info("SAM 3 loaded and warmed up in %.1f s", time.perf_counter() - started)
        return predictor

    def predict(self, image: Image.Image, prompts: list[str], threshold: float,
                return_masks: bool = True) -> DetectResponse:
        """Run all prompts on one PIL image; safe to call from several threads.

        Each prompt's instances are sorted by score, highest first.
        Raises ServiceError("out_of_memory") when the GPU runs out of memory.
        """
        if image.mode != "RGB":
            image = image.convert("RGB")  # SAM 3 normalizes exactly three channels
        width, height = image.size
        with self._lock:
            out_of_memory = False
            try:
                outputs, inference_ms = self._run_model(image, prompts, threshold, return_masks)
            except torch.cuda.OutOfMemoryError:
                out_of_memory = True
            if out_of_memory:
                # Outside the except block on purpose: in there, the exception's traceback still
                # holds the failed run's tensors, so their memory could not be handed back yet.
                torch.cuda.empty_cache()
                logger.warning("CUDA out of memory: %dx%d image, %d prompts", width, height, len(prompts))
                raise ServiceError("out_of_memory", "the GPU ran out of memory; try again later or with a smaller image")
        # RLE encoding is CPU work, so it runs after the lock is released: meanwhile the next
        # request can use the GPU.
        results = [self._to_result(prompt, *output) for prompt, output in zip(prompts, outputs)]
        return DetectResponse(width=width, height=height, threshold=threshold,
                              inference_ms=inference_ms, results=results)

    def info(self) -> HealthResponse:
        """GPU name and the memory this process has allocated, for /health."""
        return HealthResponse(
            gpu_model=torch.cuda.get_device_name(self.device),
            gpu_memory_allocated_gb=round(torch.cuda.memory_allocated(self.device) / 1_000_000_000, 2),
        )

    def _run_model(self, image: Image.Image, prompts: list[str], threshold: float,
                   return_masks: bool) -> tuple[list, float]:
        """The GPU part of predict; the caller holds the lock.

        Returns a (boxes, scores, masks) tuple of CPU tensors per prompt, with masks None unless
        asked for, and the milliseconds the GPU work took.
        """
        # Without a state this only stores the value; with a state that already holds results,
        # it would run detection again.
        self.processor.set_confidence_threshold(threshold)
        outputs = []
        # Autocast is per thread, and FastAPI runs a plain def endpoint in a worker thread, so it
        # is turned on here, in the thread that runs the model, not once at startup.
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            self._synchronize()
            started = time.perf_counter()
            state = self.processor.set_image(image)
            for prompt in prompts:
                # set_text_prompt overwrites the boxes, scores and masks in state, so clear the
                # previous prompt and copy this one's results out before the next one.
                self.processor.reset_all_prompts(state)
                state = self.processor.set_text_prompt(prompt=prompt, state=state)
                boxes = state["boxes"].float().cpu()  # may be bf16 and on the GPU: float() first
                scores = state["scores"].float().cpu()
                masks = state["masks"].squeeze(1).cpu() if return_masks else None  # (N, H, W) bool
                outputs.append((boxes, scores, masks))
            self._synchronize()
            inference_ms = round((time.perf_counter() - started) * 1000, 1)
        return outputs, inference_ms

    def _synchronize(self) -> None:
        """Wait for queued GPU work, so the timer measures the work rather than its launch."""
        if self.device.type == "cuda":  # nothing to wait for on the CPU, where the tests run
            torch.cuda.synchronize(self.device)

    @staticmethod
    def _to_result(prompt: str, boxes: torch.Tensor, scores: torch.Tensor,
                   masks: torch.Tensor | None) -> PromptResult:
        """One prompt's CPU tensors -> PromptResult, highest score first."""
        rles = encode_masks(masks) if masks is not None else [None] * len(scores)
        box_list, score_list = boxes.tolist(), scores.tolist()
        order = scores.argsort(descending=True).tolist()
        return PromptResult(prompt=prompt, instances=[
            Instance(box=box_list[i], score=score_list[i], mask=rles[i]) for i in order
        ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SAM 3 on one image, without the HTTP service.")
    parser.add_argument("image", type=Path, help="e.g. data/sam3_test/images/00008.jpg")
    parser.add_argument("prompts", nargs="+", help="English noun phrases; quote those with spaces, e.g. 'storage tank'")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    predictor = Sam3Predictor.load()
    with Image.open(args.image) as image:
        image = image.convert("RGB")
    started = time.perf_counter()
    response = predictor.predict(image, args.prompts, args.threshold)
    total_ms = (time.perf_counter() - started) * 1000
    print(f"{args.image.name}: {response.width}x{response.height}, threshold {response.threshold}")
    for result in response.results:
        top = ", ".join(f"{instance.score:.2f}" for instance in result.instances[:5])
        print(f"  {result.prompt}: {result.count}" + (f"  (top scores {top})" if top else ""))
    # inference_ms is the GPU part; the rest of predict() is RLE encoding and building the response.
    print(f"inference {response.inference_ms:.1f} ms, predict() {total_ms:.1f} ms in all")
    health = predictor.info()
    print(f"{health.gpu_model}: {health.gpu_memory_allocated_gb} GB allocated")


if __name__ == "__main__":
    main()
