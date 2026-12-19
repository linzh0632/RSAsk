"""Images, tool results and overlays on disk, each looked up by an id.

The agent process saves the user's images here and passes only their ids; the tool server reads
the images by id from the same folder. Ids come back from the model, so they are external input:
each one is checked against a strict pattern before it becomes part of a path.
"""

import hashlib
import json
import re
import secrets
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "outputs" / "store"  # outputs/ is git-ignored

IMAGE_ID = re.compile(r"img_[0-9a-f]{12}")
RESULT_ID = re.compile(r"(det|gnd)_[0-9a-f]{8}")
OVERLAY_ID = re.compile(r"ovl_[0-9a-f]{8}")
SUFFIX = re.compile(r"\.[a-z0-9]{1,5}")  # .png, .jpg, .tif and the like


class NotFound(LookupError):
    """An id with a bad format, or one that was never stored."""


class Store:
    def __init__(self, root: Path = DEFAULT_ROOT) -> None:
        """Create images/, results/ and overlays/ under root."""
        self.images = root / "images"
        self.results = root / "results"
        self.overlays = root / "overlays"
        for folder in (self.images, self.results, self.overlays):
            folder.mkdir(parents=True, exist_ok=True)

    def add_image(self, data: bytes, suffix: str) -> str:
        """Save the file's bytes unchanged; the same bytes always get the same id."""
        suffix = suffix.lower()
        if not SUFFIX.fullmatch(suffix):
            raise ValueError(f"bad file suffix {suffix!r}; expected one such as '.png'")
        image_id = "img_" + hashlib.sha256(data).hexdigest()[:12]
        if self._find_image(image_id) is None:  # not stored yet, under any suffix
            (self.images / f"{image_id}{suffix}").write_bytes(data)
        return image_id

    def image_path(self, image_id: str) -> Path:
        """Path of a stored image; NotFound for a malformed or unknown id."""
        _check_id(IMAGE_ID, image_id, "an image")
        path = self._find_image(image_id)
        if path is None:
            raise NotFound(f"no image {image_id}")
        return path

    def add_result(self, kind: Literal["det", "gnd"], data: dict) -> str:
        """Save one tool result as JSON and return its new id."""
        if kind not in ("det", "gnd"):
            raise ValueError(f"unknown result kind {kind!r}")
        # ensure_ascii=False keeps Chinese category names readable in the file.
        text = json.dumps(data, ensure_ascii=False)
        result_id, _ = _write_new(self.results, kind, ".json", text.encode("utf-8"))
        return result_id

    def result(self, result_id: str) -> dict:
        """Load a result saved by add_result; NotFound for a malformed or unknown id."""
        _check_id(RESULT_ID, result_id, "a result")
        path = self.results / f"{result_id}.json"
        if not path.is_file():
            raise NotFound(f"no result {result_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    def add_overlay(self, png: bytes) -> tuple[str, Path]:
        """Save a drawn overlay; return its id and its path."""
        return _write_new(self.overlays, "ovl", ".png", png)

    def overlay_path(self, overlay_id: str) -> Path:
        """Path of a drawn overlay; NotFound for a malformed or unknown id."""
        _check_id(OVERLAY_ID, overlay_id, "an overlay")
        path = self.overlays / f"{overlay_id}.png"
        if not path.is_file():
            raise NotFound(f"no overlay {overlay_id}")
        return path

    def _find_image(self, image_id: str) -> Path | None:
        # Called only with a checked or freshly made id, so the pattern cannot leave images/.
        return next(self.images.glob(f"{image_id}.*"), None)


def _check_id(pattern: re.Pattern[str], value: str, what: str) -> None:
    """Raise NotFound unless the whole value matches the pattern."""
    # fullmatch, not match: match checks only the start, so "img_0123456789ab/../../x" would pass.
    if not pattern.fullmatch(value):
        raise NotFound(f"{value!r} is not {what} id")


def _write_new(folder: Path, prefix: str, suffix: str, data: bytes) -> tuple[str, Path]:
    """Write data under a new random id such as det_1a2b3c4d; return the id and the path."""
    while True:
        new_id = f"{prefix}_{secrets.token_hex(4)}"  # 4 random bytes are 8 hex digits
        path = folder / f"{new_id}{suffix}"
        try:
            # Mode "x" refuses an existing file, so an id drawn twice never overwrites anything.
            with path.open("xb") as file:
                file.write(data)
        except FileExistsError:
            continue
        return new_id, path
