"""Draw detection results on the image: translucent masks, boxes and index numbers."""

import io
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as mask_utils

RED = (255, 64, 64)
MASK_OPACITY = 100  # out of 255


def draw(
    image_path: Path,
    instances: Sequence[dict],
    indices: Sequence[int] | None = None,
    color: tuple[int, int, int] = RED,
) -> bytes:
    """Draw the masks (translucent), the boxes and their index numbers on the image;
    return PNG bytes.

    instances: dicts with "box" and "mask", as the store keeps them.
    indices: the number written by each box, its index in the stored result;
        0, 1, 2, ... by default.
    """
    indices = list(range(len(instances))) if indices is None else list(indices)
    image = Image.open(image_path).convert("RGB")
    if instances:
        # Merge first, then decode once: decoding 123 boats one by one would take
        # 800 x 800 x 123 bytes, about 79 MB.
        masks = [instance["mask"] for instance in instances]
        union = mask_utils.decode(mask_utils.merge(masks))  # height x width, 0 or 1
        opacity = Image.fromarray(union * MASK_OPACITY)  # 0 outside the masks
        image.paste(Image.new("RGB", image.size, color), mask=opacity)
    pen = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=14)
    for index, instance in zip(indices, instances):
        x_min, y_min, x_max, y_max = instance["box"]
        pen.rectangle((x_min, y_min, x_max, y_max), outline=color, width=2)
        pen.text((x_min, max(y_min - 16, 0)), str(index), fill=color, font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
