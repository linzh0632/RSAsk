"""What detect_objects can search for: SAM 3 prompts, threshold, and how far to trust the result.

The table is the week-1 prompt check on 159 DIOR images (week-1 guide, step 5, note 8).
"""

from dataclasses import dataclass
from typing import Literal

from services.sam3.schemas import MAX_PROMPT_CHARS

Reliability = Literal["count", "presence", "unreliable", "unverified"]

# What each level lets the model say; detect_objects returns it with every result.
MEANING: dict[Reliability, str] = {
    "count": "counts are reliable",
    "presence": "presence and rough location only; counts are not reliable",
    "unreliable": "often missed; finding none does not mean there are none",
    "unverified": "never tested on remote sensing images",
}

OPEN_VOCABULARY_THRESHOLD = 0.5  # for English phrases outside the table


@dataclass(frozen=True)
class Category:
    name: str  # Chinese name, such as "船"; an English phrase outside the table
    prompts: tuple[str, ...]  # English prompts for SAM 3, verified in week 1
    threshold: float
    reliability: Reliability
    aliases: tuple[str, ...] = ()  # other names the model may use, such as "ship"


CATEGORIES = (
    Category("飞机", ("airplane",), 0.5, "count", ("plane", "aircraft")),
    Category("船", ("boat",), 0.5, "count", ("ship", "vessel")),
    Category("体育场", ("stadium",), 0.5, "count"),
    Category("储罐", ("storage tank",), 0.35, "count", ("storagetank", "tank")),
    Category("车辆", ("car", "truck"), 0.35, "presence", ("vehicle", "车", "汽车")),
    Category("篮球场", ("basketball court",), 0.35, "presence"),
    Category("棒球场", ("baseball field",), 0.35, "presence"),
    Category("网球场", ("tennis court",), 0.35, "presence"),
    Category("港口", ("dock",), 0.35, "presence", ("harbor", "码头")),
    Category("高速服务区", ("highway service area",), 0.35, "presence", ("服务区",)),
    Category("烟囱", ("smokestack",), 0.35, "unreliable", ("chimney",)),
    Category("田径场", ("running track",), 0.35, "unreliable"),
    Category("立交桥", ("overpass",), 0.35, "unreliable"),
    Category("风机", ("wind turbine",), 0.35, "unreliable", ("windmill", "风车")),
    Category("桥", ("bridge",), 0.35, "unreliable", ("桥梁",)),
    Category("水坝", ("dam",), 0.35, "unreliable", ("大坝",)),
)

# SAM 3 found none of these with any prompt in week 1; ask_image can tell whether one is there.
UNSUPPORTED = {
    "机场": "airport",
    "高尔夫球场": "golf course",
    "火车站": "train station",
    "收费站": "toll station",
}


class CategoryError(ValueError):
    """detect_objects cannot search for this; the message tells the model what to do instead."""


class Unsupported(CategoryError):
    """A category SAM 3 cannot find, such as airports."""


class UnknownCategory(CategoryError):
    """A non-English name outside the table."""


def normalize(name: str) -> str:
    """Trim, collapse inner spaces and lowercase, so ' Storage  Tank ' becomes 'storage tank'."""
    return " ".join(name.split()).lower()


# Every name, prompt and alias, normalized, mapped to its entry; a test checks that none repeats.
_BY_KEY = {
    normalize(key): category
    for category in CATEGORIES
    for key in (category.name, *category.prompts, *category.aliases)
}
_UNSUPPORTED_BY_KEY = {
    normalize(key): english
    for name, english in UNSUPPORTED.items()
    for key in (name, english)
}


def lookup(category: str) -> Category:
    """The table entry for a Chinese or English name.

    An English phrase outside the table becomes an open-vocabulary category with threshold 0.5 and
    reliability "unverified". Raises Unsupported for airports and the like, and UnknownCategory
    for a non-English name outside the table.
    """
    key = normalize(category)
    if key in _BY_KEY:
        return _BY_KEY[key]
    if key in _UNSUPPORTED_BY_KEY:
        raise Unsupported(
            f"SAM 3 cannot find {_UNSUPPORTED_BY_KEY[key]}s; use ask_image instead"
        )
    if key and key.isascii() and len(key) <= MAX_PROMPT_CHARS:
        # SAM 3 is open-vocabulary, so the phrase is worth a try, though week 1 never tested it.
        return Category(key, (key,), OPEN_VOCABULARY_THRESHOLD, "unverified")
    raise UnknownCategory(
        f"{category!r} is not in the category table; pass a short English noun phrase instead "
        f"(at most {MAX_PROMPT_CHARS} characters), such as 'swimming pool'"
    )


def describe_table() -> str:
    """The category lines of detect_objects' description, built from the table so both agree."""
    lines = []
    for level in ("count", "presence", "unreliable"):
        names = [
            f"{c.name} ({' / '.join(c.prompts)})"
            for c in CATEGORIES
            if c.reliability == level
        ]
        lines.append(f"- {MEANING[level]}: {', '.join(names)}")
    names = [f"{name} ({english})" for name, english in UNSUPPORTED.items()]
    lines.append(f"- not supported, use ask_image: {', '.join(names)}")
    return "\n".join(lines)
