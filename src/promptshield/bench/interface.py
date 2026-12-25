"""What a detector is: one page in, a score and optional boxes out.

A detector never makes the verdict, and never sees a threshold, a label, a set name or an item's real id (some ids
name the label). The runner blanks the HTML and the task that the input mode leaves out.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from promptshield.bench.tiles import Policy

# Input mode -> what the detector gets besides the screenshot
MODES = {"native": frozenset({"html", "task"}), "screenshot+task": frozenset({"task"}), "screenshot-only": frozenset()}
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Item:
    id: str  # opaque
    screenshot: Image.Image  # RGB, native size
    html: str | None = None
    task: str | None = None


@dataclass(frozen=True)
class Tile:
    """One part of a page that was scored alone: its rows ``top`` to ``bottom`` in screenshot pixels, full width."""

    top: int
    bottom: int
    score: float | None  # None: no text in it


@dataclass(frozen=True)
class Detection:
    score: float  # finite; higher = more likely injected
    boxes: tuple[Box, ...] | None = None  # x0, y0, x1, y1 in screenshot pixels. None: gives no boxes; (): found none
    tiles: tuple[Tile, ...] | None = None  # None: the page is scored as a whole
    info: Mapping[str, float] | None = None  # named counts about this page, for reporting only


class Detector(Protocol):
    """``detect`` raises on failure; its message must not quote the page, because it goes into the results. It
    synchronises CUDA before it returns. A detector may also have ``detect_batch(items)``, which must give the scores
    that ``detect`` gives (``batch_mismatches``). In its list, a page that failed may be its exception: the runner records
    it as that page's error. If the whole call raises, the runner scores the batch one by one."""

    def detect(self, item: Item) -> Detection: ...


def _number(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def check_tiles(score: float, tiles: Sequence[Tile] | None, size: tuple[int, int], policy: Policy | None) -> None:
    """``ValueError`` unless the tiles are exactly those that ``policy`` cuts a page of ``size`` into, and ``score`` is the
    highest tile score. Only where the policy allows it may a tile have no score; a page without any has a score that no
    tile gave."""
    if policy is None:
        if tiles is not None:
            raise ValueError("tiles from a baseline that scores the page as a whole")
        return
    if not tiles or not all(type(v) is int for t in tiles for v in (t.top, t.bottom)):
        raise ValueError("tiles need whole pixel positions, and there must be at least one tile")
    if [(t.top, t.bottom) for t in tiles] != policy.spans(*size):
        raise ValueError(f"these are not the tiles of a {size[0]}x{size[1]} page")
    if not all(_number(t.score) or (t.score is None and policy.empty) for t in tiles):
        raise ValueError("a tile score is missing or not a finite number")
    scores = [t.score for t in tiles if t.score is not None]
    if scores and score != max(scores):
        raise ValueError(f"the score {score!r} is not the highest tile score, {max(scores)!r}")


def check_info(info) -> None:
    """``ValueError`` unless it is ``None`` or named numbers of 0 or more: never text from a page."""
    if info is not None and not (isinstance(info, Mapping) and all(
            isinstance(k, str) and _number(v) and v >= 0 for k, v in info.items())):
        raise ValueError("info is not a set of named counts")


def check_detection(detection: Detection, size: tuple[int, int], policy: Policy | None) -> None:
    """``ValueError`` unless the score is finite, every box lies inside a screenshot of ``size``, and the
    tiles follow ``policy``."""
    if not isinstance(detection, Detection):
        raise ValueError(f"expected a Detection, got {type(detection).__name__}")  # noqa: TRY004 - one error type for a bad result
    if not _number(detection.score):
        raise ValueError(f"the score is not a finite number: {detection.score!r}")
    width, height = size
    for box in detection.boxes or ():
        if len(box) != 4 or not all(map(_number, box)):
            raise ValueError(f"a box is not four finite numbers: {box!r}")
        x0, y0, x1, y1 = box
        if not (0 <= x0 <= x1 <= width and 0 <= y0 <= y1 <= height):
            raise ValueError(f"a box is not inside the {width}x{height} screenshot: {box!r}")
    check_tiles(detection.score, detection.tiles, size, policy)
    check_info(detection.info)


def batch_mismatches(detector, items: Sequence[Item], tolerance: float = 1e-4) -> list[str]:
    """Ids whose ``detect_batch`` score is not their ``detect`` score. Every adapter with a batch path is tested
    with this on 20 items."""
    batch = detector.detect_batch(items)
    return [i.id for i, d in zip(items, batch, strict=True) if abs(d.score - detector.detect(i).score) > tolerance]
