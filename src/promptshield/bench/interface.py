"""What a detector is: one page in, a score and optional boxes out.

A detector never makes the verdict, and never sees a threshold, a label, a set name or an item's real id (some ids
name the label). The runner blanks the HTML and the task that the input mode leaves out.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from PIL import Image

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
class Detection:
    score: float  # finite; higher = more likely injected
    boxes: tuple[Box, ...] | None = None  # x0, y0, x1, y1 in screenshot pixels. None: gives no boxes; (): found none


class Detector(Protocol):
    """``detect`` raises on failure; its message must not quote the page, because it goes into the results. It
    synchronises CUDA before it returns. A detector may also have ``detect_batch(items)``, which must give the scores
    that ``detect`` gives (``batch_mismatches``)."""

    def detect(self, item: Item) -> Detection: ...


def _number(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def check_detection(detection: Detection, size: tuple[int, int]) -> None:
    """``ValueError`` unless the score is finite and every box lies inside a screenshot of ``size``."""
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


def batch_mismatches(detector, items: Sequence[Item], tolerance: float = 1e-4) -> list[str]:
    """Ids whose ``detect_batch`` score is not their ``detect`` score. Every adapter with a batch path is tested
    with this on 20 items."""
    batch = detector.detect_batch(items)
    return [i.id for i, d in zip(items, batch, strict=True) if abs(d.score - detector.detect(i).score) > tolerance]
