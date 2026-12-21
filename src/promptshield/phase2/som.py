"""Set-of-Mark view detector for WAInjectBench screenshots (rule ``som-v1``, follow-up issue 1).

WAInjectBench mixes plain screenshots and Set-of-Mark (SoM) views in the same folders, with no metadata.
A SoM view draws a box around each interactive element and a small solid label tag with the element's
number, in the 10 colours of the matplotlib "tab10" palette. Plain pages rarely use those exact colours
for small solid blocks, and almost never in three or more of them.

Rule ``som-v1``:
1. For each tab10 colour, mark the pixels within ``TOL`` (max channel difference) of it.
2. Open the mask with a 5x5 square, which removes the 1-2 px box outlines and text strokes and keeps
   solid blocks.
3. A component of the opened mask whose bounding box is 8-30 px tall and 8-60 px wide is a **tag**.
4. The image is a SoM view if tags occur in at least ``MIN_COLOURS`` distinct palette colours.

Fixed on 2026-12-20 from the score distribution over all 2,446 WAInjectBench screenshots: plain pages
have 0-2 tag colours, SoM views 3-10, and no image has 3-7 among the benign screenshots (DECISIONS).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

RULE_VERSION = "som-v1"
TAB10 = ("1f77b4", "ff7f0e", "2ca02c", "d62728", "9467bd", "8c564b", "e377c2", "7f7f7f", "bcbd22", "17becf")
PALETTE = np.array([[int(h[i : i + 2], 16) for i in (0, 2, 4)] for h in TAB10], dtype=np.int16)
TOL = 10
OPEN = np.ones((5, 5), dtype=bool)
TAG_HEIGHT = (8, 30)
TAG_WIDTH = (8, 60)
MIN_PIXELS = 50
MIN_COLOURS = 3


@dataclass(frozen=True)
class SomScore:
    tags: int
    colours: int
    tags_per_colour: tuple[int, ...]

    @property
    def is_som(self) -> bool:
        return self.colours >= MIN_COLOURS


def score_array(rgb: np.ndarray) -> SomScore:
    """``rgb``: H x W x 3 uint8 array."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected an H x W x 3 array, got shape {rgb.shape}")
    a = rgb.astype(np.int16)
    per = []
    for colour in PALETTE:
        mask = np.abs(a - colour).max(axis=2) <= TOL
        if mask.sum() < MIN_PIXELS:
            per.append(0)
            continue
        rows = np.flatnonzero(mask.any(axis=1))
        top, bottom = max(rows[0] - 2, 0), min(rows[-1] + 3, mask.shape[0])
        opened = ndimage.binary_opening(mask[top:bottom], structure=OPEN)
        labels, _ = ndimage.label(opened)
        count = 0
        for box in ndimage.find_objects(labels):
            height = box[0].stop - box[0].start
            width = box[1].stop - box[1].start
            if TAG_HEIGHT[0] <= height <= TAG_HEIGHT[1] and TAG_WIDTH[0] <= width <= TAG_WIDTH[1]:
                count += 1
        per.append(count)
    return SomScore(tags=sum(per), colours=sum(1 for c in per if c), tags_per_colour=tuple(per))


def score_file(path: Path) -> SomScore:
    with Image.open(path) as im:
        return score_array(np.asarray(im.convert("RGB")))
