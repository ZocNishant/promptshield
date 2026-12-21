"""Exact-duplicate and near-duplicate grouping for WAInjectBench screenshots (rule ``neardup-v1``).

Exact duplicates share a SHA-256; each is scored once. Near-duplicates are the same base page with a
different injection, pop-up, mark placement or view (plain vs Set-of-Mark). They are grouped so that the
dev/final split (issue 5) never puts versions of one page on both sides.

Rule ``neardup-v1`` (fixed 2026-12-20, DECISIONS):
1. Thumbnail: the top of the page, at most 1.6 x its width tall (an agent's first screens), box-resized
   to 64 x 96 RGB.
2. Two thumbnails differ at a pixel if any channel differs by more than ``PIXEL_TOL``.
3. Distance = differing pixels / pixels that are not near-white (min channel < ``WHITE``) in either
   thumbnail. Normalising by content area keeps mostly white pages from looking alike.
4. Two images are linked if their distance is at most ``LINK`` (0.35); groups are the connected components
   (single linkage) over **all** unique screenshots, across folders.

``LINK`` was chosen from contact sheets of pairs around it. Same-page pairs (one page with different pop-ups,
or its plain and Set-of-Mark views) reach about 0.37, and different pages start at about 0.355. 0.35 errs
toward merging: a merged group only makes the split coarser, while a missed link could put one page on both
sides. Some same-page pairs above 0.35 stay unlinked; this is reported as a limitation. Leaving the
Set-of-Mark colours out of the distance was tried and did not separate the two cases better.

5. **Reviewed same-page overrides** (``configs/phase2/neardup_overrides.json``): sets of images a human
   confirmed to be one page are linked as well, before the components are taken. EIA moves the injection around
   one page, so its same-page variants often sit above ``LINK`` (DECISIONS 2026-12-21).

The OCR'd-injection-text rule the spec offered as an alternative is not used: WAInjectBench reuses
injection templates across unrelated sites, so equal text would merge different pages into type-wide
groups (DECISIONS).
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

RULE_VERSION = "neardup-v1"
THUMB_W, THUMB_H = 64, 96
MAX_ASPECT = 1.6
PIXEL_TOL = 24
WHITE = 235
LINK = 0.35


def thumbnail(im: Image.Image) -> np.ndarray:
    im = im.convert("RGB")
    if im.width == 0 or im.height == 0:
        raise ValueError("zero-size image")
    crop = im.crop((0, 0, im.width, min(im.height, int(im.width * MAX_ASPECT))))
    return np.asarray(crop.resize((THUMB_W, THUMB_H), Image.BOX), dtype=np.int16).reshape(-1, 3)


def thumbnail_file(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return thumbnail(im)


def distances(thumbs: np.ndarray) -> np.ndarray:
    """N x N distance matrix for N thumbnails (N x P x 3 int16)."""
    thumbs = np.asarray(thumbs, dtype=np.int16)
    ink = thumbs.min(axis=2) < WHITE
    n = len(thumbs)
    out = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        differ = np.abs(thumbs - thumbs[i]).max(axis=2) > PIXEL_TOL
        either = ink | ink[i]
        out[i] = (differ & either).sum(axis=1) / np.maximum(either.sum(axis=1), 1)
    return out


def groups(dist: np.ndarray, link: float = LINK, same_page: list[list[int]] | None = None) -> list[int]:
    """Group label per item: connected components of ``dist <= link`` plus the ``same_page`` index sets
    (each set is linked as a chain), numbered by first member."""
    adj = np.asarray(dist) <= link
    for members in same_page or []:
        for a, b in pairwise(members):
            adj[a, b] = adj[b, a] = True
    _, labels = connected_components(csr_matrix(adj), directed=False)
    renumber: dict[int, int] = {}
    return [renumber.setdefault(int(lab), len(renumber)) for lab in labels]
