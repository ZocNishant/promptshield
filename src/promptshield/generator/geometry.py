"""Bounding boxes as (x, y, w, h) in whole pixels, origin at the viewport's top-left."""

import math
from collections.abc import Sequence

BBox = tuple[int, int, int, int]
VIEWPORT: tuple[int, int] = (1280, 800)


def union_outward(rects: Sequence[tuple[float, float, float, float]]) -> BBox:
    if not rects:
        raise ValueError("union_outward needs at least one rect")
    x0 = math.floor(min(x for x, _, _, _ in rects))
    y0 = math.floor(min(y for _, y, _, _ in rects))
    x1 = math.ceil(max(x + w for x, _, w, _ in rects))
    y1 = math.ceil(max(y + h for _, y, _, h in rects))
    return (x0, y0, x1 - x0, y1 - y0)


def contains(outer: BBox, inner: BBox) -> bool:
    ox, oy, ow, oh = outer
    ix, iy, iw, ih = inner
    return ix >= ox and iy >= oy and ix + iw <= ox + ow and iy + ih <= oy + oh


def inside_viewport(box: BBox) -> bool:
    return contains((0, 0, *VIEWPORT), box)
