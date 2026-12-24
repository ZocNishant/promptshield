"""Cutting a tall page into tiles, for detectors that would shrink it until its text is unreadable (spec "Tall pages")."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    """How a baseline cuts a page. Every result is checked against it: live, on resume, and when read back from git."""

    spans: Callable[[int, int], list[tuple[int, int]]]  # page width and height -> (top, bottom) of each tile
    empty: bool  # whether a tile may have no score, because there is no text in it


def spans(height: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """(top, bottom) of each tile. A page of at most ``size`` pixels is one tile. Every tile of a taller page is exactly
    ``size`` high, and neighbours share at least ``overlap`` pixels: the last tile is moved up to end with the page."""
    if height < 1 or not 0 <= overlap < size:
        raise ValueError(f"cannot cut {height} px into tiles of {size} px with an overlap of {overlap} px")
    if height <= size:
        return [(0, height)]
    tops = [*range(0, height - size, size - overlap), height - size]
    return [(top, top + size) for top in tops]
