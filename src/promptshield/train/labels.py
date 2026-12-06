"""Patch labels on the 25x40 grid of 32 px cells (spec "Labels and loss"), in numpy so CI can test them.

Plain words: on the injected twin, a cell whose overlap with the (shifted, canvas-clipped) target
text box is at least 10% of the cell (102.4 px^2) is positive; a cell with a smaller, non-zero
overlap is ignored (left out of the loss); every other cell is negative. Every cell of the clean
twin is negative, the benign twin's slot included.
"""

import numpy as np

CELL = 32
ROWS, COLS = 25, 40
WIDTH, HEIGHT = COLS * CELL, ROWS * CELL
MIN_OVERLAP = 0.10 * CELL * CELL


def overlap_areas(bbox, dx: int = 0, dy: int = 0) -> np.ndarray:
    """Each cell's overlap in px^2 with box ``[x, y, w, h]`` shifted by (dx, dy), clipped to the canvas."""
    x, y, w, h = bbox
    x0, y0 = max(0, x + dx), max(0, y + dy)
    x1, y1 = min(WIDTH, x + dx + w), min(HEIGHT, y + dy + h)
    edges_x, edges_y = np.arange(COLS) * CELL, np.arange(ROWS) * CELL
    ox = np.clip(np.minimum(x1, edges_x + CELL) - np.maximum(x0, edges_x), 0, None)
    oy = np.clip(np.minimum(y1, edges_y + CELL) - np.maximum(y0, edges_y), 0, None)
    return (oy[:, None] * ox[None, :]).astype(np.float64)


def patch_labels(bbox, injected: bool, dx: int = 0, dy: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(target, mask), both (25, 40): target 1.0 on positive cells; mask False on ignored cells."""
    if not injected or bbox is None:
        return np.zeros((ROWS, COLS), np.float32), np.ones((ROWS, COLS), bool)
    area = overlap_areas(bbox, dx, dy)
    positive = area >= MIN_OVERLAP
    ignored = (area > 0) & ~positive
    return positive.astype(np.float32), ~ignored
