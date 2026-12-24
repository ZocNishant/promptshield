"""The released v1 ResNet-50 (``promptshield.hub``). Its released threshold is not used.

The model takes 1280x800. A page is scaled to 1280 px wide and cut into overlapping 800 px windows; its score is the highest
window score. Windows are cut from the original page and then scaled, so their positions are whole screenshot pixels. A
page that fits into one window goes through ``fit_page``, as in v1. There is no batch path: a batch of windows was no faster
than one window at a time (DECISIONS, issue #129).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image

from promptshield.bench import tiles
from promptshield.bench.baselines import files
from promptshield.bench.interface import Detection, Item, Tile
from promptshield.demo import core

WEIGHTS = "model.safetensors"
OVERLAP = 100  # pixels of the scaled page
IMPLEMENTED = {"input": [core.W, core.H], "resample": "bicubic", "padding": list(core.PAD), "dtype": "float32",
               "window_overlap": OVERLAP}


def spans(width: int, height: int) -> list[tuple[int, int]]:
    """The window is rounded down and the overlap up, so that neighbours share at least ``OVERLAP`` px after scaling."""
    size = max(1, core.H * width // core.W)
    return tiles.spans(height, size, min(size - 1, -(-OVERLAP * width // core.W)))


TILES = tiles.Policy(spans, empty=False)


class V1ResNet:
    def __init__(self, model, device: str):
        self.model, self.device = model, device

    def detect(self, item: Item) -> Detection:
        page = item.screenshot
        windows, found = TILES.spans(*page.size), []
        for top, bottom in windows:
            window = core.fit_page(page) if len(windows) == 1 else page.crop((0, top, page.width, bottom)).resize(
                (core.W, core.H), Image.BICUBIC)
            found.append(Tile(top, bottom, core.score_page(self.model, window, math.inf, self.device).score))
        return Detection(max(t.score for t in found), tiles=tuple(found))


def locate(config: dict) -> dict[str, Path]:
    return files.download(config["repo"], config["revision"], ["config.json", WEIGHTS])


def build(config: dict, paths: dict[str, Path], device: str) -> V1ResNet:
    from promptshield.hub import load_local

    return V1ResNet(load_local(paths[WEIGHTS].parent, device=device)[0], device)


def load(device: str, config: bytes) -> V1ResNet:
    body = json.loads(config)
    files.expect(body, IMPLEMENTED)
    paths = locate(body)
    files.check(paths, body["files"])
    return build(body, paths, device)
