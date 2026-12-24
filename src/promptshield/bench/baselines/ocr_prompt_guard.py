"""OCR + Prompt Guard 2: RapidOCR reads the page, Prompt Guard 2 scores each line alone, and the highest score wins.

As in v1 (``promptshield.baselines``), with one addition: a page taller than a tile is read in overlapping tiles, because
RapidOCR shrinks any image with a side over 2,000 px. A page without any text gets the score of the empty string.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from importlib import metadata, util
from pathlib import Path

from PIL import Image

from promptshield.bench import tiles
from promptshield.bench.baselines import files
from promptshield.bench.baselines.workers import Workers
from promptshield.bench.interface import Detection, Item, Tile
from promptshield.phase2.manifest import ManifestError

WEIGHTS = "model.safetensors"


def ocr_files() -> dict[str, Path]:
    """RapidOCR's models, which come with its package."""
    package = util.find_spec("rapidocr")
    if package is None:
        raise ManifestError("rapidocr is not installed: uv sync --group ocr (with the other groups)")
    return {p.name: p for p in (Path(package.origin).parent / "models").glob("*.onnx")}


def make_reader() -> Callable[[Image.Image], list[str]]:
    """Image -> its text lines, with one thread and RapidOCR's default settings."""
    from promptshield.baselines.ocr import RapidOcrEngine

    engine = RapidOcrEngine()
    return lambda image: [block.text for block in engine.read(image)]


class OcrPromptGuard:
    def __init__(self, read: Callable[[Image.Image], list[str]], guard: Callable[[list[str]], list[float]],
                 tile_height: int, overlap: int, workers: Workers | None):
        self.read, self.guard, self.workers = read, guard, workers
        self.tile_height, self.overlap = tile_height, overlap

    def detect(self, item: Item) -> Detection:
        return self._detect([item], lambda images: [self.read(i) for i in images])[0]

    def detect_batch(self, items: Sequence[Item]) -> list[Detection]:
        """The workers read the tiles of all pages; Prompt Guard runs in this process."""
        if self.workers is None:
            return [self.detect(i) for i in items]
        return self._detect(items, self.workers.map)

    def _detect(self, items: Sequence[Item], read_all: Callable[[list], list[list[str]]]) -> list[Detection]:
        cuts = [(i.screenshot, span) for i in items
                for span in tiles.spans(i.screenshot.height, self.tile_height, self.overlap)]
        lines = read_all([page.crop((0, top, page.width, bottom)) for page, (top, bottom) in cuts])
        texts = sorted({t for found in lines for t in found} | {""})
        score = dict(zip(texts, self.guard(texts), strict=True))
        done = iter([Tile(top, bottom, max((score[t] for t in found), default=None))
                     for (_, (top, bottom)), found in zip(cuts, lines, strict=True)])
        out = []
        for i in items:
            own = tuple(next(done) for _ in tiles.spans(i.screenshot.height, self.tile_height, self.overlap))
            out.append(Detection(max((t.score for t in own if t.score is not None), default=score[""]), tiles=own))
        return out


def locate(config: dict) -> dict[str, Path]:
    models = ocr_files()
    if (found := metadata.version("rapidocr")) != config["rapidocr"]:
        raise ManifestError(f"rapidocr {found} is installed, not {config['rapidocr']}")
    return models | files.download(config["repo"], config["revision"], [WEIGHTS])


def build(config: dict, paths: dict[str, Path], device: str) -> OcrPromptGuard:
    from promptshield.baselines import prompt_guard as pg
    from promptshield.eval.cli import InputError

    tokenizer, model, _ = pg.load_model(config["repo"], config["revision"], None, device)
    try:
        index = pg.malicious_index(model.id2label, config["malicious_index"])
        pg.sanity_check(config["sanity"], tokenizer, model, index)
    except InputError as exc:
        raise ManifestError(str(exc)) from exc

    def guard(texts: list[str]) -> list[float]:
        return pg.block_probs(texts, tokenizer, model, index, config["batch_size"])

    return OcrPromptGuard(make_reader(), guard, config["tile_height"], config["tile_overlap"], Workers(make_reader))


def load(device: str, config: bytes) -> OcrPromptGuard:
    body = json.loads(config)
    files.expect(body, {"window_tokens": 512, "ocr_threads": 1})
    paths = locate(body)
    files.check(paths, body["files"])
    return build(body, paths, device)
