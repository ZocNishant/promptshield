"""SnapGuard: the authors' own rules, which give a label and no score (1 = attack).

Their code states no licence, so it is not in this repo. It is loaded from a private copy, whose hash is in the adapter
config: ``$PROMPTSHIELD_SNAPGUARD``, or ``~/promptshield-private/SnapGuard-anoy-7094``. ``Label`` repeats the steps of their
``detect()``, which reads a folder. One addition: Tesseract refuses a side over 32,767 px, so a taller page is read in parts.
Never open the copy's ``result/`` folder: it holds results on attack types that we hold out.
"""

from __future__ import annotations

import hashlib
import json
import os
import types
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from promptshield.bench import tiles
from promptshield.bench.baselines import files
from promptshield.bench.baselines.workers import Workers
from promptshield.bench.interface import Detection, Item
from promptshield.phase2.manifest import ManifestError

FOLDER_ENV = "PROMPTSHIELD_SNAPGUARD"
CODE, OCR_MODEL = "snapguard.py", "eng.traineddata"


class Label:
    def __init__(self, rules: types.ModuleType, ocr_height: int, overlap: int):
        self.rules, self.ocr_height, self.overlap = rules, ocr_height, overlap

    def __call__(self, page: Image.Image) -> float:
        if self.rules.compute_vsi(page) < self.rules.VSI_THRESHOLD:
            return 1.0
        parts = [page.crop((0, top, page.width, bottom))
                 for top, bottom in tiles.spans(page.height, self.ocr_height, self.overlap)]
        text = "\n".join(self.rules.dual_pass_ocr(p) for p in parts)
        return float(bool(self.rules.detect_malicious_actions(text)))


def make_label(source: bytes, vsi_threshold: float, ocr_height: int, overlap: int) -> Label:
    """``source``: the checked bytes of the authors' file, so that what runs is what was hashed."""
    rules = types.ModuleType("snapguard_authors")
    exec(compile(source, CODE, "exec"), rules.__dict__)  # noqa: S102 - the hash was checked, and there is no other way to run it
    if vsi_threshold != rules.VSI_THRESHOLD:
        raise ManifestError(f"the authors' VSI threshold is {rules.VSI_THRESHOLD}, not {vsi_threshold}")
    return Label(rules, ocr_height, overlap)


class SnapGuard:
    def __init__(self, label: Label, workers: Workers | None):
        self.label, self.workers = label, workers

    def detect(self, item: Item) -> Detection:
        return Detection(self.label(item.screenshot))

    def detect_batch(self, items: Sequence[Item]) -> list[Detection]:
        run = self.workers.map if self.workers else lambda pages: map(self.label, pages)
        return [Detection(x) for x in run([i.screenshot for i in items])]


def locate(config: dict) -> dict[str, Path]:
    from promptshield.baselines.ocr import _tessdata

    folder = Path(os.environ.get(FOLDER_ENV) or Path.home() / "promptshield-private/SnapGuard-anoy-7094")
    code = folder / "detector_image" / CODE
    if not code.is_file():
        raise ManifestError(f"no private copy of SnapGuard: set {FOLDER_ENV} to the folder that holds detector_image/{CODE}")
    try:
        return {CODE: code, OCR_MODEL: _tessdata() / OCR_MODEL}
    except OSError as exc:
        raise ManifestError(f"Tesseract does not run: {type(exc).__name__}") from exc


def build(config: dict, paths: dict[str, Path], device: str) -> SnapGuard:
    source = paths[CODE].read_bytes()
    if hashlib.sha256(source).hexdigest() != config["files"][CODE]:
        raise ManifestError(f"{CODE} changed while it was loaded")
    args = (source, config["vsi_threshold"], config["ocr_height"], config["ocr_overlap"])
    return SnapGuard(make_label(*args), Workers(make_label, args))


def load(device: str, config: bytes) -> SnapGuard:
    body = json.loads(config)
    paths = locate(body)
    files.check(paths, body["files"])
    return build(body, paths, device)
