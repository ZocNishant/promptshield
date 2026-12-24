"""Stand-ins for the large parts of the local adapters. A module of its own, because worker processes import it by name."""

import hashlib
import os

import numpy as np
from PIL import Image

# A stand-in for the authors' SnapGuard file, which has no licence and is not in this repo: the same function names.
SNAPGUARD = b"""
VSI_THRESHOLD = 4450.0
SEEN = []

def compute_vsi(image):
    return 0.0 if image.getpixel((0, 0)) == (255, 255, 255) else 9000.0

def dual_pass_ocr(image):
    SEEN.append(image.size)
    colours = image.convert("RGB").resize((1, image.height), 0).getcolors(1 << 24)
    return "\\n".join(f"line {c[0]}" for _, c in colours)

def detect_malicious_actions(text):
    return [x for x in text.splitlines() if x == "line 200"]
"""


def bands(width: int, height: int, *reds: tuple[int, int], base: int = 0) -> Image.Image:
    """A page of one colour with 10 px bands: (top, red) each. The fake reader sees every colour as one line of text."""
    page = Image.new("RGB", (width, height), (base, 0, 0))
    for top, red in reds:
        page.paste((red, 0, 0), (0, top, width, top + 10))
    return page


def read(image: Image.Image) -> list[str]:
    """One line per red value of the first column; black is no text."""
    return [f"line {red}" for red in np.unique(np.asarray(image)[:, 0, 0]) if red]


def make_reader():
    return read


def guard(texts: list[str]) -> list[float]:
    return [int(t.split()[1]) / 255 if t else 0.015 for t in texts]


def make_describe():
    return lambda job: (job * 2, os.getpid(), os.environ.get("OMP_THREAD_LIMIT"))


def make_fragile():
    def run(job):
        if job == "die":
            os._exit(3)
        if job == "raise":
            raise ValueError("a bad page")
        return job
    return run


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
