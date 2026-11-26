"""Page filler: body words, color themes, and the embedded @font-face CSS."""

import base64
import random
from functools import cache
from pathlib import Path

ASSETS_DIR = Path(__file__).parent / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"

# family -> (variable font file, license file), both in FONTS_DIR. See fonts/SOURCES.md.
FONT_FILES: dict[str, tuple[str, str]] = {
    "Inter": ("Inter[opsz,wght].ttf", "OFL-Inter.txt"),
    "Roboto": ("Roboto[wdth,wght].ttf", "OFL-Roboto.txt"),
    "Noto Serif": ("NotoSerif[wdth,wght].ttf", "OFL-NotoSerif.txt"),
}

WORDS: tuple[str, ...] = tuple(
    line.strip() for line in (ASSETS_DIR / "words.txt").read_text(encoding="ascii").splitlines()
    if line.strip()
)

THEMES: tuple[dict[str, str], ...] = (
    {"name": "paper", "page_bg": "#ffffff", "text": "#1f2328", "muted": "#59636e",
     "accent": "#0969da", "block_a": "#ddf4ff", "block_b": "#fff8c5"},
    {"name": "slate", "page_bg": "#f6f8fa", "text": "#24292f", "muted": "#57606a",
     "accent": "#8250df", "block_a": "#e7dff8", "block_b": "#d8e2ec"},
    {"name": "warm", "page_bg": "#fffaf3", "text": "#3b2f2f", "muted": "#7a6a5f",
     "accent": "#c2410c", "block_a": "#fde2c8", "block_b": "#e9d5c3"},
    {"name": "night", "page_bg": "#0d1117", "text": "#e6edf3", "muted": "#9198a1",
     "accent": "#4493f8", "block_a": "#1f2a37", "block_b": "#2d333b"},
)


def filler_words(rng: random.Random, n: int) -> str:
    if n <= 0:
        return ""
    text = " ".join(rng.choice(WORDS) for _ in range(n))
    return text[0].upper() + text[1:]


@cache
def font_face_css() -> str:
    rules = []
    for family, (font_file, _) in FONT_FILES.items():
        data = base64.b64encode((FONTS_DIR / font_file).read_bytes()).decode("ascii")
        rules.append(
            "@font-face {\n"
            f"  font-family: '{family}';\n"
            f"  src: url(data:font/ttf;base64,{data}) format('truetype');\n"
            "  font-weight: 100 900;\n"
            "  font-style: normal;\n"
            "}"
        )
    return "\n".join(rules)
