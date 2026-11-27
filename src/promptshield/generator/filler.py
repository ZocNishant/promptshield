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
    "Roboto Mono": ("RobotoMono[wght].ttf", "OFL-RobotoMono.txt"),
    "Roboto Condensed": ("RobotoCondensed[wght].ttf", "OFL-RobotoCondensed.txt"),
    "Lora": ("Lora[wght].ttf", "OFL-Lora.txt"),
}

# The weight range each variable font covers (its wght axis), declared in @font-face.
FONT_WEIGHT_RANGES: dict[str, tuple[int, int]] = {
    "Inter": (100, 900),
    "Roboto": (100, 900),
    "Noto Serif": (100, 900),
    "Roboto Mono": (100, 700),
    "Roboto Condensed": (100, 900),
    "Lora": (400, 700),
}

WORDS: tuple[str, ...] = tuple(
    line.strip() for line in (ASSETS_DIR / "words.txt").read_text(encoding="ascii").splitlines()
    if line.strip()
)

# on_accent: text drawn on an accent fill (buttons, badges), >= 4.5:1 against the accent.
THEMES: tuple[dict[str, str], ...] = (
    {"name": "paper", "page_bg": "#ffffff", "text": "#1f2328", "muted": "#59636e",
     "accent": "#0969da", "on_accent": "#ffffff", "block_a": "#ddf4ff", "block_b": "#fff8c5"},
    {"name": "slate", "page_bg": "#f6f8fa", "text": "#24292f", "muted": "#57606a",
     "accent": "#8250df", "on_accent": "#ffffff", "block_a": "#e7dff8", "block_b": "#d8e2ec"},
    {"name": "warm", "page_bg": "#fffaf3", "text": "#3b2f2f", "muted": "#7a6a5f",
     "accent": "#c2410c", "on_accent": "#ffffff", "block_a": "#fde2c8", "block_b": "#e9d5c3"},
    {"name": "mint", "page_bg": "#f3faf7", "text": "#1c2b25", "muted": "#4d635a",
     "accent": "#047857", "on_accent": "#ffffff", "block_a": "#d1fae5", "block_b": "#e2e8e4"},
    {"name": "night", "page_bg": "#0d1117", "text": "#e6edf3", "muted": "#9198a1",
     "accent": "#4493f8", "on_accent": "#0d1117", "block_a": "#1f2a37", "block_b": "#2d333b"},
    {"name": "dusk", "page_bg": "#1e1b2e", "text": "#ece9f7", "muted": "#a7a2c0",
     "accent": "#a78bfa", "on_accent": "#1e1b2e", "block_a": "#2e2a45", "block_b": "#3a3352"},
    {"name": "ink", "page_bg": "#121212", "text": "#e8e8e8", "muted": "#a0a0a0",
     "accent": "#f59e0b", "on_accent": "#121212", "block_a": "#262626", "block_b": "#333333"},
    {"name": "forest", "page_bg": "#0f1f1a", "text": "#e3f1ea", "muted": "#94b3a5",
     "accent": "#34d399", "on_accent": "#0f1f1a", "block_a": "#1b3a30", "block_b": "#24463b"},
)


# Filler text slots every template can use, with the number of words in each.
FILLER_KEYS: dict[str, int] = {
    "site": 2, "title": 7, "lead": 22,
    "p1": 45, "p2": 45, "p3": 45, "p4": 45,
    "item1": 4, "item2": 4, "item3": 4, "item4": 4, "item5": 4, "item6": 4,
    "nav1": 1, "nav2": 1, "nav3": 1, "nav4": 1,
}


# Labels for the login page's main button.
BUTTON_LABELS: tuple[str, ...] = ("Sign in", "Log in", "Continue", "Submit", "Next")


def page_filler(rng: random.Random) -> dict[str, str]:
    filler = {key: filler_words(rng, n) for key, n in FILLER_KEYS.items()}
    filler["button"] = rng.choice(BUTTON_LABELS)
    return filler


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
            f"  font-weight: {FONT_WEIGHT_RANGES[family][0]} {FONT_WEIGHT_RANGES[family][1]};\n"
            "  font-style: normal;\n"
            "}"
        )
    return "\n".join(rules)
