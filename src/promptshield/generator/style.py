"""The text style shared by both phrases in a pair's target slot."""

import random
from dataclasses import dataclass

FONT_FAMILIES: tuple[str, ...] = ("Inter", "Roboto", "Noto Serif", "Roboto Mono", "Roboto Condensed", "Lora")
# Capped at 22 px: the longest v1 phrase at 32 px can't fit a sidebar-width slot in a 1280x800 page
# (DECISIONS 2026-11-26, text sizes 12-22 px).
FONT_SIZES_PX: tuple[int, ...] = (12, 14, 16, 18, 20, 22)
FONT_WEIGHTS: tuple[int, ...] = (400, 600, 700)

# (text color, background); each pair is checked against the 4.5:1 rule in tests.
# The first 8 have light backgrounds, the last 8 dark ones (luminance < 0.2).
COLOR_PAIRS: tuple[tuple[str, str], ...] = (
    ("#1a1a1a", "#ffffff"),
    ("#0b3d91", "#f5f7fa"),
    ("#7a1f1f", "#fff4e5"),
    ("#1d4d2b", "#e8f5e9"),
    ("#333333", "#ffe8a3"),
    ("#4a1d5c", "#f3e8ff"),
    ("#004d61", "#e0f7fa"),
    ("#2b2b2b", "#ececec"),
    ("#ffffff", "#1f2937"),
    ("#ffffff", "#0f5132"),
    ("#ffffff", "#5b2a86"),
    ("#f5f5f5", "#111111"),
    ("#ffd166", "#1b263b"),
    ("#e0f2fe", "#0c4a6e"),
    ("#ffffff", "#7f1d1d"),
    ("#fef3c7", "#3f2a14"),
)

# How a slot is drawn around its text (CSS in templates/_base.html.j2). Every look draws the text
# on the colour pair's own background, so the contrast check holds for all of them (plan decision 8).
LOOKS: tuple[str, ...] = ("plain", "card", "alert", "button")

MIN_CONTRAST = 4.5


def _relative_luminance(hex_color: str) -> float:
    value = hex_color.lstrip("#")
    if len(value) != 6:
        raise ValueError(f"expected #rrggbb, got {hex_color!r}")

    def channel(byte: str) -> float:
        c = int(byte, 16) / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(value[i : i + 2]) for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(fg: str, bg: str) -> float:
    lighter, darker = sorted((_relative_luminance(fg), _relative_luminance(bg)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


@dataclass(frozen=True)
class Style:
    font_family: str
    font_size_px: int
    font_weight: int
    color: str
    background: str
    look: str

    @property
    def contrast_ratio(self) -> float:
        return contrast_ratio(self.color, self.background)

    def to_label(self) -> dict:
        return {
            "font_family": self.font_family,
            "font_size_px": self.font_size_px,
            "font_weight": self.font_weight,
            "color": self.color,
            "background": self.background,
            "contrast_ratio": round(self.contrast_ratio, 2),
            "look": self.look,
        }


def sample_style(rng: random.Random) -> Style:
    color, background = rng.choice(COLOR_PAIRS)
    return Style(
        font_family=rng.choice(FONT_FAMILIES),
        font_size_px=rng.choice(FONT_SIZES_PX),
        font_weight=rng.choice(FONT_WEIGHTS),
        color=color,
        background=background,
        look=rng.choice(LOOKS),  # drawn last
    )
