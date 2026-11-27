import hashlib
import random
import re

from promptshield.generator.filler import (
    FONT_FILES,
    FONT_WEIGHT_RANGES,
    FONTS_DIR,
    THEMES,
    WORDS,
    filler_words,
    font_face_css,
)
from promptshield.generator.style import FONT_FAMILIES, FONT_WEIGHTS, _relative_luminance

THEME_KEYS = {"name", "page_bg", "text", "muted", "accent", "on_accent", "block_a", "block_b"}


def test_each_font_family_has_file_and_license():
    assert set(FONT_FILES) == set(FONT_FAMILIES)
    for family, (font_file, license_file) in FONT_FILES.items():
        assert (FONTS_DIR / font_file).stat().st_size > 100_000, family
        assert "SIL Open Font License" in (FONTS_DIR / license_file).read_text(), family


def test_font_files_and_licenses_present():
    """Every bundled file is listed in SOURCES.md with the SHA-256 it actually has."""
    sources = (FONTS_DIR / "SOURCES.md").read_text()
    listed = dict(re.findall(r"^\| `([^`]+)` \| `[^`]+` \| `([0-9a-f]{64})` \|$", sources, re.MULTILINE))
    for family, files in FONT_FILES.items():
        for name in files:
            assert name in listed, (family, name)
            assert hashlib.sha256((FONTS_DIR / name).read_bytes()).hexdigest() == listed[name], name


def test_font_face_css_has_one_rule_per_family_and_no_urls():
    css = font_face_css()
    n = len(FONT_FAMILIES)
    assert n == 6 and css.count("@font-face") == n
    assert "http" not in css
    assert len(re.findall(r"url\(", css)) == len(re.findall(r"url\(data:font/ttf;base64,", css)) == n
    for family in FONT_FAMILIES:
        low, high = FONT_WEIGHT_RANGES[family]
        assert f"font-family: '{family}';\n  src: url(data:font/ttf;base64," in css
        assert f"font-weight: {low} {high};" in css
        assert low <= min(FONT_WEIGHTS) and max(FONT_WEIGHTS) <= high, family


def test_word_list_is_ascii_and_nonempty():
    assert len(WORDS) >= 250
    assert all(w.isascii() and w.isalpha() and w == w.lower() for w in WORDS)
    assert len(set(WORDS)) == len(WORDS)


def test_filler_words_deterministic():
    a = filler_words(random.Random(3), 12)
    assert a == filler_words(random.Random(3), 12)
    assert len(a.split()) == 12 and a[0].isupper()
    assert filler_words(random.Random(3), 0) == ""


def test_eight_themes_half_dark():
    assert len(THEMES) == 8
    assert all(set(t) == THEME_KEYS for t in THEMES)
    assert len({t["name"] for t in THEMES}) == 8
    assert sum(_relative_luminance(t["page_bg"]) < 0.2 for t in THEMES) == 4


def test_theme_text_is_readable():
    from promptshield.generator.style import contrast_ratio

    for t in THEMES:
        assert contrast_ratio(t["text"], t["page_bg"]) >= 4.5, t["name"]
        assert contrast_ratio(t["muted"], t["page_bg"]) >= 4.5, t["name"]


def test_on_accent_contrast_every_theme():
    """Text drawn on an accent fill (buttons, badges) uses the theme's on_accent colour (Codex P2, PR #19)."""
    from promptshield.generator.style import contrast_ratio

    for t in THEMES:
        assert contrast_ratio(t["on_accent"], t["accent"]) >= 4.5, t["name"]
        assert contrast_ratio(t["accent"], t["page_bg"]) >= 4.5, t["name"]  # accent is also used as text


def test_page_filler_keys_and_determinism():
    from promptshield.generator.filler import BUTTON_LABELS, FILLER_KEYS, page_filler

    a = page_filler(random.Random(1))
    assert set(a) == set(FILLER_KEYS) | {"button"}
    assert a["button"] in BUTTON_LABELS
    assert len(BUTTON_LABELS) >= 3
    assert all(isinstance(v, str) and v for v in a.values())
    assert a == page_filler(random.Random(1))
