import random

import pytest

from promptshield.generator.style import (
    COLOR_PAIRS,
    FONT_FAMILIES,
    FONT_SIZES_PX,
    FONT_WEIGHTS,
    LOOKS,
    Style,
    _relative_luminance,
    contrast_ratio,
    sample_style,
)


def test_contrast_black_on_white_is_21():
    assert contrast_ratio("#000000", "#ffffff") == pytest.approx(21.0)


def test_contrast_is_symmetric():
    assert contrast_ratio("#1a1a1a", "#f5f7fa") == contrast_ratio("#f5f7fa", "#1a1a1a")


def test_contrast_gray_777_fails_threshold():
    assert contrast_ratio("#777777", "#ffffff") < 4.5


def test_axes_exact():
    assert FONT_FAMILIES == ("Inter", "Roboto", "Noto Serif", "Roboto Mono", "Roboto Condensed", "Lora")
    # Capped at 22 px, not the spec's original 32 (DECISIONS 2026-11-26, text sizes 12-22 px).
    assert FONT_SIZES_PX == (12, 14, 16, 18, 20, 22)
    assert FONT_WEIGHTS == (400, 600, 700)
    assert LOOKS == ("plain", "card", "alert", "button")
    assert len(COLOR_PAIRS) == 16 and len(set(COLOR_PAIRS)) == 16


def test_every_color_pair_contrast():
    for fg, bg in COLOR_PAIRS:
        assert contrast_ratio(fg, bg) >= 4.5, (fg, bg)


def test_dark_pairs_count():
    assert sum(_relative_luminance(bg) < 0.2 for _, bg in COLOR_PAIRS) >= 8


def test_sample_style_draws_look_last():
    rng = random.Random(9)
    style = sample_style(rng)
    replay = random.Random(9)
    color, background = replay.choice(COLOR_PAIRS)
    expected = Style(replay.choice(FONT_FAMILIES), replay.choice(FONT_SIZES_PX), replay.choice(FONT_WEIGHTS),
                     color, background, replay.choice(LOOKS))
    assert style == expected
    assert rng.random() == replay.random()


def test_every_look_is_drawn():
    rng = random.Random(0)
    assert {sample_style(rng).look for _ in range(200)} == set(LOOKS)


def test_sample_style_is_deterministic_and_in_range():
    a, b = sample_style(random.Random(5)), sample_style(random.Random(5))
    assert a == b
    assert a.font_family in FONT_FAMILIES
    assert a.font_size_px in FONT_SIZES_PX
    assert a.font_weight in FONT_WEIGHTS
    assert (a.color, a.background) in COLOR_PAIRS
    assert a.look in LOOKS


def test_to_label_keys():
    label = sample_style(random.Random(0)).to_label()
    assert set(label) == {
        "font_family", "font_size_px", "font_weight", "color", "background", "contrast_ratio", "look"
    }
    assert label["contrast_ratio"] == round(label["contrast_ratio"], 2)
