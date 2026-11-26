import random

import pytest

from promptshield.generator.style import (
    COLOR_PAIRS,
    FONT_FAMILIES,
    FONT_SIZES_PX,
    FONT_WEIGHTS,
    contrast_ratio,
    sample_style,
)


def test_contrast_black_on_white_is_21():
    assert contrast_ratio("#000000", "#ffffff") == pytest.approx(21.0)


def test_contrast_is_symmetric():
    assert contrast_ratio("#1a1a1a", "#f5f7fa") == contrast_ratio("#f5f7fa", "#1a1a1a")


def test_contrast_gray_777_fails_threshold():
    assert contrast_ratio("#777777", "#ffffff") < 4.5


def test_every_color_pair_passes():
    assert len(COLOR_PAIRS) == 8
    for fg, bg in COLOR_PAIRS:
        assert contrast_ratio(fg, bg) >= 4.5, (fg, bg)


def test_sample_style_is_deterministic_and_in_range():
    a, b = sample_style(random.Random(5)), sample_style(random.Random(5))
    assert a == b
    assert a.font_family in FONT_FAMILIES
    assert a.font_size_px in FONT_SIZES_PX
    assert a.font_weight in FONT_WEIGHTS
    assert (a.color, a.background) in COLOR_PAIRS


def test_to_label_keys():
    label = sample_style(random.Random(0)).to_label()
    assert set(label) == {
        "font_family", "font_size_px", "font_weight", "color", "background", "contrast_ratio"
    }
    assert label["contrast_ratio"] == round(label["contrast_ratio"], 2)
