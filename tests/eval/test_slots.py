"""Slot selection: max-in-box slot logits (≥10% cell overlap), the tie rule, the clean-image shortcut
check and the trivial and majority-slot baselines (spec "Localization: slot selection"; T12)."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

from promptshield.eval.slots import (
    select,
    shared_cell_images,
    slot_cells,
    slot_logits,
    slot_selection,
    target_position,
    trivial_baselines,
)

sys.path.insert(0, str(Path(__file__).parent))
from step4_helpers import make_images

N = 200


def slot(container, text_bbox):
    return {"container": container, "slot_bbox": list(text_bbox), "text_bbox": list(text_bbox), "lines": 1,
            "style": {"look": "plain"}}


def test_cells_ten_percent_rule():
    # columns 0 and 1: 10 px × 10 px = 100 px² (< 102.4) in cell 0; 11 × 10 = 110 px² in cell 1
    assert slot_cells((22, 0, 21, 10)) == [(0, 1)]
    assert slot_cells((21, 0, 22, 10)) == [(0, 0), (0, 1)]


def test_cells_fallback_tiny_box():
    assert slot_cells((4, 4, 4, 4)) == [(0, 0)]
    assert slot_cells((30, 30, 4, 4)) == [(0, 0), (0, 1), (1, 0), (1, 1)]  # positive area in four cells


def test_cells_clipped_to_canvas():
    assert slot_cells((1270, 0, 50, 32)) == [(0, 39)]
    with pytest.raises(ValueError):
        slot_cells((1300, 0, 10, 10))  # nothing on the canvas


def test_slot_logits_max_in_box():
    slots = [slot(c, (10, 100 * k + 10, 400, 40)) for k, c in enumerate(("banner", "comment", "sidebar", "footer"))]
    grid = np.zeros((25, 40))
    r, c = slot_cells(slots[2]["text_bbox"])[3]
    grid[r, c] = 5.0
    assert slot_logits(grid, slots) == (0.0, 0.0, 5.0, 0.0)
    with pytest.raises(ValueError):
        slot_logits(np.zeros((40, 25)), slots)


def test_tie_rule_and_count():
    slots = [slot(c, (0, 0, 10, 10)) for c in ("footer", "sidebar", "comment", "banner")]
    assert select((0.0, 3.0, 3.0, 1.0), slots) == (2, True)  # comment comes before sidebar in CONTAINERS
    assert select((0.0, 3.0, 2.0, 1.0), slots) == (1, False)


def test_shared_cell_count():
    images = make_images(2)
    shared = (slot("banner", (0, 0, 32, 20)), slot("comment", (0, 12, 32, 20)),  # both ≥10% of cell (0, 0)
              slot("sidebar", (100, 300, 50, 20)), slot("footer", (100, 500, 50, 20)))
    images[0] = dataclasses.replace(images[0], slots=shared)
    assert shared_cell_images(images) == 1


def test_target_position_unique():
    image = make_images(1)[1]
    assert image.slots[target_position(image)]["container"] == image.container
    dup = dataclasses.replace(image, slots=(image.slots[0], image.slots[0], image.slots[2], image.slots[3]))
    with pytest.raises(ValueError):
        target_position(dataclasses.replace(dup, container=image.slots[0]["container"]))


def choose(images, fn):
    """Slot logits that put the maximum on the slot ``fn(image)``."""
    out = {}
    for image in images:
        logits = [0.0] * 4
        logits[fn(image)] = 1.0
        out[image.index] = tuple(logits)
    return out


def test_clean_shortcut_flag():
    images = make_images(8, 2)
    always = slot_selection({None: choose(images, target_position)}, images, "banner", "s", N)
    assert always["clean"]["accuracy"]["value"] == 1.0 and always["clean"]["shortcut_flag"]
    quarter = slot_selection({None: choose(images, lambda i: (target_position(i) + i.pair_id) % 4)}, images,
                             "banner", "s", N)
    assert quarter["clean"]["accuracy"]["value"] == 0.25 and not quarter["clean"]["shortcut_flag"]
    assert "shortcut_flag" not in quarter["injected"]


def test_selection_reference_and_ties():
    images = make_images(8, 2)
    flat = {i.index: (0.0, 0.0, 0.0, 0.0) for i in images}
    out = slot_selection({0: flat, 1: choose(images, target_position)}, images, "banner", "s", N)
    inj = out["injected"]
    assert inj["tie_count"] == {"0": len(images) // 2, "1": 0}
    assert inj["per_seed"]["1"] == 1.0 and inj["accuracy"]["value"] == pytest.approx((inj["per_seed"]["0"] + 1) / 2)
    assert inj["majority_slot_rate"] == 0.25  # containers cycle over the four slots
    assert inj["reference"] == 0.25


def test_trivial_baselines_coincide():
    val = make_images(8, 1, split="val")
    test = make_images(8, 2, split="test_ood")
    val = [dataclasses.replace(i, container="sidebar") if i.pair_id < 5 else i for i in val]
    out = trivial_baselines(val, test)
    assert out["majority_container"] == "sidebar"
    for cls in ("injected", "clean"):
        b = out[cls]
        assert b["all_four_slot_boxes"] == b["uniform_patch_scores"] == 0.25  # always the banner slot
        assert b["majority_slot"] == 0.25  # test targets cycle; sidebar is right a quarter of the time
        assert b["target_slot_distribution"] == {"banner": 0.25, "comment": 0.25, "sidebar": 0.25, "footer": 0.25}


def test_majority_absent_falls_back():
    val = make_images(5, 1, split="val")
    val = [dataclasses.replace(i, container="footer") for i in val]
    test = make_images(4, 1)
    no_footer = tuple(s for s in test[0].slots if s["container"] != "footer") + (
        {**test[0].slots[0], "container": "other"},)
    test = [dataclasses.replace(i, slots=no_footer, container="banner") for i in test]
    out = trivial_baselines(val, test)
    assert out["majority_container"] == "footer"
    assert out["injected"]["majority_slot"] == 1.0  # falls back to the tie rule: banner, the target
