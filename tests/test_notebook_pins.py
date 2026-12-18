"""Pinned notebooks: each file's bytes must hash to its pin in ``configs/notebook_pins.json``.

A Colab "Save a copy in GitHub" commits the notebook straight to the branch, and twice it put back an
old version of the student notebook on main (751357e, f30c97b). With a pin, any change to a pinned
notebook fails this test unless the same change updates the pin, so it can't land silently.
"""

import hashlib
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PINS = REPO / "configs" / "notebook_pins.json"


def _pins() -> dict[str, str]:
    return {k: v for k, v in json.loads(PINS.read_text(encoding="utf-8")).items() if not k.startswith("_")}


def test_pin_file_lists_the_student_notebook():
    assert "notebooks/v2_distill_student_colab.ipynb" in _pins()


@pytest.mark.parametrize("rel", sorted(_pins()))
def test_notebook_matches_its_pin(rel):
    path = REPO / rel
    assert path.is_file(), f"{rel} is pinned in {PINS.name} but missing"
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == _pins()[rel], (
        f"{rel} has SHA-256 {actual}, but {PINS.name} pins {_pins()[rel]}. If this change is intended, "
        f"update the pin in the same PR; if it came from a Colab save, restore the reviewed version.")
