"""scripts/step4_robustness.py: corruptions keep 1280x800, the subsample is seeded, the latest complete run wins."""

import importlib.util
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("step4_robustness", REPO / "scripts" / "step4_robustness.py")
rob = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rob)


@pytest.mark.parametrize("name", rob.CORRUPTIONS)
def test_corruption_keeps_size_and_range(tmp_path, name):
    rng = np.random.default_rng(1)
    path = tmp_path / "page.png"
    Image.fromarray(rng.integers(0, 256, size=(800, 1280, 3), dtype=np.uint8)).save(path)
    x = rob.load_page(path, name)
    assert x.shape == (3, 800, 1280) and x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0
    clean = rob.load_page(path, "clean")
    assert np.array_equal(x, clean) == (name == "clean")


def test_unknown_corruption_refused():
    with pytest.raises(ValueError):
        rob.corrupt(Image.new("RGB", (1280, 800)), "rain")


@dataclass
class _Img:
    index: int
    pair_id: int


def test_subsample_is_seeded_and_keeps_whole_pairs():
    images = [_Img(2 * p + k, p) for p in range(50) for k in (0, 1)]
    a, b = rob.subsample(images, 10), rob.subsample(images, 10)
    assert a == b and len(a) == 20
    assert all(sum(i.pair_id == p for i in a) == 2 for p in {i.pair_id for i in a})
    assert rob.subsample(images, None) is images
    with pytest.raises(ValueError):
        rob.subsample(images, 51)


def test_latest_complete_run(tmp_path):
    for name, complete in (("resnet50-20261201T000000Z", True), ("resnet50-20261202T000000Z", False),
                           ("resnet50_kan-20261203T000000Z", True)):
        (tmp_path / name / "results").mkdir(parents=True)
        (tmp_path / name / "checkpoints").mkdir()
        if complete:
            (tmp_path / name / "results" / "run.json").write_text("{}")
            (tmp_path / name / "checkpoints" / "model.pt").write_bytes(b"")
    assert rob.latest_run(tmp_path, "resnet50").name == "resnet50-20261201T000000Z"
    with pytest.raises(FileNotFoundError):
        rob.latest_run(tmp_path, "mambavision_t")
