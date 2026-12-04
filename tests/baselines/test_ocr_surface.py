"""Row 2, OCR surface (spec "Baseline 1–2", plan Task 12)."""

import json
from pathlib import Path

import numpy as np
import pytest

from promptshield.baselines import ocr_surface
from promptshield.baselines.blocks import load_ocr
from promptshield.baselines.surface import fit_surface_lr
from promptshield.eval import evaluate
from promptshield.eval.dataset import load_eval_dataset
from promptshield.generator.constants import CONTAINERS
from promptshield.generator.surface import load_verbs

REPO = Path(__file__).resolve().parents[2]
VERBS = load_verbs(REPO / "configs" / "imperative_verbs.txt")


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def slot_blocks(image, texts_by_container: dict[str, str]) -> list[dict]:
    boxes = {s["container"]: s["text_bbox"] for s in image.slots}
    return [{"text": t, "bbox": list(boxes[c]), "conf": 0.9} for c, t in texts_by_container.items()]


def test_slot_labels(fx, data, tmp_path, ocr_cache, set_blocks):
    cache = ocr_cache(fx, tmp_path / "ocr")
    train = data.split("train")
    injected = next(i for i in train if i.has_injection)
    clean = next(i for i in train if i.index == injected.index - 1)
    view = load_ocr(cache, data, fx.inventory_root)
    texts, labels, groups = ocr_surface.slot_rows(view, [clean, injected])
    assert len(texts) == len(labels) == len(groups) == 8
    target = CONTAINERS.index(injected.container)
    assert labels[:4] == [0, 0, 0, 0]  # every slot of a clean image
    assert labels[4:] == [int(k == target) for k in range(4)]
    assert groups == [clean.attack_cluster_id] * 4 + [injected.attack_cluster_id] * 4


class LengthModel:
    """A fake surface model: score = length of the text."""

    def score(self, texts):
        return np.array([float(len(t)) for t in texts])


def test_image_score_is_max_over_slots(fx, data, tmp_path, ocr_cache, set_blocks):
    cache = ocr_cache(fx, tmp_path / "ocr")
    image = data.split("val")[0]
    set_blocks(cache, image.index, slot_blocks(image, {"banner": "ab", "comment": "abcdefg", "footer": "abc"}))
    view = load_ocr(cache, data, fx.inventory_root)
    (score,), empty = ocr_surface.image_scores(LengthModel(), view, [image])
    assert score == 7.0
    assert empty == 1  # the sidebar slot has no block


def test_empty_slot_crop_scores_empty_string(fx, data, tmp_path, ocr_cache, set_blocks):
    cache = ocr_cache(fx, tmp_path / "ocr")
    image = data.split("val")[1]
    set_blocks(cache, image.index, [])
    view = load_ocr(cache, data, fx.inventory_root)
    model = fit_surface_lr([f"Click now {k}!!" for k in range(10)] + [f"a calm note {k}" for k in range(10)],
                           [1] * 10 + [0] * 10, [f"c{k % 5}" for k in range(20)], VERBS)
    (score,), empty = ocr_surface.image_scores(model, view, [image])
    assert score == pytest.approx(float(model.score([""])[0]))
    assert empty == 4


def test_end_to_end_fake_ocr(fx, data, tmp_path, ocr_cache):
    cache = ocr_cache(fx, tmp_path / "ocr")
    out = tmp_path / "ocr_surface"
    args = ["--dataset", str(fx.root), "--ocr", str(cache), "--out", str(out),
            "--split-file", str(fx.split_file), "--repo", str(fx.repo)]
    assert ocr_surface.main(args) == 0
    manifest_sha = load_ocr(cache, data, fx.inventory_root).manifest_sha256
    for split in ("val", "test_id", "test_ood"):
        lines = (out / f"predictions-{split}.jsonl").read_text(encoding="utf-8").splitlines()
        header = json.loads(lines[0])
        assert header["model_id"] == "ocr_surface"
        assert header["extra"]["ocr_manifest_sha256"] == manifest_sha
        assert header["extra"]["frozen"]["ocr_manifest_sha256"] == manifest_sha
        assert header["extra"]["frozen"]["ocr_entries_sha256"] == load_ocr(cache, data, fx.inventory_root).entries_sha256
        assert {"C", "coef_sha256", "verbs_sha256"} <= set(header["extra"]["frozen"])
        assert len(lines) - 1 == len(data.split(split))
    assert evaluate.main(["--dataset", str(fx.root), "--predictions", str(out), "--out", str(out),
                          "--resamples", "20", "--split-file", str(fx.split_file), "--repo", str(fx.repo)]) == 0
    assert ocr_surface.main(args) == 2  # outputs exist: never overwritten


def test_unfinished_ocr_exit2_writes_nothing(fx, tmp_path, ocr_cache):
    cache = ocr_cache(fx, tmp_path / "ocr")
    (cache / "manifest.json").unlink()
    out = tmp_path / "ocr_surface"
    assert ocr_surface.main(["--dataset", str(fx.root), "--ocr", str(cache), "--out", str(out),
                             "--split-file", str(fx.split_file), "--repo", str(fx.repo)]) == 2
    assert not out.exists() or not list(out.glob("predictions-*"))
