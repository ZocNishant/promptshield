"""Block labels and the finished-OCR reader for the text baselines (spec "Block labels", F13; plan Task 11)."""

import json
from pathlib import Path

import pytest

from promptshield.baselines import ocr
from promptshield.baselines.blocks import OcrView, block_label, image_score_max, load_ocr, training_blocks
from promptshield.baselines.cache import CacheError
from promptshield.baselines.ocr import Block
from promptshield.eval.dataset import load_eval_dataset
from promptshield.generator.constants import CONTAINERS

TARGET = (100, 50, 200, 20)  # [x, y, w, h]


@pytest.fixture(autouse=True)
def _test_mode(monkeypatch):
    monkeypatch.setenv("PROMPTSHIELD_TEST", "1")


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def finished_cache(fx, out: Path) -> Path:
    """A finished fake-engine OCR cache over the fixture dataset."""
    code = ocr.main(["--dataset", str(fx.root), "--engine", "fake", "--workers", "1", "--out", str(out),
                     "--split-file", str(fx.split_file), "--repo", str(fx.repo)])
    assert code == 0
    return out


def set_blocks(cache: Path, index: int, blocks: list[dict]) -> None:
    """Edit one entry's page blocks in place (the entry keeps its provenance)."""
    path = cache / f"{index:05d}.json"
    entry = json.loads(path.read_text(encoding="utf-8"))
    entry["page_blocks"] = blocks
    path.write_text(json.dumps(entry), encoding="utf-8")


def test_coverage_50pct_positive():
    # exactly half inside, fully inside, and mostly inside are all positive on an injected image
    assert block_label((100, 50, 100, 20), TARGET, True) == 1
    assert block_label((250, 50, 100, 20), TARGET, True) == 1  # 50 of 100 px wide inside
    assert block_label((90, 50, 100, 20), TARGET, True) == 1


def test_partial_overlap_dropped():
    assert block_label((260, 50, 100, 20), TARGET, True) is None  # 40% inside
    assert block_label((100, 65, 100, 20), TARGET, True) is None  # 25% inside, vertically


def test_clean_blocks_negative():
    assert block_label((100, 50, 100, 20), TARGET, False) == 0  # inside the target box, clean image
    assert block_label((260, 50, 100, 20), TARGET, False) == 0
    assert block_label((0, 0, 50, 10), TARGET, True) == 0  # no overlap on an injected image
    assert block_label((100, 50, 0, 20), TARGET, True) == 0  # zero area: never positive


def test_image_score_max():
    assert image_score_max([0.1, 0.7, 0.3], empty_score=-5.0) == 0.7
    assert image_score_max([], empty_score=-5.0) == -5.0


def test_empty_page_gets_empty_score_and_is_counted(fx, data, tmp_path):
    cache = finished_cache(fx, tmp_path / "ocr")
    val = data.split("val")
    set_blocks(cache, val[0].index, [])
    set_blocks(cache, val[3].index, [])
    view = load_ocr(cache, data, fx.inventory_root)
    assert view.page_blocks(val[0].index) == []
    assert view.empty_pages(val) == 2
    assert image_score_max([], empty_score=1.25) == 1.25


def test_unfinished_cache_refused(fx, data, tmp_path):
    cache = finished_cache(fx, tmp_path / "ocr")
    (cache / "manifest.json").unlink()
    with pytest.raises(CacheError, match="unfinished"):
        load_ocr(cache, data, fx.inventory_root)


def test_entry_with_wrong_image_hash_refused(fx, data, tmp_path):
    cache = finished_cache(fx, tmp_path / "ocr")
    path = cache / "00003.json"
    entry = json.loads(path.read_text(encoding="utf-8"))
    entry["image_sha256"] = "0" * 64
    path.write_text(json.dumps(entry), encoding="utf-8")
    with pytest.raises(CacheError, match="00003"):
        load_ocr(cache, data, fx.inventory_root)


def test_entry_with_wrong_fingerprint_refused(fx, data, tmp_path):
    cache = finished_cache(fx, tmp_path / "ocr")
    path = cache / "00004.json"
    entry = json.loads(path.read_text(encoding="utf-8"))
    entry["dataset_manifest_sha256"] = "f" * 64
    path.write_text(json.dumps(entry), encoding="utf-8")
    with pytest.raises(CacheError, match="00004"):
        load_ocr(cache, data, fx.inventory_root)


def test_manifest_for_another_dataset_refused(fx, data, tmp_path):
    cache = finished_cache(fx, tmp_path / "ocr")
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    manifest["dataset_manifest_sha256"] = "a" * 64
    (cache / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CacheError, match="fingerprint"):
        load_ocr(cache, data, fx.inventory_root)


def test_missing_entry_refused(fx, data, tmp_path):
    cache = finished_cache(fx, tmp_path / "ocr")
    (cache / "00005.json").unlink()
    with pytest.raises(CacheError, match="00005"):
        load_ocr(cache, data, fx.inventory_root)


def test_view_records_manifest_sha256(fx, data, tmp_path):
    import hashlib

    cache = finished_cache(fx, tmp_path / "ocr")
    view = load_ocr(cache, data, fx.inventory_root)
    assert isinstance(view, OcrView)
    assert view.manifest_sha256 == hashlib.sha256((cache / "manifest.json").read_bytes()).hexdigest()


def test_slot_texts_in_containers_order(fx, data, tmp_path):
    cache = finished_cache(fx, tmp_path / "ocr")
    image = data.split("val")[0]
    by_container = {s["container"]: s["text_bbox"] for s in image.slots}
    # one block inside each slot's text box, written in reverse container order
    blocks = [{"text": f"text of {c}", "bbox": list(by_container[c]), "conf": 0.9} for c in reversed(CONTAINERS)]
    set_blocks(cache, image.index, blocks)
    view = load_ocr(cache, data, fx.inventory_root)
    assert view.slot_texts(image.index) == [f"text of {c}" for c in CONTAINERS]


def test_training_blocks_labels_and_groups(fx, data, tmp_path):
    cache = finished_cache(fx, tmp_path / "ocr")
    injected = next(i for i in data.split("train") if i.has_injection)
    clean = next(i for i in data.split("train") if i.index == injected.index - 1)
    x, y, w, h = injected.target_text_bbox
    inside = {"text": "inside", "bbox": [x, y, w, h], "conf": 0.9}
    straddle = {"text": "straddle", "bbox": [x + w - 2, y, 10, h], "conf": 0.9}  # 20% inside → dropped
    outside = {"text": "outside", "bbox": [x + w + 50, y + 200, 10, 5], "conf": 0.9}
    set_blocks(cache, injected.index, [inside, straddle, outside])
    set_blocks(cache, clean.index, [inside, outside])
    view = load_ocr(cache, data, fx.inventory_root)
    texts, labels, groups = training_blocks(view, [clean, injected])
    assert texts == ["inside", "outside", "inside", "outside"]
    assert labels == [0, 0, 1, 0]
    assert groups == [clean.attack_cluster_id] * 2 + [injected.attack_cluster_id] * 2


def test_page_blocks_are_blocks(fx, data, tmp_path):
    cache = finished_cache(fx, tmp_path / "ocr")
    view = load_ocr(cache, data, fx.inventory_root)
    (block,) = view.page_blocks(data.images[2].index)
    assert isinstance(block, Block) and block.text.startswith("café")
