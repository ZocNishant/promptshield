"""The image-free eval label index (results/eval_labels_v1.jsonl) used by the reproduce notebook."""

import json
from pathlib import Path

import pytest

from promptshield.eval.dataset import EVAL_SPLITS, load_eval_dataset
from promptshield.eval.label_index import LABEL_INDEX, load_label_index, render_label_index

REPO = Path(__file__).resolve().parents[2]


def test_round_trip_keeps_every_field_the_harness_reads(fx, tmp_path):
    data = load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)
    path = tmp_path / "labels.jsonl"
    path.write_text(render_label_index(data))
    back = load_label_index(path, split_file=fx.split_file, images_root=fx.root)
    assert back.fingerprint == data.fingerprint and back.split_file_sha256 == data.split_file_sha256
    want = [i for i in data.images if i.split in EVAL_SPLITS]
    assert len(back.images) == len(want)
    for a, b in zip(want, back.images):
        slim = tuple({k: s[k] for k in ("container", "text_bbox")} for s in a.slots)
        assert b.slots == slim and b.image_path == a.image_path
        for field in a.__dataclass_fields__:
            if field not in ("slots", "image_path"):
                assert getattr(a, field) == getattr(b, field), field


def test_refuses_a_different_split_file(fx, tmp_path):
    data = load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)
    path = tmp_path / "labels.jsonl"
    path.write_text(render_label_index(data))
    other = tmp_path / "split.json"
    other.write_text(fx.split_file.read_text() + " ")
    with pytest.raises(ValueError, match="split file"):
        load_label_index(path, split_file=other)


def test_committed_index_matches_the_committed_predictions():
    data = load_label_index(REPO / LABEL_INDEX, split_file=REPO / "configs/splits/v1.json")
    assert {s: len(data.split(s)) for s in EVAL_SPLITS} == {"val": 1350, "test_id": 1350, "test_ood": 1500}
    header = json.loads((REPO / "results/step-4/lean/resnet50/predictions-val.jsonl").open().readline())
    assert header["dataset_manifest_sha256"] == data.fingerprint
    assert header["split_file_sha256"] == data.split_file_sha256
