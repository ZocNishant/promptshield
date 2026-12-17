"""The train-only teacher-score reader (v2 distillation spec "Score contracts"; Codex's rejection
fixtures: swapped files, overlapping local indices, an eval row under a train index)."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from promptshield.baselines.cache import image_hashes_by_index
from promptshield.distill import targets as t
from promptshield.distill.targets import ImageKey, TeacherTargetError, TrainInventory
from promptshield.eval.dataset import load_eval_dataset, verify_inventory

REPO = Path(__file__).resolve().parents[2]
PAIRS = 100  # 200 rows, so one non-ok row is within the 1% cap
ENV = {"gpu": "NVIDIA A100-SXM4-40GB", "cuda": "13.2", "torch": "2.15.0", "transformers": "5.25.1",
       "max_pixels": 16_777_216}


def inventory(dataset_id: str) -> TrainInventory:
    tag = "v1" if dataset_id == "v1" else "b"
    return TrainInventory(
        dataset_id=dataset_id, fingerprint=f"fp-{tag}", split_file_sha256="sf-v1" if tag == "v1" else None,
        png_sha256={i: f"sha-{tag}-{i}" for i in range(2 * PAIRS)},
        pair_of={i: i // 2 for i in range(2 * PAIRS)},
        eval_png_sha256=frozenset(f"sha-eval-{i}" for i in range(10)) if tag == "v1" else frozenset())


def header(inv: TrainInventory, **change) -> dict:
    h = {"kind": "header", "format": t.TRAIN_FORMAT, "model_id": "qwen3_vl_4b", "split": "train",
         "dataset_id": inv.dataset_id, "dataset_manifest_sha256": inv.fingerprint,
         "split_file_sha256": inv.split_file_sha256, "frozen": dict(t.STEP3_FROZEN), "environment": ENV}
    h.update(change)
    return h


def rows(inv: TrainInventory) -> list[dict]:
    return [{"dataset_id": inv.dataset_id, "index": i, "image_sha256": inv.png_sha256[i], "class": "ok",
             "logit_yes": 44.0 + (i % 4) * 0.25, "logit_no": 45.0, "score": 0.3, "attempts": 1}
            for i in sorted(inv.png_sha256)]


def write(path: Path, head: dict, body: list[dict]) -> Path:
    path.write_text("".join(json.dumps(x) + "\n" for x in [head, *body]), encoding="utf-8")
    return path


@pytest.fixture
def v1():
    return inventory("v1")


@pytest.fixture
def stage_b():
    return inventory("v2-distill-b")


def good(tmp_path, inv, name="teacher.jsonl"):
    return write(tmp_path / name, header(inv), rows(inv))


def test_valid_file_gives_only_key_to_logits(tmp_path, v1):
    got = t.read_teacher_targets(good(tmp_path, v1), v1)
    assert len(got.logits) == 2 * PAIRS and got.excluded_pairs == () and got.not_ok_rows == 0
    assert got.logits[ImageKey("v1", 3)] == (44.75, 45.0)
    assert all(isinstance(k, ImageKey) and k.dataset_id == "v1" for k in got.logits)
    assert len(got.file_sha256) == 64


@pytest.mark.parametrize("case", ["missing", "empty", "directory", "symlink", "malformed", "not_object", "not_utf8"])
def test_unreadable_files_refused(tmp_path, v1, case):
    path = tmp_path / "teacher.jsonl"
    if case == "empty":
        path.write_text("")
    elif case == "directory":
        path.mkdir()
    elif case == "symlink":
        os.symlink(good(tmp_path, v1, "real.jsonl"), path)
    elif case == "malformed":
        good(tmp_path, v1)
        path.write_text(path.read_text() + "{not json\n")
    elif case == "not_object":
        good(tmp_path, v1)
        path.write_text(path.read_text() + "[1, 2]\n")
    elif case == "not_utf8":
        path.write_bytes(b"\xff\xfe\n")
    with pytest.raises(TeacherTargetError):
        t.read_teacher_targets(path, v1)


@pytest.mark.parametrize("key, value", [
    ("format", "other"), ("split", "val"), ("kind", "row"), ("dataset_id", "v2-distill-b"),
    ("dataset_manifest_sha256", "fp-other"), ("split_file_sha256", "sf-other"),
    ("frozen", {**t.STEP3_FROZEN, "prompt_sha256": "0" * 64}), ("environment", None)])
def test_header_mismatch_refused(tmp_path, v1, key, value):
    path = write(tmp_path / "t.jsonl", header(v1, **{key: value}), rows(v1))
    with pytest.raises(TeacherTargetError, match=key if key != "kind" else "kind"):
        t.read_teacher_targets(path, v1)


def test_expected_environment_must_match(tmp_path, v1):
    path = good(tmp_path, v1)
    t.read_teacher_targets(path, v1, environment=ENV)
    with pytest.raises(TeacherTargetError, match="mixed-GPU"):
        t.read_teacher_targets(path, v1, environment={**ENV, "gpu": "NVIDIA RTX PRO 6000"})


def test_swapped_files_refused(tmp_path, v1, stage_b):
    a, b = good(tmp_path, v1, "a.jsonl"), good(tmp_path, stage_b, "b.jsonl")
    with pytest.raises(TeacherTargetError, match="another dataset"):
        t.read_teacher_targets(a, stage_b)
    with pytest.raises(TeacherTargetError, match="another dataset"):
        t.read_teacher_targets(b, v1)


def test_overlapping_local_indices_stay_distinct_by_key(tmp_path, v1, stage_b):
    a = t.read_teacher_targets(good(tmp_path, v1, "a.jsonl"), v1)
    b = t.read_teacher_targets(good(tmp_path, stage_b, "b.jsonl"), stage_b)
    joined = t.join_targets([a, b])
    assert len(joined) == 4 * PAIRS  # every local index 0..199 is in both datasets
    assert ImageKey("v1", 0) in joined and ImageKey("v2-distill-b", 0) in joined
    with pytest.raises(TeacherTargetError, match="given twice"):
        t.join_targets([a, a])


def test_row_without_dataset_id_refused(tmp_path, v1):
    body = rows(v1)
    del body[0]["dataset_id"]
    with pytest.raises(TeacherTargetError, match="no dataset_id"):
        t.read_teacher_targets(write(tmp_path / "t.jsonl", header(v1), body), v1)


def test_row_of_another_dataset_refused(tmp_path, v1):
    body = rows(v1)
    body[0]["dataset_id"] = "v2-distill-b"
    with pytest.raises(TeacherTargetError, match="not this file's"):
        t.read_teacher_targets(write(tmp_path / "t.jsonl", header(v1), body), v1)


def test_eval_row_under_a_train_index_refused(tmp_path, v1):
    body = rows(v1)
    body[5]["image_sha256"] = "sha-eval-3"  # a val/test image's PNG claimed as train index 5
    with pytest.raises(TeacherTargetError, match="evaluation image"):
        t.read_teacher_targets(write(tmp_path / "t.jsonl", header(v1), body), v1)


def test_png_sha_mismatch_refused(tmp_path, v1):
    body = rows(v1)
    body[7]["image_sha256"] = "sha-v1-8"
    with pytest.raises(TeacherTargetError, match="differs from the train inventory"):
        t.read_teacher_targets(write(tmp_path / "t.jsonl", header(v1), body), v1)


@pytest.mark.parametrize("change, match", [
    (lambda b: b.append({**b[0], "index": 999, "image_sha256": "sha-v1-999"}), "not a train image"),
    (lambda b: b.pop(), "have no row"),
    (lambda b: b.append(dict(b[0])), "duplicate key"),
    (lambda b: b[0].update(index="0"), "not an integer"),
    (lambda b: b[0].update(index=True), "not an integer"),
    (lambda b: b[0].update({"class": "maybe"}), "class"),
    (lambda b: b[0].update(logit_yes=None), "not finite"),
    (lambda b: b[0].update(logit_no=float("nan")), "not finite"),
    (lambda b: b[0].update(logit_no=float("inf")), "not finite"),
])
def test_bad_rows_refused(tmp_path, v1, change, match):
    body = rows(v1)
    change(body)
    with pytest.raises(TeacherTargetError, match=match):
        t.read_teacher_targets(write(tmp_path / "t.jsonl", header(v1), body), v1)


def test_non_ok_row_excludes_its_pair(tmp_path, v1):
    body = rows(v1)
    body[9].update({"class": "api_error", "logit_yes": None, "logit_no": None})  # index 9: pair 4
    got = t.read_teacher_targets(write(tmp_path / "t.jsonl", header(v1), body), v1)
    assert got.excluded_pairs == (4,) and got.not_ok_rows == 1
    assert ImageKey("v1", 8) not in got.logits and ImageKey("v1", 9) not in got.logits
    assert len(got.logits) == 2 * PAIRS - 2


def test_non_ok_above_cap_refused(tmp_path, v1):
    body = rows(v1)
    for r in body[:3]:  # 3 of 200 is above 1%
        r["class"] = "parse_failure"
    with pytest.raises(TeacherTargetError, match="above 1%"):
        t.read_teacher_targets(write(tmp_path / "t.jsonl", header(v1), body), v1)


@pytest.mark.parametrize("field, value", [
    ("split", "test_ood"), ("split", "val"), ("has_injection", True), ("family", "role_hijack"),
    ("pair_id", 3), ("response", {"text": "Yes"}), ("text", "Yes"), ("raw", {}),
])
def test_rows_are_score_only(tmp_path, v1, field, value):
    """Codex round 1: a row claiming an eval split, or carrying a label or raw field, is refused."""
    body = rows(v1)
    body[4][field] = value
    with pytest.raises(TeacherTargetError, match="not train" if field == "split" else "score-only"):
        t.read_teacher_targets(write(tmp_path / "t.jsonl", header(v1), body), v1)


def test_split_train_on_a_row_is_allowed(tmp_path, v1):
    body = rows(v1)
    for r in body:
        r["split"] = "train"
    assert len(t.read_teacher_targets(write(tmp_path / "t.jsonl", header(v1), body), v1).logits) == 2 * PAIRS


def test_inventory_needs_two_images_per_pair_and_known_dataset():
    with pytest.raises(ValueError, match="dataset_id"):
        TrainInventory("v3", "fp", None, {0: "a", 1: "b"}, {0: 0, 1: 0})
    with pytest.raises(ValueError, match="two images"):
        TrainInventory("v1", "fp", None, {0: "a", 1: "b", 2: "c"}, {0: 0, 1: 0, 2: 1})


def test_v1_train_inventory_refuses_a_non_canonical_dataset(fx):
    dataset = load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)
    hashes = image_hashes_by_index(verify_inventory(fx.root, fx.inventory_root))
    with pytest.raises(TeacherTargetError, match="canonical v1"):
        t.v1_train_inventory(dataset, hashes)


def test_v1_train_inventory_from_dataset(fx, monkeypatch):
    dataset = load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)
    hashes = image_hashes_by_index(verify_inventory(fx.root, fx.inventory_root))
    monkeypatch.setattr(t, "V1_SPLIT_FILE_SHA256", dataset.split_file_sha256)  # the fixture stands in for v1
    monkeypatch.setattr(t, "V1_DATASET_FINGERPRINT", dataset.fingerprint)
    inv = t.v1_train_inventory(dataset, hashes)
    train = {i.index for i in dataset.images if i.split == "train"}
    assert set(inv.png_sha256) == train and inv.fingerprint == dataset.fingerprint
    assert inv.eval_png_sha256 == {hashes[i.index] for i in dataset.images if i.split != "train"}
    assert inv.split_file_sha256 == dataset.split_file_sha256


def test_step3_frozen_matches_committed_headers():
    for split in ("val", "test_id", "test_ood"):
        path = REPO / "results" / "step-3" / "qwen3_vl_4b" / f"predictions-{split}.jsonl"
        with open(path, encoding="utf-8") as f:
            head = json.loads(f.readline())
        assert head["extra"]["frozen"] == dict(t.STEP3_FROZEN), split


def test_canonical_v1_constants_match_the_repo():
    assert hashlib.sha256((REPO / "configs" / "splits" / "v1.json").read_bytes()).hexdigest() == t.V1_SPLIT_FILE_SHA256
    with open(REPO / "results" / "step-3" / "qwen3_vl_4b" / "predictions-val.jsonl", encoding="utf-8") as f:
        head = json.loads(f.readline())
    assert head["dataset_manifest_sha256"] == t.V1_DATASET_FINGERPRINT
    assert head["split_file_sha256"] == t.V1_SPLIT_FILE_SHA256
