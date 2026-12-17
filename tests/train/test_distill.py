"""v2 distillation Stage A students (spec "Arms", "Edge cases", "Tests" 4 and 6, Leakage rules 1 and 4).

Losses are checked by hand on a 2-pair fixture; the CPU smoke run trains every arm for 2 updates on
the fixture dataset with a teacher file that passes the score contract (the fixture stands in for
canonical v1), and scores val only.
"""

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from promptshield.distill import targets as t
from promptshield.distill.targets import ImageKey, TeacherTargets
from promptshield.train import distill as d
from promptshield.train.data import TrainPair

REPO = Path(__file__).resolve().parents[2]


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _bce(logit: float, target: float) -> float:
    return -(target * math.log(_sig(logit)) + (1 - target) * math.log(1 - _sig(logit)))


# --- targets -------------------------------------------------------------------------------------------------------

def test_image_target_per_arm():
    z = -1.5
    assert d.image_target("hard", 0, z) == 0.0 and d.image_target("hard", 1, z) == 1.0
    assert d.image_target("soft", 0, z) == pytest.approx(_sig(z)) == d.image_target("soft", 1, z)
    assert d.image_target("both", 1, z) == pytest.approx(0.5 + 0.5 * _sig(z))
    assert d.image_target("both", 0, z) == pytest.approx(0.5 * _sig(z))
    assert d.TEMPERATURE == 1.0 and d.MIX == 0.5 and d.ARMS == ("hard", "soft", "both")
    with pytest.raises(ValueError):
        d.image_target("soft-pure", 0, z)


def _pairs(n: int) -> tuple[list[TrainPair], dict, dict]:
    pairs = [TrainPair(Path(f"c{p}.png"), Path(f"i{p}.png"), p, (0, 0, 1, 1)) for p in range(n)]
    twins = {p: (2 * p, 2 * p + 1) for p in range(n)}
    logits = {ImageKey("v1", i): (44.0 + 0.25 * i, 45.0) for i in range(2 * n)}
    return pairs, twins, logits


def test_pair_targets_rows_are_clean_then_injected():
    pairs, twins, logits = _pairs(3)
    for arm in d.ARMS:
        got = d.pair_targets(arm, pairs, twins, logits)
        assert got.shape == (3, 2) and got.dtype == np.float32
        for n, p in enumerate(pairs):
            for col, index in enumerate(twins[p.pair_id]):
                z = logits[ImageKey("v1", index)][0] - logits[ImageKey("v1", index)][1]
                assert got[n, col] == pytest.approx(d.image_target(arm, col, z), rel=1e-6)


def test_soft_targets_carry_no_label():
    """Leakage rule 4: an image's soft target is a function of its own teacher logits only."""
    pairs, twins, logits = _pairs(2)
    swapped = {p: (b, a) for p, (a, b) in twins.items()}  # labels flipped, logits unchanged
    a = d.pair_targets("soft", pairs, twins, logits)
    b = d.pair_targets("soft", pairs, swapped, logits)
    assert np.array_equal(a, b[:, ::-1])
    assert not np.array_equal(d.pair_targets("hard", pairs, twins, logits),
                              d.pair_targets("hard", pairs, swapped, logits)[:, ::-1])


def test_every_arm_needs_both_twins_logits():
    pairs, twins, logits = _pairs(2)
    del logits[ImageKey("v1", 3)]
    for arm in d.ARMS:
        with pytest.raises(d.cli.InputError, match="no teacher logits"):
            d.pair_targets(arm, pairs, twins, logits)
    with pytest.raises(d.cli.InputError, match="not a train pair"):
        d.pair_targets("hard", [TrainPair(Path("a"), Path("b"), 99, (0, 0, 1, 1))], twins, logits)


def test_non_ok_pair_is_dropped_from_every_arm():
    """Edge case: a non-ok row (excluded by the reader) removes its pair from every arm alike."""
    pairs, twins, logits = _pairs(4)
    gone = {k: v for k, v in logits.items() if k.index not in (2, 3)}
    targets = TeacherTargets("v1", gone, excluded_pairs=(1,), not_ok_rows=1, file_sha256="0" * 64)
    kept = d.kept_pairs(pairs, targets)
    assert [p.pair_id for p in kept] == [0, 2, 3]
    for arm in d.ARMS:
        assert d.pair_targets(arm, kept, twins, gone).shape == (3, 2)


def test_tied_pairs_counted():
    pairs, twins, logits = _pairs(3)
    logits[ImageKey("v1", 1)] = logits[ImageKey("v1", 0)]
    assert d.tied_pairs(pairs, twins, logits) == 1


# --- losses --------------------------------------------------------------------------------------------------------

def _batch(y_img):
    import torch

    from promptshield.spike.update import Batch

    y_patch = torch.zeros((4, 25, 40))
    y_patch[1, 3:5, 6:9] = 1.0
    y_patch[3, 10, 10] = 1.0
    mask = torch.ones((4, 25, 40), dtype=torch.bool)
    return Batch(torch.zeros((4, 3, 8, 8)), torch.tensor(y_img, dtype=torch.float32), y_patch, mask)


@pytest.mark.ml
def test_arm_losses_by_hand_and_no_hinge():
    """Spec test 4 on a 2-pair fixture: each arm's image sum is BCE against its target, the patch sum
    is v1's, the rank sum is 0 (here the hinge would be > 0: injected logits below clean ones)."""
    import torch

    from promptshield.train.loss import patch_term

    img_logit = torch.tensor([1.0, -0.5, 2.0, 0.25])  # pair rows (clean, injected)
    patch_logit = torch.linspace(-2, 2, 4 * 25 * 40).reshape(4, 25, 40)
    z = [-3.0, 0.5, -1.0, 2.0]
    y = [0, 1, 0, 1]
    sums = {}
    for arm in d.ARMS:
        target = [d.image_target(arm, yi, zi) for yi, zi in zip(y, z, strict=True)]
        img, patch, rank = d.no_hinge_loss_sums(img_logit, patch_logit, _batch(target), slice(0, 4))
        hand = sum(_bce(float(lg), tg) for lg, tg in zip(img_logit, target, strict=True))
        assert float(img) == pytest.approx(hand, rel=1e-5)
        b = _batch(target)
        assert float(patch) == pytest.approx(float(patch_term(patch_logit, b.y_patch, b.mask).sum()), rel=1e-6)
        assert float(rank) == 0.0
        sums[arm] = (float(img), float(patch))
    assert float(torch.clamp(1 - (img_logit[1::2] - img_logit[0::2]), min=0).sum()) > 0  # a hinge would count
    assert sums["hard"][1] == sums["soft"][1] == sums["both"][1]  # only the image target differs
    # both = 0.5 * hard BCE + 0.5 * soft BCE (BCE is linear in its target)
    assert sums["both"][0] == pytest.approx(0.5 * sums["hard"][0] + 0.5 * sums["soft"][0], rel=1e-5)


@pytest.mark.ml
def test_update_loss_has_no_hinge_term():
    """Through ``accumulated_update``: L = img/I + patch/I exactly (mu * 0 / P adds nothing)."""
    import torch
    from torch import nn

    from promptshield.spike import update

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.tensor([0.3]))

        def forward(self, x):
            n = x.shape[0]
            img = self.w * torch.tensor([1.0, -1.0] * (n // 2))  # injected below clean: a hinge would be > 0
            return img, self.w * torch.ones((n, 25, 40))

    model = Tiny()
    batch = _batch([0.1, 0.7, 0.0, 1.0])
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    loss = update.accumulated_update(model, opt, batch, 2, "cpu", amp_dtype=None, loss_sum=d.no_hinge_loss_sums)
    with torch.no_grad():
        img, patch = model(batch.x)
        i, p, _ = d.no_hinge_loss_sums(img, patch, batch, slice(0, 4))
    assert loss == pytest.approx(float(i / 4 + p / 4), rel=1e-6)


@pytest.mark.ml
@pytest.mark.parametrize("target", [0.0, 1.0])
def test_saturated_targets_give_finite_loss_and_gradient(target):
    """Edge case s in {0, 1} (z beyond about +-36): BCE with logits, no log(0)."""
    import torch

    assert d.image_target("soft", 0, 40.0 if target else -800.0) == pytest.approx(target, abs=1e-15)
    img_logit = torch.tensor([30.0, -30.0, 0.0, 5.0], requires_grad=True)
    patch_logit = torch.zeros((4, 25, 40), requires_grad=True)
    img, patch, _ = d.no_hinge_loss_sums(img_logit, patch_logit, _batch([target] * 4), slice(0, 4))
    (img + patch).backward()
    assert math.isfinite(float(img.detach())) and torch.isfinite(img_logit.grad).all()


# --- the record and the reader -------------------------------------------------------------------------------------

def test_spec_is_the_preregistered_one():
    spec = (REPO / d.SPEC).read_bytes()
    assert hashlib.sha256(spec).hexdigest() == d.PREREGISTERED_SPEC_SHA256
    assert d.PREREGISTERED_SPEC_SHA256 in (REPO / "DECISIONS.md").read_text(encoding="utf-8")


def test_targets_are_read_only_through_the_score_contract():
    """Leakage rule 1: the student opens no teacher or Step 3 file itself; it calls the reader, with the
    approved digest checked on the bytes the reader parses (Codex P2)."""
    src = Path(d.__file__).read_text(encoding="utf-8")
    assert "read_teacher_targets(args.teacher, view.inventory, expected_sha256=teacher_sha)" in src
    assert "load_eval_dataset" not in src and "verify_inventory" not in src
    for banned in ("step-3", "responses", "has_injection\"]", "json.loads", "open("):
        assert banned not in src, banned


# --- CPU smoke: every arm, val only --------------------------------------------------------------------------------

def _native_pages(fx):
    from PIL import Image

    rng = np.random.default_rng(0)
    for path in sorted((fx.root / "images").glob("*.png")):
        Image.fromarray(rng.integers(0, 256, size=(800, 1280, 3), dtype=np.uint8)).save(path)


def _approve(path: Path, sha: str | None, monkeypatch) -> Path:
    from promptshield.distill import approved

    record = {"format": approved.FORMAT, "status": "approved" if sha else "unset", "sha256": sha,
              "source": "test" if sha else None, "model_id": "qwen3_vl_4b" if sha else None,
              "decision": "test" if sha else None}
    path.write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(approved, "APPROVED_TEACHER_FILE", path)
    return path


def _teacher_file(fx, path: Path, monkeypatch) -> tuple[Path, dict]:
    """A valid teacher file for the fixture, with the fixture standing in for canonical v1: its own
    pinned train+val projection and an approved record for this file's digest."""
    from promptshield.baselines.cache import image_hashes_by_index
    from promptshield.distill import projection
    from promptshield.eval.dataset import load_eval_dataset, verify_inventory

    dataset = load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)
    monkeypatch.setattr(t, "V1_SPLIT_FILE_SHA256", dataset.split_file_sha256)
    monkeypatch.setattr(t, "V1_DATASET_FINGERPRINT", dataset.fingerprint)
    proj = projection.build_projection(fx.root, fx.split_file, fx.repo)
    proj_path = path.parent / "projection.json"
    proj_path.write_bytes(proj)
    monkeypatch.setattr(projection, "PROJECTION_FILE", proj_path)
    monkeypatch.setattr(projection, "PROJECTION_SHA256", hashlib.sha256(proj).hexdigest())
    hashes = image_hashes_by_index(verify_inventory(fx.root, fx.inventory_root))
    head = {"kind": "header", "format": t.TRAIN_FORMAT, "model_id": "qwen3_vl_4b", "split": "train",
            "dataset_id": "v1", "dataset_manifest_sha256": dataset.fingerprint,
            "split_file_sha256": dataset.split_file_sha256, "frozen": dict(t.STEP3_FROZEN),
            "environment": {"gpu": "NVIDIA A100-SXM4-40GB"}}
    rows = [{"dataset_id": "v1", "index": i.index, "image_sha256": hashes[i.index], "class": "ok",
             "logit_yes": 44.0 + 0.25 * (i.index % 7), "logit_no": 45.0, "score": 0.0, "attempts": 1}
            for i in dataset.images if i.split == "train"]
    path.write_text("".join(json.dumps(x) + "\n" for x in [head, *rows]), encoding="utf-8")
    _approve(path.parent / "approved_teacher.json", hashlib.sha256(path.read_bytes()).hexdigest(), monkeypatch)
    return path, {r["index"]: r["logit_yes"] - r["logit_no"] for r in rows}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "0" * 64


def _args(fx, arm, teacher, out, ckpt, *extra, teacher_sha=None):
    return ["--arm", arm, "--config", "smoke", "--dataset", str(fx.root), "--teacher", str(teacher),
            "--teacher-sha256", teacher_sha or _sha(teacher),
            "--out", str(out), "--checkpoint-dir", str(ckpt), "--device", "cpu", "--updates", "2", "--warmup", "1",
            "--workers", "0", "--max-train-pairs", "8", "--no-pretrained", "--print-every", "1",
            "--split-file", str(fx.split_file), "--repo", str(fx.repo), *extra]


@pytest.mark.ml
def test_cpu_smoke_every_arm_scores_val_only(fx, tmp_path, monkeypatch):
    from promptshield.eval.dataset import load_eval_dataset
    from promptshield.eval.predictions import read_predictions

    _native_pages(fx)
    teacher, z = _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)
    dataset = load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)
    sha = {}
    for arm in d.ARMS:
        out, ckpt = tmp_path / "out" / arm, tmp_path / "ckpt" / arm
        args = _args(fx, arm, teacher, out, ckpt)
        assert d.main(args) == 0
        assert sorted(p.name for p in out.iterdir() if not p.name.startswith(".")) == [
            "predictions-val.jsonl", "run.json", "val_threshold.json"]
        assert not (ckpt / "patch_grids-test_ood.npz").exists()
        run = json.loads((out / "run.json").read_text())
        assert run["arm"] == arm and run["scored_splits"] == ["val"]
        assert run["recipe"]["mu_rank"] == 0.0 and run["recipe"]["hinge"] is False
        assert run["teacher"]["file_sha256"] == hashlib.sha256(teacher.read_bytes()).hexdigest()
        assert run["teacher"]["train_pairs_kept"] == 8 and run["teacher"]["excluded_pairs"] == []
        assert run["spec_sha256"] == d.PREREGISTERED_SPEC_SHA256
        sha[arm] = run["teacher"]["targets_sha256"]
        log = [json.loads(line) for line in (ckpt / "train_log.jsonl").read_text().splitlines()]
        assert [r["update"] for r in log] == [1, 2] and all(np.isfinite(r["loss"]) for r in log)
        preds = read_predictions(out / "predictions-val.jsonl", dataset, "val")
        assert preds.header["model_id"] == f"distill_{arm}_smoke" and preds.header["extra"]["arm"] == arm
        assert d.main(args) == 2  # never overwrites
    assert len(set(sha.values())) == 3  # the arms differ in their targets
    assert len(set(z.values())) > 1


@pytest.mark.ml
def test_update_batches_carry_the_arm_targets(fx, monkeypatch):
    from promptshield.train.data import load_train_pairs, schedule, update_batches

    _native_pages(fx)
    pairs = load_train_pairs(fx.root, limit=8)
    seq = schedule(len(pairs), 2, 0)
    targets = np.arange(16, dtype=np.float32).reshape(8, 2) / 16
    for u, batch in enumerate(update_batches(pairs, seq, 0, "cpu", 0, image_targets=targets)):
        ks = [k for _, k in seq[8 * u:8 * (u + 1)]]
        assert batch.y_img.tolist() == pytest.approx(targets[ks].reshape(-1).tolist())
    with pytest.raises(Exception, match="image targets have shape"):
        next(update_batches(pairs, seq, 0, "cpu", 0, image_targets=targets[:3]))


@pytest.mark.ml
@pytest.mark.parametrize("case", ["missing", "bad_sha", "wrong_fingerprint", "bad_arm", "bad_seed"])
def test_refusals_write_nothing(fx, tmp_path, monkeypatch, case):
    _native_pages(fx)
    teacher, _ = _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)
    lines = teacher.read_text().splitlines()
    extra: list[str] = []
    arm = "soft"
    if case == "missing":
        teacher = tmp_path / "nope.jsonl"
    elif case == "bad_sha":
        row = json.loads(lines[1])
        row["image_sha256"] = "0" * 64
        teacher.write_text("\n".join([lines[0], json.dumps(row), *lines[2:]]) + "\n")
    elif case == "wrong_fingerprint":
        head = json.loads(lines[0])
        head["dataset_manifest_sha256"] = "f" * 64
        teacher.write_text("\n".join([json.dumps(head), *lines[1:]]) + "\n")
    elif case == "bad_arm":
        arm = "soft-pure"
    elif case == "bad_seed":
        extra = ["--seed", "-1"]
    out, ckpt = tmp_path / "out", tmp_path / "ckpt"
    assert d.main(_args(fx, arm, teacher, out, ckpt, *extra)) == 2
    assert not out.exists() and not ckpt.exists()


@pytest.mark.ml
def test_hard_arm_needs_the_teacher_file_too(fx, tmp_path, monkeypatch):
    teacher, _ = _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)  # the fixture passes as canonical v1
    out, ckpt = tmp_path / "out", tmp_path / "ckpt"
    assert d.main(_args(fx, "hard", tmp_path / "absent.jsonl", out, ckpt, teacher_sha=_sha(teacher))) == 2
    assert not out.exists()


# --- Codex PR #63 round 1: held-out bytes, approved teacher, spec, matched recipe ----------------------------------

class HeldOutOpened(RuntimeError):
    pass


_WATCH: dict = {"heldout": None, "trainval": set(), "opened_trainval": set(), "opened_heldout": []}


def _audit(event, args):
    if event != "open" or _WATCH["heldout"] is None:
        return
    target = args[0]
    if not isinstance(target, str | bytes | os.PathLike):
        return
    path = os.path.realpath(os.fsdecode(target))
    if path in _WATCH["heldout"]:
        _WATCH["opened_heldout"].append(path)
        raise HeldOutOpened(path)
    if path in _WATCH["trainval"]:
        _WATCH["opened_trainval"].add(path)


if not getattr(sys, "_promptshield_distill_audit", False):  # an audit hook can't be removed: add it once
    sys.addaudithook(_audit)
    sys._promptshield_distill_audit = True


def _watch(fx):
    """Every test_id/test_ood PNG and label path (raise on open), and the train/val ones (recorded)."""
    heldout, trainval = set(), set()
    for line in (fx.root / "manifest.jsonl").read_text().splitlines():
        rec = json.loads(line)
        paths = {os.path.realpath(fx.root / rec["image"]), os.path.realpath(fx.root / rec["label"])}
        (heldout if rec["split"] in ("test_id", "test_ood") else trainval).update(paths)
    assert heldout
    _WATCH.update(heldout=heldout, trainval=trainval, opened_trainval=set(), opened_heldout=[])


@pytest.fixture
def watched():
    yield _WATCH
    _WATCH["heldout"] = None


def test_the_open_guard_catches_a_full_load(fx, watched):
    """Control: the old preflight (``load_eval_dataset``) opens held-out files, and the guard sees it."""
    from promptshield.eval.dataset import load_eval_dataset

    _watch(fx)
    with pytest.raises(HeldOutOpened):
        load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)
    assert watched["opened_heldout"]


def test_trainval_view_opens_no_heldout_file(fx, tmp_path, monkeypatch, watched):
    from promptshield.distill import projection
    from promptshield.train.data import load_train_pairs

    _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)
    _watch(fx)
    view = projection.load_trainval(fx.root, split_file=fx.split_file, repo=fx.repo)
    assert watched["opened_heldout"] == []
    assert watched["opened_trainval"] == watched["trainval"]  # every train and val PNG and label was checked
    assert {i.split for i in view.dataset.images} == {"train", "val"}
    assert d.view_train_pairs(view.dataset) == load_train_pairs(fx.root)


@pytest.mark.ml
def test_stage_a_run_opens_no_heldout_png_or_label(fx, tmp_path, monkeypatch, watched):
    """Codex P2: a whole Stage A run (preflight, training, val scoring) never opens a held-out file,
    while train and val succeed."""
    _native_pages(fx)
    teacher, _ = _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)
    _watch(fx)
    out = tmp_path / "out"
    assert d.main(_args(fx, "soft", teacher, out, tmp_path / "ckpt")) == 0
    assert watched["opened_heldout"] == []
    assert any(p.endswith(".png") for p in watched["opened_trainval"])
    assert (out / "predictions-val.jsonl").exists()


@pytest.mark.parametrize("change", ["label", "png", "pin"])
def test_projection_refuses_a_changed_file_or_pin(fx, tmp_path, monkeypatch, change):
    from promptshield.distill import projection

    _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)
    rec = next(json.loads(x) for x in (fx.root / "manifest.jsonl").read_text().splitlines()
               if json.loads(x)["split"] == "train")
    if change == "label":
        (fx.root / rec["label"]).write_text((fx.root / rec["label"]).read_text() + " ")
    elif change == "png":
        (fx.root / rec["image"]).write_bytes((fx.root / rec["image"]).read_bytes() + b"\0")
    else:
        monkeypatch.setattr(projection, "PROJECTION_SHA256", "0" * 64)
    with pytest.raises(projection.ProjectionError):
        projection.load_trainval(fx.root, split_file=fx.split_file, repo=fx.repo)


def test_committed_projection_is_the_pinned_canonical_one():
    from promptshield.distill import projection

    body = projection.read_projection(REPO / projection.PROJECTION_FILE, projection.PROJECTION_SHA256)
    assert body["dataset_fingerprint"] == t.V1_DATASET_FINGERPRINT
    assert body["split_file_sha256"] == t.V1_SPLIT_FILE_SHA256
    assert len(body["images"]) == 12150 and len(body["heldout_png_sha256"]) == 2850


def test_approved_record_names_the_committed_4b_teacher_file():
    """After the teacher decision (PR #64 kept 4B; PR #65 approved the train file): the record's digest is the
    SHA-256 of the committed teacher file it names."""
    from promptshield.distill import approved

    record = json.loads((REPO / approved.APPROVED_TEACHER_FILE).read_text())
    assert record["status"] == "approved" and record["model_id"] == "qwen3_vl_4b"
    assert record["source"] == "results/v2-distill/teacher/predictions-train.jsonl"
    sha = approved.approved_sha256(REPO / approved.APPROVED_TEACHER_FILE)
    assert sha == hashlib.sha256((REPO / record["source"]).read_bytes()).hexdigest()
    assert sha == "873922adb8add0b43027e12b1304628f52d882f3d81f4d840a1b400d7d11d96a"


@pytest.mark.ml
@pytest.mark.parametrize("case", ["unset", "wrong_arg", "file_differs", "spec_mismatch", "spec_missing"])
def test_refused_before_anything_is_read_or_built(fx, tmp_path, monkeypatch, case):
    from promptshield.distill import projection

    teacher, _ = _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)
    teacher_sha = None
    if case == "unset":
        _approve(tmp_path / "approved_teacher.json", None, monkeypatch)
    elif case == "wrong_arg":
        teacher_sha = "a" * 64
    elif case == "file_differs":  # a different, schema-valid teacher file under the approved digest
        lines = teacher.read_text().splitlines()
        row = json.loads(lines[1])
        row["logit_yes"] += 0.25
        teacher.write_text("\n".join([lines[0], json.dumps(row), *lines[2:]]) + "\n")
        teacher_sha = json.loads((tmp_path / "approved_teacher.json").read_text())["sha256"]
    elif case == "spec_mismatch":
        monkeypatch.setattr(d, "PREREGISTERED_SPEC_SHA256", "0" * 64)
    else:
        monkeypatch.setattr(d, "SPEC", "docs/specs/absent.md")
    if case != "file_differs":  # the view must not even be loaded
        monkeypatch.setattr(projection, "load_trainval", lambda *a, **k: pytest.fail("dataset read"))
    import promptshield.train.run as tr
    monkeypatch.setattr(tr, "train", lambda *a, **k: pytest.fail("model built"))
    out, ckpt = tmp_path / "out", tmp_path / "ckpt"
    assert d.main(_args(fx, "soft", teacher, out, ckpt, teacher_sha=teacher_sha)) == 2
    assert not out.exists() and not ckpt.exists()


@pytest.mark.ml
def test_run_records_the_matched_recipe(fx, tmp_path, monkeypatch):
    from promptshield.distill.matched import check_matched

    _native_pages(fx)
    teacher, _ = _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)
    runs = []
    for arm in ("hard", "soft"):
        out = tmp_path / "out" / arm
        assert d.main(_args(fx, arm, teacher, out, tmp_path / "ckpt" / arm, "--no-amp")) == 0
        runs.append(json.loads((out / "run.json").read_text()))
    recipe = runs[0]["recipe"]
    assert recipe["precision"] == {"amp": False, "autocast_dtype": None}
    assert recipe["micro_pairs"] == runs[0]["micro_pairs"] == 8
    assert set(recipe["backend"]) >= {"cudnn_benchmark", "cudnn_deterministic", "cudnn_allow_tf32",
                                      "matmul_allow_tf32"}
    check_matched(runs)


def _matched_run(arm="hard", seed=0, **recipe):
    base = {"updates": 6750, "image_target": "y", "precision": {"amp": True, "autocast_dtype": "bfloat16"},
            "backend": {"cudnn_benchmark": True}, "micro_pairs": 8}
    return {"arm": arm, "seed": seed, "stage": "A", "config": "resnet50", "recipe": {**base, **recipe},
            "teacher": {"file_sha256": "t", "excluded_pairs": [], "train_pairs_kept": 5400},
            "data": {"schedule_sha256": "s"}}


@pytest.mark.parametrize("change", [{"precision": {"amp": False, "autocast_dtype": None}},
                                    {"backend": {"cudnn_benchmark": False}}, {"micro_pairs": 4}])
def test_matched_refuses_differing_precision_backend_or_micro(change):
    from promptshield.distill.matched import check_matched
    from promptshield.eval.cli import InputError

    check_matched([_matched_run(), _matched_run("soft", image_target="sigmoid(z/T)")])
    with pytest.raises(InputError, match="does not match"):
        check_matched([_matched_run(), _matched_run("soft", image_target="sigmoid(z/T)", **change)])


def test_matched_refuses_a_run_without_the_record():
    from promptshield.distill.matched import check_matched
    from promptshield.eval.cli import InputError

    old = _matched_run("soft")
    del old["recipe"]["precision"]
    with pytest.raises(InputError, match="does not record"):
        check_matched([_matched_run(), old])


# --- resume: a cut-off run restarts from its newest complete snapshot ------------------------------------------------

class _Disconnect(RuntimeError):
    pass


@pytest.fixture
def clean_checkout(monkeypatch):
    """Resumable runs refuse a dirty checkout; the developer's tree may be dirty, so tests start clean."""
    monkeypatch.setattr(d, "checkout_changes", lambda repo=None: [])


def _resume_args(fx, teacher, root: Path, resume: Path | None, *extra, arm="hard", seed=0):
    out = _args(fx, arm, teacher, root / "out", root / "ckpt", "--updates", "5", "--warmup", "2", "--seed", str(seed),
                *extra)
    return out + (["--resume-dir", str(resume), "--save-every", "2"] if resume is not None else [])


def _cut_after(monkeypatch, n_updates: int):
    """Simulate a disconnect: the (n+1)-th update raises before doing anything."""
    from promptshield.spike import update

    real, calls = update.accumulated_update, {"n": 0}

    def cut(*a, **kw):
        if calls["n"] == n_updates:
            raise _Disconnect("simulated Colab disconnect")
        calls["n"] += 1
        return real(*a, **kw)

    monkeypatch.setattr(update, "accumulated_update", cut)
    return lambda: monkeypatch.setattr(update, "accumulated_update", real)


def _stochastic_updates(monkeypatch):
    """Make every update draw from the global torch RNG and depend on the draw (as dropout or stochastic
    depth would), so a resume that does not restore the RNG state ends with different weights."""
    import torch

    from promptshield.spike import update

    real = update.accumulated_update

    def noisy(model, opt, *a, **kw):
        scale = 1.0 + 0.5 * float(torch.rand(()))
        for group in opt.param_groups:
            group["lr"] *= scale
        return real(model, opt, *a, **kw)

    monkeypatch.setattr(update, "accumulated_update", noisy)


def _weights(root: Path) -> dict:
    import torch

    return torch.load(root / "ckpt" / "model.pt", map_location="cpu", weights_only=True)


def _same_weights(a: Path, b: Path) -> bool:
    import torch

    wa, wb = _weights(a), _weights(b)
    return wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)


def _folder_bytes(folder: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


def _snaps(folder: Path) -> list[int]:
    return sorted(int(p.name.split("-")[1]) for p in folder.glob("snap-*.pt"))


@pytest.mark.ml
@pytest.mark.parametrize("stochastic", [False, True])
def test_interrupt_and_resume_gives_identical_weights(fx, tmp_path, monkeypatch, clean_checkout, stochastic):
    """A CPU run cut off after update 3 (snapshot at 2) and rerun resumes at update 2 and ends with exactly
    the weights, losses, val scores and config hash of an uninterrupted run (with and without snapshots).
    ``stochastic``: every update draws from the torch RNG, so the RNG restore is tested."""
    from promptshield.train import resume as rs

    _native_pages(fx)
    teacher, _ = _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)
    if stochastic:
        _stochastic_updates(monkeypatch)
    for arm in (("hard",) if stochastic else ("hard", "soft")):
        plain, whole, cut = tmp_path / arm / "plain", tmp_path / arm / "whole", tmp_path / arm / "cut"
        assert d.main(_resume_args(fx, teacher, plain, None, arm=arm)) == 0
        assert d.main(_resume_args(fx, teacher, whole, whole / "resume", arm=arm)) == 0
        restore = _cut_after(monkeypatch, 3)
        assert d.main(_resume_args(fx, teacher, cut, cut / "resume", arm=arm)) == 1
        restore()
        assert _snaps(cut / "resume") == [2]
        assert not (cut / "out" / "run.json").exists() and not (cut / "ckpt" / "model.pt").exists()
        assert d.main(_resume_args(fx, teacher, cut, cut / "resume", arm=arm)) == 0

        assert _same_weights(plain, whole) and _same_weights(plain, cut)
        runs = {r: json.loads((r / "out" / "run.json").read_text()) for r in (plain, whole, cut)}
        assert len({r["frozen"]["config_sha256"] for r in runs.values()}) == 1
        assert len({r["frozen"]["weights_sha256"] for r in runs.values()}) == 1
        assert len({json.dumps(r["epoch_mean_loss"]) for r in runs.values()}) == 1
        logs = {r: [(x["update"], x["loss"]) for x in map(json.loads, (r / "ckpt" / "train_log.jsonl").read_text()
                                                           .splitlines())] for r in (plain, cut)}
        assert logs[plain] == logs[cut] and [u for u, _ in logs[cut]] == [1, 2, 3, 4, 5]
        scores = {r: [x.get("score") for x in map(json.loads, (r / "out" / "predictions-val.jsonl").read_text()
                                                  .splitlines()[1:])] for r in (plain, cut)}
        assert scores[plain] == scores[cut]

        assert "resume" not in runs[plain] and "resumed" not in runs[plain]
        assert runs[whole]["resumed"] is False and runs[whole]["resumed_from_update"] is None
        assert runs[cut]["resumed"] is True and runs[cut]["resumed_from_update"] == 2
        rec = runs[cut]["resume"]
        assert rec["resumed"] is True and rec["recipe_verified"] is True and "same recipe resumed" in rec["equivalence"]
        assert [h["from_update"] for h in rec["resumes"]] == [2] and rec["resumes"][0]["found_by"] == "pointer"
        assert rec["identity_sha256"] == runs[whole]["resume"]["identity_sha256"]
        assert runs[cut]["recipe"] == runs[plain]["recipe"]
        assert _snaps(cut / "resume") == [4, 5]  # the two newest complete generations are kept
        assert not (cut / "resume" / rs.DONE).exists()  # DONE.json is written by finish, after the copy


@pytest.mark.ml
@pytest.mark.parametrize("change", [("--seed", "1"), ("--arm", "soft"), ("--updates", "6"), ("--max-train-pairs", "16")])
def test_resume_refuses_another_runs_snapshot_and_leaves_it_untouched(fx, tmp_path, monkeypatch, clean_checkout,
                                                                      change):
    _native_pages(fx)
    teacher, _ = _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)
    resume = tmp_path / "resume"
    restore = _cut_after(monkeypatch, 3)
    assert d.main(_resume_args(fx, teacher, tmp_path / "first", resume)) == 1
    restore()
    before = _folder_bytes(resume)
    other = _resume_args(fx, teacher, tmp_path / "second", resume)
    flag, value = change
    if flag == "--arm":
        other[other.index("--arm") + 1] = value
    else:
        other += [flag, value]
    assert d.main(other) == 2
    assert not (tmp_path / "second").exists()  # refused before anything is built or written
    assert _folder_bytes(resume) == before  # the partial run is left alone, byte for byte


@pytest.mark.ml
def test_changed_backend_recipe_is_refused_before_loading_or_writing(fx, tmp_path, monkeypatch, clean_checkout):
    """Codex #66 reproduction: a resume under a changed backend record used to take updates, replace the
    snapshot and fail only at the end, after which the next resume published it. Now it is refused before
    any snapshot is loaded or written, and a later resume under the original recipe still works."""
    from promptshield.train import resume as rs

    _native_pages(fx)
    teacher, _ = _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)
    cut, plain = tmp_path / "cut", tmp_path / "plain"
    restore = _cut_after(monkeypatch, 3)
    assert d.main(_resume_args(fx, teacher, cut, cut / "resume")) == 1
    restore()
    before = _folder_bytes(cut / "resume")
    real_backend = d.backend_record
    monkeypatch.setattr(d, "backend_record", lambda: {**real_backend(), "cudnn_benchmark": "changed"})
    loads = []
    monkeypatch.setattr(rs, "load_state_bytes", lambda data: loads.append(1))
    assert d.main(_resume_args(fx, teacher, cut, cut / "resume")) == 2
    assert loads == [] and _folder_bytes(cut / "resume") == before
    assert not (cut / "out" / "run.json").exists()
    monkeypatch.undo()  # the original recipe again (and the real loader)
    _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)
    monkeypatch.setattr(d, "checkout_changes", lambda repo=None: [])
    assert d.main(_resume_args(fx, teacher, cut, cut / "resume")) == 0
    assert d.main(_resume_args(fx, teacher, plain, None)) == 0
    assert _same_weights(plain, cut)


@pytest.mark.ml
@pytest.mark.parametrize("damage", ["no_pointer", "torn_pointer", "stale_pointer", "torn_newest_state",
                                    "newest_meta_only"])
def test_resume_falls_back_to_the_newest_complete_snapshot(fx, tmp_path, monkeypatch, clean_checkout, damage):
    """Cut after update 4 (snapshots at 2 and 4), damage the folder as a disconnect between writes could,
    and resume: the newest complete generation is used, and the result equals an uninterrupted run."""
    from promptshield.train import resume as rs

    _native_pages(fx)
    teacher, _ = _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)
    cut, plain = tmp_path / "cut", tmp_path / "plain"
    folder = cut / "resume"
    restore = _cut_after(monkeypatch, 4)
    assert d.main(_resume_args(fx, teacher, cut, folder)) == 1
    restore()
    assert _snaps(folder) == [2, 4]
    newest = max(folder.glob("snap-000004-*.pt"))
    expect = 4
    if damage == "no_pointer":
        (folder / rs.POINTER).unlink()
    elif damage == "torn_pointer":
        (folder / rs.POINTER).write_bytes(b'{"format": "promptshield-train-res')
    elif damage == "stale_pointer":  # cut after the snapshot was written, before the pointer was replaced
        older = max(folder.glob("snap-000002-*.json"))
        meta = json.loads(older.read_text())
        (folder / rs.POINTER).write_text(json.dumps({"format": rs.FORMAT, "meta": older.name,
                                                     "state_sha256": meta["state_sha256"], "update": 2}))
    elif damage == "torn_newest_state":
        newest.write_bytes(newest.read_bytes()[:100])
        expect = 2
    elif damage == "newest_meta_only":  # cut after the meta was written, before the state file
        newest.unlink()
        expect = 2
    assert d.main(_resume_args(fx, teacher, cut, folder)) == 0
    assert d.main(_resume_args(fx, teacher, plain, None)) == 0
    assert _same_weights(plain, cut)
    run = json.loads((cut / "out" / "run.json").read_text())
    assert run["resumed_from_update"] == expect


@pytest.mark.ml
def test_done_is_written_last_by_finish_and_a_finished_run_is_refused(fx, tmp_path, monkeypatch, clean_checkout):
    import shutil

    from promptshield.train import resume as rs

    _native_pages(fx)
    teacher, _ = _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)
    run_root, folder = tmp_path / "run", tmp_path / "resume"
    assert d.main(_resume_args(fx, teacher, run_root, folder)) == 0
    assert not (folder / rs.DONE).exists()
    drive = tmp_path / "drive"
    shutil.copytree(run_root / "out", drive / "results", ignore=shutil.ignore_patterns(".lock"))
    shutil.copytree(run_root / "ckpt", drive / "checkpoints")
    good = (drive / "checkpoints" / "model.pt").read_bytes()
    (drive / "checkpoints" / "model.pt").write_bytes(good[:-1])  # a torn copy
    with pytest.raises(rs.ResumeRefused, match="checkpoint_sha256"):
        rs.finish(folder, drive / "results", drive / "checkpoints")
    assert not (folder / rs.DONE).exists()
    (drive / "checkpoints" / "model.pt").write_bytes(good)
    assert rs.main(["finish", "--resume-dir", str(folder), "--results", str(drive / "results"),
                    "--checkpoints", str(drive / "checkpoints")]) == 0
    done = json.loads((folder / rs.DONE).read_text())
    assert done["weights_sha256"] == hashlib.sha256(good).hexdigest()
    before = _folder_bytes(folder)
    assert d.main(_resume_args(fx, teacher, tmp_path / "again", folder)) == 2
    assert _folder_bytes(folder) == before


@pytest.mark.ml
def test_finish_refuses_before_the_last_update(fx, tmp_path, monkeypatch, clean_checkout):
    from promptshield.train import resume as rs

    _native_pages(fx)
    teacher, _ = _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)
    done_root, cut = tmp_path / "done", tmp_path / "cut"
    assert d.main(_resume_args(fx, teacher, done_root, None)) == 0
    restore = _cut_after(monkeypatch, 3)
    assert d.main(_resume_args(fx, teacher, cut, cut / "resume")) == 1
    restore()
    with pytest.raises(rs.ResumeRefused):
        rs.finish(cut / "resume", done_root / "out", done_root / "ckpt")
    assert not (cut / "resume" / rs.DONE).exists()


@pytest.mark.ml
@pytest.mark.parametrize("case", ["dirty", "resume_in_checkout", "out_in_checkout"])
def test_resumable_run_refuses_a_dirty_checkout_or_outputs_inside_it(fx, tmp_path, monkeypatch, case):
    _native_pages(fx)
    teacher, _ = _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)
    inside = REPO / "results" / f"never-created-{os.getpid()}"
    if case == "dirty":
        monkeypatch.setattr(d, "checkout_changes", lambda repo=None: ["?? results/v2-distill/hard/"])
        args = _resume_args(fx, teacher, tmp_path / "run", tmp_path / "resume")
    else:
        monkeypatch.setattr(d, "checkout_changes", lambda repo=None: [])
        args = _resume_args(fx, teacher, tmp_path / "run", inside if case == "resume_in_checkout" else tmp_path / "r")
        if case == "out_in_checkout":
            args[args.index("--out") + 1] = str(inside)
    assert d.main(args) == 2
    assert not inside.exists() and not (tmp_path / "resume").exists() and not (tmp_path / "run").exists()


def test_checkout_changes_counts_untracked_results(tmp_path):
    import subprocess

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assert d.checkout_changes(tmp_path) == []
    (tmp_path / "results" / "v2-distill" / "hard").mkdir(parents=True)
    (tmp_path / "results" / "v2-distill" / "hard" / "run.json").write_text("{}")
    assert d.checkout_changes(tmp_path) == ["?? results/v2-distill/hard/run.json"]


def test_identity_includes_numpy_and_pillow():
    from promptshield.train.resume import env_identity

    ident = env_identity({"gpu": "NVIDIA A100-SXM4-40GB", "gpu_uuid": "GPU-1", "cpu_count": 12})
    assert ident["numpy"] and ident["pillow"] and ident["gpu"] == "NVIDIA A100-SXM4-40GB"
    assert "gpu_uuid" not in ident and "cpu_count" not in ident


# --- RNG states: deserialized on the CPU, restored as CPU byte tensors (Codex #66 P1) --------------------------------

def _draws(device: str) -> tuple:
    import random

    import torch

    return (torch.rand(4).tolist(), torch.rand(4, device=device).tolist() if device != "cpu" else None,
            np.random.random(3).tolist(), [random.random() for _ in range(3)])


@pytest.mark.ml
def test_rng_load_path_on_cpu(monkeypatch):
    """Every stream (torch CPU, NumPy, Python) continues exactly after save -> load -> restore, the load
    deserializes on the CPU, and the restored torch states are CPU byte tensors."""
    import io

    import torch

    from promptshield.train import resume as rs

    torch.manual_seed(1), np.random.seed(2), __import__("random").seed(3)
    state = {"rng": rs.capture_rng("cpu")}
    expected = _draws("cpu")
    buf = io.BytesIO()
    torch.save(state, buf)
    seen = []
    real_load = torch.load
    monkeypatch.setattr(torch, "load", lambda *a, **kw: seen.append(kw.get("map_location")) or real_load(*a, **kw))
    loaded = rs.load_state_bytes(buf.getvalue())
    assert seen == ["cpu"]
    assert loaded["rng"]["torch_cpu"].device.type == "cpu" and loaded["rng"]["torch_cpu"].dtype == torch.uint8
    _draws("cpu")  # move every stream on
    rs.restore_rng(loaded["rng"], "cpu")
    assert _draws("cpu") == expected


@pytest.mark.ml
def test_rng_states_are_restored_as_cpu_byte_tensors():
    """The bug Codex found: ``map_location=device`` put the RNG states on the GPU, which the setters refuse.
    Even states that come back on another device are restored as CPU byte tensors."""
    import torch

    from promptshield.train import resume as rs

    torch.manual_seed(5)
    rng = rs.capture_rng("cpu")
    expected = _draws("cpu")
    moved = {**rng, "torch_cpu": rng["torch_cpu"].to(torch.int64)}  # wrong dtype, as a remap could leave it
    rs.restore_rng(moved, "cpu")
    assert _draws("cpu") == expected


@pytest.mark.ml
def test_cuda_snapshot_round_trip():
    """CUDA path (skipped without CUDA): a snapshot of a CUDA model, AdamW state and CUDA RNG goes through
    the real save/load and resumes the same next step and the same next CUDA draws."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    import io

    from promptshield.train import resume as rs

    dev = "cuda"
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model(torch.randn(8, 4, device=dev)).sum().backward()
    opt.step()
    opt.zero_grad()
    buf = io.BytesIO()
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "rng": rs.capture_rng(dev)}, buf)

    def step(m, o):
        m(torch.randn(8, 4, device=dev)).sum().backward()
        o.step()
        return [p.detach().clone() for p in m.parameters()], torch.rand(3, device=dev).tolist()

    expected = step(model, opt)
    state = rs.load_state_bytes(buf.getvalue())
    model2 = torch.nn.Linear(4, 1).to(dev)
    model2.load_state_dict(state["model"])
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-2)
    opt2.load_state_dict(state["optimizer"])
    rs.restore_rng(state["rng"], dev)
    got = step(model2, opt2)
    assert all(torch.equal(a, b) for a, b in zip(expected[0], got[0], strict=True)) and expected[1] == got[1]


def test_update_batches_start_where_the_schedule_says(fx):
    pytest.importorskip("torch")
    from promptshield.train.data import load_train_pairs, schedule, update_batches

    _native_pages(fx)
    pairs = load_train_pairs(fx.root)[:16]
    seq = schedule(len(pairs), 5, seed=3)
    full = [b.x for b in update_batches(pairs, seq, 3, "cpu", 0)]
    tail = [b.x for b in update_batches(pairs, seq, 3, "cpu", 0, start=2)]
    assert len(tail) == 3 and all((a == b).all() for a, b in zip(full[2:], tail, strict=True))


# --- notebook ------------------------------------------------------------------------------------------------------

NB = REPO / "notebooks" / "v2_distill_student_colab.ipynb"


def _code() -> list[str]:
    cells = json.loads(NB.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def test_notebook_trains_one_arm_and_scores_val_only():
    cells = _code()
    assert "ARM = 'hard'" in cells[0] and "SEED = 0" in cells[0]
    assert "assert ARM in ('hard', 'soft', 'both')" in cells[0]
    code = "\n".join(cells)
    assert code.count("'promptshield.train.distill'") == 1
    assert "test_id" not in code and "test_ood" not in code and "promptshield.eval.evaluate" not in code
    assert "b8223315c61272d231ead79ddb26aec0f444d0a5cc092cd36dfcb3c61a115d9a" in code
    assert "'A100' not in gpu" in code
    order = [code.index(s) for s in ("colab_unpack.py", "'promptshield.train.distill'", "shutil.copytree")]
    assert order == sorted(order)


def test_notebook_setup_is_checked_and_has_no_shell_magics():
    for src in _code():
        for line in src.splitlines():
            assert not line.lstrip().startswith(("!", "%")), line
    code = "\n".join(_code())
    assert "subprocess.run(cmd, check=True" in code and "run('uv', 'sync', '--group', 'ml')" in code


def test_notebook_pins_the_reviewed_commit():
    """Codex P3: a reviewed commit is required and checked, also for a reused checkout."""
    code = "\n".join(_code())
    assert "COMMIT = ''" in code and "re.fullmatch(r'[0-9a-f]{40}', COMMIT)" in code
    assert "'checkout', '--detach', COMMIT" in code and "if head != COMMIT:" in code
    assert code.index("if head != COMMIT:") < code.index("run('uv', 'sync'")


def test_notebook_requires_the_approved_teacher_digest():
    """Codex P2: every teacher copy found must match the approved digest, and the CLI gets it too."""
    code = "\n".join(_code())
    assert "load_json('configs/distill/approved_teacher.json')" in code
    assert "for p in (CHECKOUT_TEACHER, DRIVE_TEACHER) if os.path.isfile(p)" in code
    assert "if s != APPROVED" in code and "'--teacher-sha256', APPROVED" in code
    assert code.index("if s != APPROVED") < code.index("'promptshield.train.distill'")


def test_notebook_writes_outputs_outside_the_checkout_and_resumes_from_drive():
    """A disconnect left results/v2-distill/<run>/ in the checkout and the rerun refused it as dirty:
    outputs now go to /content/runs, the training state to Drive, and the checkout is checked clean after."""
    code = "\n".join(_code())
    assert "RUNS = '/content/runs'" in code
    assert "OUT = os.path.join(RUNS, RUN_NAME, 'results')" in code
    assert "CKPT = os.path.join(RUNS, RUN_NAME, 'checkpoints')" in code
    assert "'results/v2-distill/{RUN_NAME}'" not in code and "f'checkpoints/v2-distill" not in code
    assert "RESUME = os.path.join(DRIVE_RUN, 'resume')" in code and DRIVE_RUN_LINE in code
    assert "'--resume-dir', RESUME, '--save-every', str(SAVE_EVERY)" in code
    train_at = code.index("'promptshield.train.distill'")
    assert code.index("the run left files in the checkout", train_at) > train_at


def test_notebook_marks_the_run_finished_only_after_the_verified_drive_copy():
    """Codex #66 P2: DONE.json is written last, by ``train.resume finish``, after every copied file is verified."""
    code = "\n".join(_code())
    order = [code.index(s) for s in ("shutil.copytree(CKPT", "if sha256_of(src_path) != sha256_of(dst_path):",
                                     "'promptshield.train.resume', 'finish'")]
    assert order == sorted(order)
    assert "--resume-dir', RESUME," in code and "mark_done" not in code


DRIVE_RUN_LINE = "DRIVE_RUN = os.path.join(DRIVE, 'v2-distill', 'students', RUN_NAME)"
