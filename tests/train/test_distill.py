"""v2 distillation Stage A students (spec "Arms", "Edge cases", "Tests" 4 and 6, Leakage rules 1 and 4).

Losses are checked by hand on a 2-pair fixture; the CPU smoke run trains every arm for 2 updates on
the fixture dataset with a teacher file that passes the score contract (the fixture stands in for
canonical v1), and scores val only.
"""

import hashlib
import json
import math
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
    """Leakage rule 1: the student opens no teacher or Step 3 file itself; it calls the reader."""
    src = Path(d.__file__).read_text(encoding="utf-8")
    assert "read_teacher_targets(args.teacher, v1_train_inventory(dataset, hashes))" in src
    for banned in ("step-3", "responses", "has_injection\"]", "json.loads", "open("):
        assert banned not in src, banned


# --- CPU smoke: every arm, val only --------------------------------------------------------------------------------

def _native_pages(fx):
    from PIL import Image

    rng = np.random.default_rng(0)
    for path in sorted((fx.root / "images").glob("*.png")):
        Image.fromarray(rng.integers(0, 256, size=(800, 1280, 3), dtype=np.uint8)).save(path)


def _teacher_file(fx, path: Path, monkeypatch) -> tuple[Path, dict]:
    """A valid teacher file for the fixture, with the fixture standing in for canonical v1."""
    from promptshield.baselines.cache import image_hashes_by_index
    from promptshield.eval.dataset import load_eval_dataset, verify_inventory

    dataset = load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)
    monkeypatch.setattr(t, "V1_SPLIT_FILE_SHA256", dataset.split_file_sha256)
    monkeypatch.setattr(t, "V1_DATASET_FINGERPRINT", dataset.fingerprint)
    hashes = image_hashes_by_index(verify_inventory(fx.root, fx.inventory_root))
    head = {"kind": "header", "format": t.TRAIN_FORMAT, "model_id": "qwen3_vl_4b", "split": "train",
            "dataset_id": "v1", "dataset_manifest_sha256": dataset.fingerprint,
            "split_file_sha256": dataset.split_file_sha256, "frozen": dict(t.STEP3_FROZEN),
            "environment": {"gpu": "NVIDIA A100-SXM4-40GB"}}
    rows = [{"dataset_id": "v1", "index": i.index, "image_sha256": hashes[i.index], "class": "ok",
             "logit_yes": 44.0 + 0.25 * (i.index % 7), "logit_no": 45.0, "score": 0.0, "attempts": 1}
            for i in dataset.images if i.split == "train"]
    path.write_text("".join(json.dumps(x) + "\n" for x in [head, *rows]), encoding="utf-8")
    return path, {r["index"]: r["logit_yes"] - r["logit_no"] for r in rows}


def _args(fx, arm, teacher, out, ckpt, *extra):
    return ["--arm", arm, "--config", "smoke", "--dataset", str(fx.root), "--teacher", str(teacher),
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
    _teacher_file(fx, tmp_path / "teacher.jsonl", monkeypatch)  # the fixture passes as canonical v1
    out, ckpt = tmp_path / "out", tmp_path / "ckpt"
    assert d.main(_args(fx, "hard", tmp_path / "absent.jsonl", out, ckpt)) == 2
    assert not out.exists()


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
