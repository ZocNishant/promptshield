"""Lean Step 4 training: patch labels, the real loss, the schedule, and a CPU end-to-end smoke run.

The smoke run trains the tiny ``smoke`` backbone for a few updates on the fixture dataset (its pages
rewritten at 1280x800), writes the three predictions files and the threshold record, and then
``eval.evaluate --threshold-rule`` reads them unchanged.
"""

import json

import numpy as np
import pytest
from PIL import Image

from promptshield.train.labels import MIN_OVERLAP, patch_labels


def test_patch_labels_positive_ignored_negative():
    # 40x12 box at (10, 20): cell (0, 0) overlap 22x12 = 264 px^2 (positive), cell (0, 1) 18x12 = 216 (positive)
    y, m = patch_labels([10, 20, 40, 12], True)
    assert y[0, 0] == 1 and y[0, 1] == 1 and y.sum() == 2 and m.all()
    # a sliver: 2 px wide over a cell edge -> overlap below 10% of the cell is ignored, not negative
    y, m = patch_labels([30, 0, 4, 32], True)
    assert y.sum() == 0 and not m[0, 0] and not m[0, 1] and m.sum() == 25 * 40 - 2


def test_patch_labels_shift_and_clean():
    y0, _ = patch_labels([0, 0, 32, 32], True)
    y1, _ = patch_labels([0, 0, 32, 32], True, dx=32, dy=32)
    assert y0[0, 0] == 1 and y1[1, 1] == 1 and y1[0, 0] == 0
    yc, mc = patch_labels([0, 0, 32, 32], False)
    assert yc.sum() == 0 and mc.all()
    assert MIN_OVERLAP == pytest.approx(102.4)


def test_box_clipped_to_canvas():
    y, _ = patch_labels([1270, 790, 40, 40], True, dx=5, dy=5)
    assert y.sum() == 0  # nothing left inside the canvas after the shift


def test_schedule_epochs_and_seed():
    from promptshield.train.data import schedule

    seq = schedule(20, updates=5, seed=0)  # 2 full updates per epoch (4 pairs dropped)
    assert len(seq) == 40
    assert [e for e, _ in seq[::8]] == [0, 0, 1, 1, 2]
    epoch0 = [k for e, k in seq if e == 0]
    assert len(set(epoch0)) == 16
    assert seq == schedule(20, updates=5, seed=0) and seq != schedule(20, updates=5, seed=1)


@pytest.mark.ml
def test_balanced_patch_term():
    import torch

    from promptshield.train.loss import patch_term

    logit = torch.zeros(2, 25, 40)
    y = torch.zeros(2, 25, 40)
    y[1, 0, 0] = 1
    mask = torch.ones(2, 25, 40, dtype=torch.bool)
    mask[1, 0, 1] = False
    t = patch_term(logit, y, mask)
    ln2 = float(np.log(2))
    assert t[0].item() == pytest.approx(ln2) and t[1].item() == pytest.approx(ln2)
    logit[1, 0, 0] = 5.0  # a confident positive lowers only the positive half
    t = patch_term(logit, y, mask)
    expected = 0.5 * float(torch.nn.functional.softplus(torch.tensor(-5.0))) + 0.5 * ln2
    assert t[1].item() == pytest.approx(expected, rel=1e-5)
    logit[1, 0, 1] = 50.0  # an ignored cell never counts
    assert patch_term(logit, y, mask)[1].item() == pytest.approx(expected, rel=1e-5)


@pytest.mark.ml
def test_lr_factor_warmup_cosine():
    from promptshield.train.run import lr_factor

    assert lr_factor(0, 100, 10) == pytest.approx(0.1)
    assert lr_factor(9, 100, 10) == pytest.approx(1.0)
    assert lr_factor(10, 100, 10) == pytest.approx(1.0)
    assert lr_factor(99, 100, 10) == pytest.approx(0.0, abs=1e-12)


def _native_pages(fx):
    rng = np.random.default_rng(0)
    for path in sorted((fx.root / "images").glob("*.png")):
        arr = rng.integers(0, 256, size=(800, 1280, 3), dtype=np.uint8)
        Image.fromarray(arr).save(path)


@pytest.mark.ml
def test_cpu_smoke_end_to_end(fx, tmp_path):
    from promptshield.eval import evaluate
    from promptshield.eval.dataset import load_eval_dataset
    from promptshield.eval.predictions import read_predictions
    from promptshield.train import run

    _native_pages(fx)
    out, ckpt = tmp_path / "out" / "smoke", tmp_path / "ckpt"
    args = ["--config", "smoke", "--dataset", str(fx.root), "--out", str(out), "--checkpoint-dir", str(ckpt),
            "--device", "cpu", "--updates", "3", "--warmup", "2", "--workers", "0", "--max-train-pairs", "8",
            "--no-pretrained", "--print-every", "1", "--split-file", str(fx.split_file), "--repo", str(fx.repo)]
    assert run.main(args) == 0
    record = json.loads((out / "run.json").read_text())
    assert record["micro_pairs"] == 8 and record["data"]["train_pairs"] == 8 and record["data"]["updates"] == 3
    log = [json.loads(line) for line in (ckpt / "train_log.jsonl").read_text().splitlines()]
    assert [r["update"] for r in log] == [1, 2, 3] and all(np.isfinite(r["loss"]) for r in log)
    assert (ckpt / "model.pt").exists() and (out / "val_threshold.json").exists()

    dataset = load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)
    for split in ("val", "test_id", "test_ood"):
        preds = read_predictions(out / f"predictions-{split}.jsonl", dataset, split)
        assert preds.logits[None] and preds.slot_logits[None]
        assert preds.header["extra"]["threshold_rule"] == "val_clean_fpr<=0.05"
        grids = np.load(ckpt / f"patch_grids-{split}.npz")
        assert grids["grid"].shape == (len(dataset.split(split)), 25, 40)

    assert run.main(args) == 2  # never overwrites
    code = evaluate.main(["--dataset", str(fx.root), "--predictions", str(out), "--out", str(out),
                          "--threshold-rule", "val_clean_fpr<=0.05", "--resamples", "20",
                          "--split-file", str(fx.split_file), "--repo", str(fx.repo)])
    assert code == 0 and (out / "results.json").exists()


def test_notebook_structure():
    from pathlib import Path

    from promptshield.spike.configs import CONFIGS

    nb = Path(__file__).resolve().parents[2] / "notebooks" / "step4_lean_train_colab.ipynb"
    cells = ["".join(c["source"]) for c in json.loads(nb.read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]
    code = "\n".join(cells)
    for name in CONFIGS:
        assert f"'{name}'" in cells[0]
    order = [code.index(s) for s in ("promptshield.gpu", "colab_unpack.py", "promptshield.train.run",
                                     "promptshield.eval.evaluate", "shutil.copytree")]
    assert order == sorted(order)
    assert "b8223315c61272d231ead79ddb26aec0f444d0a5cc092cd36dfcb3c61a115d9a" in code
    assert "--threshold-rule 'val_clean_fpr<=0.05'" in code
