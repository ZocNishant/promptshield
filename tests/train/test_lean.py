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


@pytest.mark.ml
def test_siglip_train_model_uses_siglip_normalisation():
    import torch

    from promptshield.spike.configs import load_spike_config
    from promptshield.train.model import TRAIN_CONFIGS, build_train_model

    assert "siglip_b16" in TRAIN_CONFIGS
    model, info = build_train_model("siglip_b16", pretrained=False, cfg=load_spike_config())
    assert info["backbone"] == "siglip_b16" and info["image_head"] == "linear"
    assert info["input_normalisation"] == {"mean": [0.5] * 3, "std": [0.5] * 3}
    assert torch.equal(model.backbone.mean.flatten(), torch.full((3,), 0.5))
    _, resnet = build_train_model("resnet50", pretrained=False, cfg=load_spike_config())
    assert resnet["input_normalisation"]["mean"] == [0.485, 0.456, 0.406]


def test_notebook_structure():
    from pathlib import Path

    from promptshield.spike.configs import CONFIGS

    nb = Path(__file__).resolve().parents[2] / "notebooks" / "step4_lean_train_colab.ipynb"
    cells = ["".join(c["source"]) for c in json.loads(nb.read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]
    code = "\n".join(cells)
    for name in (*CONFIGS, "siglip_b16"):
        assert f"'{name}'" in cells[0]
    order = [code.index(s) for s in ("promptshield.gpu", "colab_unpack.py", "promptshield.train.run",
                                     "promptshield.eval.evaluate", "shutil.copytree")]
    assert order == sorted(order)
    assert "b8223315c61272d231ead79ddb26aec0f444d0a5cc092cd36dfcb3c61a115d9a" in code
    assert "--threshold-rule 'val_clean_fpr<=0.05'" in code


def test_sigmoid_keeps_strongly_negative_logits_distinct():
    import math

    from promptshield.eval.predictions import sigmoid

    a, b = sigmoid(-45.0), sigmoid(-40.0)
    assert 0.0 < a < b  # the old 0.5 * (1 + tanh(x / 2)) gave 0.0 for both
    assert a == pytest.approx(math.exp(-45.0), rel=1e-12) and b == pytest.approx(math.exp(-40.0), rel=1e-12)
    assert sigmoid(-800.0) == 0.0 and sigmoid(800.0) == 1.0 and sigmoid(0.0) == 0.5  # no overflow
    assert sigmoid(40.0) == pytest.approx(1.0) and sigmoid(-1.5) == pytest.approx(1 / (1 + math.exp(1.5)))


@pytest.mark.ml
def test_serialized_scores_distinct_for_negative_logits(fx):
    from types import SimpleNamespace

    from promptshield.train.run import score_rows

    images = [SimpleNamespace(index=0, slots=[{"text_bbox": [0, 0, 32, 32]}] * 4),
              SimpleNamespace(index=1, slots=[{"text_bbox": [0, 0, 32, 32]}] * 4)]
    rows = score_rows(images, np.array([-45.0, -40.0], np.float32), np.zeros((2, 25, 40), np.float32))
    back = [json.loads(json.dumps(r)) for r in rows]
    assert 0.0 < back[0]["score"] < back[1]["score"]  # the clean/injected pair stays ranked, not tied


def _write_lean_file(path, logits, with_field=True):
    header = {"kind": "header", "extra": {"logit_field": "image_head_logit"} if with_field else {}}
    rows = [{"index": i, "score": 0.0, "logit": z} for i, z in enumerate(logits)]
    path.write_text("\n".join(json.dumps(r) for r in [header, *rows]) + "\n", encoding="utf-8")


def _rescore_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "step4_lean_rescore.py"
    spec = importlib.util.spec_from_file_location("step4_lean_rescore", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rescore_rewrites_scores_from_logits(tmp_path):
    from promptshield.eval.predictions import sigmoid

    mod = _rescore_script()
    for split in ("val", "test_id", "test_ood"):
        _write_lean_file(tmp_path / f"predictions-{split}.jsonl", [-45.0, -40.0, 3.0])
    assert mod.main([str(tmp_path)]) == 0
    lines = (tmp_path / "predictions-test_ood.jsonl").read_text().splitlines()
    scores = [json.loads(line)["score"] for line in lines[1:]]
    assert scores == [sigmoid(-45.0), sigmoid(-40.0), sigmoid(3.0)] and 0.0 < scores[0] < scores[1]


def test_rescore_refuses_without_logits_and_writes_nothing(tmp_path):
    mod = _rescore_script()
    good, bad = tmp_path / "good", tmp_path / "bad"
    for folder in (good, bad):
        folder.mkdir()
        for split in ("val", "test_id", "test_ood"):
            _write_lean_file(folder / f"predictions-{split}.jsonl", [-45.0], with_field=folder is good)
    before = (good / "predictions-val.jsonl").read_text()
    assert mod.main([str(good), str(bad)]) == 2
    assert (good / "predictions-val.jsonl").read_text() == before  # nothing written in any folder
    (bad / "predictions-val.jsonl").unlink()
    _write_lean_file(bad / "predictions-val.jsonl", [-45.0])
    lines = (bad / "predictions-val.jsonl").read_text().splitlines()
    row = json.loads(lines[1])
    del row["logit"]
    (bad / "predictions-val.jsonl").write_text(lines[0] + "\n" + json.dumps(row) + "\n")
    assert mod.main([str(bad)]) == 2
    (good / "val_threshold.json").write_text("{}")
    assert mod.main([str(good)]) == 2  # a record from the old scores must be deleted first


def _phrase_pairs():
    from pathlib import Path

    from promptshield.train.data import TrainPair

    return [TrainPair(Path("c"), Path("i"), pid, (0, 0, 1, 1), f"injections_v1:{pid % 20}",
                      f"benign_v1:{(7 * pid) % 40}") for pid in range(400)]


def test_phrase_subset_keeps_seeded_phrase_fraction():
    from promptshield.train.data import phrase_subset

    pairs = _phrase_pairs()
    full, rec_full = phrase_subset(pairs, 1.0, 0)
    assert full == pairs and rec_full["pairs"] == {"total": 400, "kept": 400}
    half, rec_half = phrase_subset(pairs, 0.5, 0)
    quarter, rec_q = phrase_subset(pairs, 0.25, 0)
    assert rec_half["attack_phrases"] == {"total": 20, "kept": 10}
    assert rec_half["benign_phrases"]["total"] == 40 and rec_q["attack_phrases"]["kept"] == 5
    assert set(rec_half["kept_phrases"]) == {"attack"}  # benign phrases are never filtered
    ka = set(rec_half["kept_phrases"]["attack"])
    assert half == [p for p in pairs if p.attack_phrase_id in ka] and len(half) == 200  # 20 pairs per attack phrase
    # nested: the F=0.25 phrases are inside the F=0.5 phrases
    assert set(rec_q["kept_phrases"]["attack"]) <= ka
    assert quarter and set(quarter) <= set(half)
    # seeded and recorded
    again, rec_again = phrase_subset(pairs, 0.5, 0)
    assert again == half and rec_again["kept_phrases_sha256"] == rec_half["kept_phrases_sha256"]
    assert phrase_subset(pairs, 0.5, 1)[1]["kept_phrases_sha256"] != rec_half["kept_phrases_sha256"]
    assert len({rec_full["kept_phrases_sha256"], rec_half["kept_phrases_sha256"], rec_q["kept_phrases_sha256"]}) == 3


def test_phrase_subset_rejects_bad_fraction_and_missing_ids():
    from pathlib import Path

    from promptshield.spike.configs import SpikeInputError
    from promptshield.train.data import TrainPair, phrase_subset

    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(SpikeInputError):
            phrase_subset(_phrase_pairs(), bad, 0)
    with pytest.raises(SpikeInputError):
        phrase_subset([TrainPair(Path("c"), Path("i"), 0, (0, 0, 1, 1))], 0.5, 0)


def test_notebook_train_fraction():
    from pathlib import Path

    nb = Path(__file__).resolve().parents[2] / "notebooks" / "step4_lean_train_colab.ipynb"
    cells = ["".join(c["source"]) for c in json.loads(nb.read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]
    assert "TRAIN_FRACTION = 1.0" in cells[0] and "-frac{TRAIN_FRACTION:g}" in cells[0]
    code = "\n".join(cells)
    assert "--train-fraction {TRAIN_FRACTION}" in code
    assert "lean/{RUN_NAME}" in code and "step-4-lean/{RUN_NAME}" in code and "{RUN_NAME}-{STAMP}" in code


@pytest.mark.ml
def test_cpu_smoke_train_fraction(fx, tmp_path, monkeypatch):
    from dataclasses import replace

    from promptshield.train import data, run

    _native_pages(fx)
    # the fixture has too few train pairs for an update after subsetting: reuse each page pair 8 times
    base = data.load_train_pairs(fx.root)
    many = [replace(p, pair_id=p.pair_id + 1000 * k) for k in range(8) for p in base]
    monkeypatch.setattr(run, "load_train_pairs", lambda root: many)
    kept, sub = data.phrase_subset(many, 0.5, 0)
    assert 8 <= sub["pairs"]["kept"] < sub["pairs"]["total"]
    out, ckpt = tmp_path / "out" / "smoke-frac0.5", tmp_path / "ckpt"
    args = ["--config", "smoke", "--dataset", str(fx.root), "--out", str(out), "--checkpoint-dir", str(ckpt),
            "--device", "cpu", "--updates", "2", "--warmup", "1", "--workers", "0", "--train-fraction", "0.5",
            "--no-pretrained", "--print-every", "1", "--split-file", str(fx.split_file), "--repo", str(fx.repo)]
    assert run.main(args) == 0
    record = json.loads((out / "run.json").read_text())
    assert record["train_fraction"] == 0.5 and record["data"]["train_pairs"] == len(kept)
    assert record["kept_phrases_sha256"] == sub["kept_phrases_sha256"]
    assert record["data"]["phrase_subset"]["kept_phrases"] == sub["kept_phrases"]
    header = json.loads((out / "predictions-val.jsonl").read_text().splitlines()[0])
    assert header["model_id"] == "lean_smoke_frac0.5" and header["extra"]["train_fraction"] == 0.5
    bad = list(args)
    bad[bad.index("--train-fraction") + 1] = "0"
    bad[bad.index("--out") + 1] = str(tmp_path / "other")
    assert run.main(bad) == 2


def test_notebook_clones_from_github_with_bundle_fallback():
    from pathlib import Path

    nb = Path(__file__).resolve().parents[2] / "notebooks" / "step4_lean_train_colab.ipynb"
    cells = ["".join(c["source"]) for c in json.loads(nb.read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]
    assert "REPO_URL = 'https://github.com/ZocNishant/promptshield'" in cells[0] and "USE_BUNDLE = False" in cells[0]
    code = "\n".join(cells)
    assert code.index("clone(REPO_URL)") < code.index("ok = clone(BUNDLE)", code.index("clone(REPO_URL)"))
    assert "GIT_TERMINAL_PROMPT" in code
