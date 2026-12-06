"""Fast tests for the demo logic (no Gradio, no real checkpoint)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from promptshield.demo import core


def test_fit_page_keeps_native_size_unchanged():
    img = Image.new("RGB", (1280, 800), (10, 20, 30))
    img.putpixel((5, 5), (200, 0, 0))
    out = core.fit_page(img)
    assert out.size == (1280, 800)
    assert np.array_equal(np.asarray(out), np.asarray(img))


@pytest.mark.parametrize("size,content", [((2560, 1600), (1280, 800)), ((1920, 1080), (1280, 720)),
                                          ((640, 800), (640, 800)), ((390, 844), (370, 800))])
def test_fit_page_scales_to_fit_and_pads_white(size, content):
    out = core.fit_page(Image.new("RGB", size, (0, 0, 0)))
    a = np.asarray(out)
    assert out.size == (1280, 800)
    cw, ch = content
    assert (a[:ch, :cw] < 10).all()
    assert (a[ch:, :] == 255).all() and (a[:, cw:] == 255).all()


def test_to_array_shape_and_range():
    x = core.to_array(Image.new("RGB", (1280, 800), (255, 0, 0)))
    assert x.shape == (3, 800, 1280) and x.dtype == np.float32
    assert x[0].min() == 1.0 and x[1].max() == 0.0
    with pytest.raises(ValueError):
        core.to_array(Image.new("RGB", (10, 10)))


def test_threshold_and_verdict(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"headline": {"mode": "value", "threshold": 0.9}}))
    t = core.load_threshold(p)
    grid = np.zeros(core.GRID, dtype=np.float32)
    assert core.Result(2.2, core.sigmoid(2.2), t, grid).flagged  # 0.9002 >= 0.9
    assert not core.Result(2.1, core.sigmoid(2.1), t, grid).flagged
    p.write_text(json.dumps({"headline": {"mode": "predict_none"}}))
    assert core.load_threshold(p) == math.inf


def test_committed_threshold_is_the_lean_resnet50_one():
    t = core.load_threshold(Path(__file__).resolve().parents[2] / core.THRESHOLD_FILE)
    assert 0.0 < t < 1.0


def test_overlay_fixed_scale():
    page = Image.new("RGB", (1280, 800), (100, 100, 100))
    grid = np.full(core.GRID, -10.0, dtype=np.float32)
    grid[0, 0] = 10.0
    a = np.asarray(core.overlay(page, grid))
    assert a.shape == (800, 1280, 3)
    assert tuple(a[700, 1200]) == (100, 100, 100)  # cold cell: page unchanged
    assert a[10, 10, 0] > 200 and a[10, 10, 1] < 100  # hot cell (first 32x32 px): red
    assert tuple(a[10, 40]) == (100, 100, 100)
    with pytest.raises(ValueError):
        core.overlay(page, np.zeros((5, 5)))


def test_resolve_checkpoint(tmp_path):
    with pytest.raises(SystemExit):
        core.resolve_checkpoint(None, {})
    (tmp_path / "model.pt").write_bytes(b"x")
    assert core.resolve_checkpoint(None, {core.CKPT_ENV: str(tmp_path)}) == tmp_path / "model.pt"
    assert core.resolve_checkpoint(str(tmp_path / "model.pt"), {core.CKPT_ENV: "/nope"}) == tmp_path / "model.pt"
    with pytest.raises(SystemExit):
        core.resolve_checkpoint(str(tmp_path / "missing.pt"), {})


def test_check_sha(tmp_path):
    ck = tmp_path / "checkpoints" / "model.pt"
    ck.parent.mkdir()
    ck.write_bytes(b"weights")
    assert core.check_sha(ck) is None
    (tmp_path / "results").mkdir()
    run = tmp_path / "results" / "run.json"
    run.write_text(json.dumps({"checkpoint_sha256": core.sha256_file(ck)}))
    assert core.check_sha(ck) == core.sha256_file(ck)
    run.write_text(json.dumps({"checkpoint_sha256": "0" * 64}))
    with pytest.raises(SystemExit):
        core.check_sha(ck)


def test_example_indices(tmp_path):
    rows = [{"index": 2 * p + inj, "pair_id": p, "has_injection": bool(inj), "split": s}
            for p, s in [(0, "train"), (3, "test_ood"), (5, "test_id"), (7, "test_id"), (9, "test_ood")]
            for inj in (0, 1)]
    m = tmp_path / "manifest.jsonl"
    m.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert core.example_indices(m) == [(11, "test_id", True), (7, "test_ood", True),
                                       (10, "test_id", False), (6, "test_ood", False)]


@pytest.mark.ml
def test_score_page_with_smoke_model():
    import torch

    from promptshield.spike.configs import load_spike_config
    from promptshield.train.model import build_train_model

    torch.manual_seed(0)
    model, _ = build_train_model("smoke", pretrained=False, cfg=load_spike_config())
    r = core.score_page(model.eval(), Image.new("RGB", (1280, 800), (255, 255, 255)), 0.5, "cpu")
    assert r.grid.shape == core.GRID and 0.0 <= r.score <= 1.0 and math.isfinite(r.logit)
