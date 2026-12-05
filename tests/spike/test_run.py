"""Task 6: ``python -m promptshield.spike.run`` -> part-<config>.json; a failure is a result."""

import json
from pathlib import Path

import pytest
from PIL import Image

pytestmark = pytest.mark.ml

REPO = Path(__file__).resolve().parents[2]


def _small_config(tmp_path: Path) -> Path:
    data = json.loads((REPO / "configs/step4/spike.json").read_text(encoding="utf-8"))
    data.update(warmup=1, timed=2, e2e_timed=2, num_workers=0, micro_candidates=[8, 4, 2, 1])
    path = tmp_path / "spike.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _dataset(tmp_path: Path, pairs: int = 9) -> Path:
    root = tmp_path / "v1"
    (root / "images").mkdir(parents=True)
    lines = []
    for i in range(2 * pairs):
        rel = f"images/{i:05d}.png"
        Image.new("RGB", (1280, 800), (i % 256, 40, 90)).save(root / rel)
        lines.append({"index": i, "pair_id": i // 2, "has_injection": bool(i % 2), "split": "train", "image": rel})
    (root / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    return root


def _tiny_build(name, *, pretrained, cfg):
    import torch
    from torch import nn

    from promptshield.models.frozen_bn import freeze_batchnorm
    from promptshield.models.heads import ImageHead, PatchHead, TwoHeadModel

    torch.manual_seed(0)
    backbone = nn.Sequential(nn.AdaptiveAvgPool2d((25, 40)), nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4))
    freeze_batchnorm(backbone)
    model = TwoHeadModel(backbone, ImageHead(4), PatchHead(4))
    return model, {"backbone": "tiny", "image_head": "linear", "backbone_info": {"source": "test"},
                   "params_total": 1, "params_image_head": 9}


def _args(tmp_path, config="resnet50", out=None, extra=()):
    return ["--config", config, "--dataset", str(_dataset(tmp_path)), "--out", str(out or tmp_path / "out"),
            "--device", "cpu", "--spike-config", str(_small_config(tmp_path)), *extra]


def test_run_writes_complete_part(tmp_path, monkeypatch):
    from promptshield.spike import run

    monkeypatch.setattr(run, "build_model", _tiny_build)
    assert run.main(_args(tmp_path)) == 0
    part = json.loads((tmp_path / "out/part-resnet50.json").read_text())
    assert part["status"] == "ok" and part["error"] is None
    assert part["micro_pairs"] == 8 and part["accumulation_steps"] == 1
    assert len(part["gpu_update"]["times_s"]) == 2 and len(part["e2e_update"]["times_s"]) == 2
    assert part["inference_images_per_s"] > 0 and part["loader"]["num_workers"] == 0
    assert part["environment"]["gpu"] == "cpu" and "torch" in part["environment"]
    assert part["mamba_install"] is None and part["params_image_head"] == 9
    for key in ("started_at", "finished_at", "backbone_info", "params_total", "stage"):
        assert key in part


def test_run_records_failure_with_exact_error(tmp_path, monkeypatch):
    from promptshield.models.backbones import BackboneFailure
    from promptshield.spike import run

    def boom(name, *, pretrained, cfg):
        raise BackboneFailure("boom (1, 640, 26, 40)")

    monkeypatch.setattr(run, "build_model", boom)
    log = tmp_path / "mamba_install.log"
    log.write_text("building...\nEXIT 0\nKERNEL_CHECK_DETAIL stage3 float32 out: max_abs_diff 1e-06 "
                   "(rtol 0.0006, atol 0.002) ok\nKERNEL_CHECK ok\n")
    assert run.main(_args(tmp_path, config="mambavision_t", extra=("--mamba-install-log", str(log)))) == 0
    part = json.loads((tmp_path / "out/part-mambavision_t.json").read_text())
    assert part["status"] == "failed" and part["stage"] == "build"
    assert "BackboneFailure: boom (1, 640, 26, 40)" in part["error"]
    assert any("boom" in line for line in part["traceback_tail"])
    detail = "KERNEL_CHECK_DETAIL stage3 float32 out: max_abs_diff 1e-06 (rtol 0.0006, atol 0.002) ok"
    assert part["mamba_install"] == {"exit_code": 0, "kernel_check": "ok", "kernel_check_output": [detail],
                                     "gpu_arch": None, "tail": ["building...", "EXIT 0", detail, "KERNEL_CHECK ok"]}


@pytest.mark.parametrize(("log_text", "expected"), [
    ("building...\nerror: nvcc not found\nEXIT 1\nKERNEL_CHECK failed: not run, because the install failed\n",
     "kernel check did not pass: 'failed: not run, because the install failed'"),
    (("EXIT 0\nKERNEL_CHECK_DETAIL stage4 bfloat16 dA: max_abs_diff 0.9 (rtol 0.03, atol 0.25) FAIL\n"
      "KERNEL_CHECK_DETAIL stage4 bfloat16 dD: max_abs_diff 0 (rtol 0.03, atol 0.05) ok\n"
      "KERNEL_CHECK failed: 1 of 32 comparisons outside tolerance: stage4 bfloat16 dA\n"),
     "failing: stage4 bfloat16 dA: max_abs_diff 0.9 (rtol 0.03, atol 0.25) FAIL"),
    ("EXIT 0\n", "kernel check did not pass: None"),
    (None, "no install log (--mamba-install-log) was given"),
])
def test_mambavision_needs_a_passing_kernel_check(tmp_path, monkeypatch, log_text, expected):
    """Human condition 2: mambavision_t is recorded as failed, with the check's output, unless the check
    passed; the model is never built."""
    from promptshield.spike import run

    def never(*a, **k):
        raise AssertionError("build_model must not run without a passing kernel check")

    monkeypatch.setattr(run, "build_model", never)
    extra = ()
    if log_text is not None:
        log = tmp_path / "mamba_install.log"
        log.write_text(log_text)
        extra = ("--mamba-install-log", str(log))
    assert run.main(_args(tmp_path, config="mambavision_t", extra=extra)) == 0
    part = json.loads((tmp_path / "out/part-mambavision_t.json").read_text())
    assert part["status"] == "failed" and part["stage"] == "kernel_check"
    assert part["error"].startswith("BackboneFailure: mamba-ssm kernel check")
    assert expected in part["error"]
    assert "dD" not in part["error"]


def test_kernel_check_must_have_run_on_this_gpus_arch():
    """A passing check from another GPU arch doesn't let MambaVision run here (DECISIONS 2026-12-05)."""
    from promptshield.models.backbones import BackboneFailure
    from promptshield.spike import run

    ok = {"kernel_check": "ok", "kernel_check_output": [], "gpu_arch": "sm_120"}
    run.require_kernel_check(ok, "sm_120")
    run.require_kernel_check(ok, None)  # off CUDA
    with pytest.raises(BackboneFailure, match="ran on 'sm_120', this GPU is 'sm_80'"):
        run.require_kernel_check(ok, "sm_80")


def test_install_log_records_the_gpu_arch(tmp_path):
    from promptshield.spike import run

    log = tmp_path / "l.log"
    log.write_text("GPU_ARCH sm_89 NVIDIA L4\nEXIT 0\nKERNEL_CHECK ok\n")
    rec = run.mamba_install(log)
    assert rec["gpu_arch"] == "sm_89" and rec["kernel_check"] == "ok" and rec["exit_code"] == 0


def test_run_records_nonfinite_loss_as_failure(tmp_path, monkeypatch):
    from promptshield.spike import run, update

    monkeypatch.setattr(run, "build_model", _tiny_build)
    real = update.accumulated_update
    monkeypatch.setattr(update, "accumulated_update", lambda *a, **k: (real(*a, **k), float("nan"))[1])
    assert run.main(_args(tmp_path)) == 0
    part = json.loads((tmp_path / "out/part-resnet50.json").read_text())
    assert part["status"] == "failed" and "non-finite" in part["error"]


def test_run_refuses_existing_part(tmp_path, monkeypatch):
    from promptshield.spike import run

    monkeypatch.setattr(run, "build_model", _tiny_build)
    out = tmp_path / "out"
    out.mkdir()
    (out / "part-resnet50.json").write_text("keep")
    assert run.main(_args(tmp_path, out=out)) == 2
    assert (out / "part-resnet50.json").read_text() == "keep"


def test_run_refuses_unknown_config_and_missing_dataset(tmp_path):
    from promptshield.spike import run

    args = _args(tmp_path)
    assert run.main([*args[:1], "vgg", *args[2:]]) == 2
    args[args.index("--dataset") + 1] = str(tmp_path / "missing")
    assert run.main(args) == 2
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())
