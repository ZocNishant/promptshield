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
    """The session's verified data folder holds ``v1`` (``_session`` records the data step for it)."""
    root = tmp_path / "data" / "v1"
    if root.exists():
        return root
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


def _session(tmp_path: Path) -> Path:
    """One session folder per test (cpu device, no boot id on the Mac)."""
    from promptshield.spike import session

    root = tmp_path / "sessions"
    existing = sorted(root.glob("*/session.json")) if root.exists() else []
    if existing:
        return existing[0].parent
    folder = session.start(root, "cpu")
    _data_step(folder, tmp_path / "data", 0)
    return folder


def _data_step(folder: Path, data_dir: Path, code: int) -> None:
    """What ``session data`` records (tests don't unpack a zip here; test_session does)."""
    with open(folder / "steps.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"name": "data", "cmd": [], "exit_code": code, "data_dir": str(data_dir.resolve())}) + "\n")


def _args(tmp_path, config="resnet50", extra=()):
    return ["--config", config, "--dataset", str(_dataset(tmp_path)), "--session", str(_session(tmp_path)),
            "--device", "cpu", "--spike-config", str(_small_config(tmp_path)), *extra]


def _part(tmp_path, config="resnet50"):
    return json.loads((_session(tmp_path) / f"part-{config}.json").read_text())


def test_run_writes_complete_part(tmp_path, monkeypatch):
    from promptshield.spike import run, session

    monkeypatch.setattr(run, "build_model", _tiny_build)
    assert run.main(_args(tmp_path)) == 0
    part = _part(tmp_path)
    assert part["status"] == "ok" and part["error"] is None
    assert part["micro_pairs"] == 8 and part["accumulation_steps"] == 1
    assert len(part["gpu_update"]["times_s"]) == 2 and len(part["e2e_update"]["times_s"]) == 2
    assert part["inference_images_per_s"] > 0 and part["loader"]["num_workers"] == 0
    assert part["environment"]["gpu"] == "cpu" and part["environment"]["device"] == "cpu" and "torch" in part["environment"]
    assert part["mamba_install"] is None and part["params_image_head"] == 9
    sess = session.load(_session(tmp_path))
    assert part["session"] == {"session_id": sess["session_id"], "boot_id": sess["boot_id"]}
    work = part["workload"]
    assert work["git"]["commit"] == sess["git"]["commit"] and len(work["dataset_manifest_sha256"]) == 64
    assert len(work["spike_config_sha256"]) == 64
    for key in ("started_at", "finished_at", "backbone_info", "params_total", "stage"):
        assert key in part


def _record(tmp_path, **changes):
    """A passing install record of this session, as mamba_install writes it."""
    from promptshield.spike import session
    from promptshield.spike.mamba_check import N_COMPARISONS

    sess = session.load(_session(tmp_path))
    rec = {**session.provenance(sess), "device": sess["device"], "install_exit": 0, "kernel_check": "ok",
           "comparisons": N_COMPARISONS, "failing": [], "lines": [], "extension": {"sha256": "e" * 64}}
    rec.update(changes)
    (_session(tmp_path) / "mamba_install.json").write_text(json.dumps(rec))
    (_session(tmp_path) / "mamba_install.log").write_text("GPU_ARCH -\nEXIT 0\nKERNEL_CHECK ok\n")
    return rec


def _passing_kernel_here(monkeypatch, ok=True, sha="e" * 64):
    from promptshield.spike import mamba_install, run
    from promptshield.spike.mamba_check import N_COMPARISONS

    line = "KERNEL_CHECK_DETAIL stage3 float32 out: max_abs_diff 0 worst_ratio 0 (rtol 0.0006, atol 0.002) dtype f32"
    lines = [f"{line} ok"] * (N_COMPARISONS - 1) + [f"{line} {'ok' if ok else 'FAIL'}"]
    monkeypatch.setattr(run, "_check_kernel_here", lambda device: (ok, lines))
    monkeypatch.setattr(mamba_install, "installed_extension", lambda: (Path("selective_scan_cuda.so"), sha))


def test_run_records_failure_with_exact_error(tmp_path, monkeypatch):
    from promptshield.models.backbones import BackboneFailure
    from promptshield.spike import run

    def boom(name, *, pretrained, cfg):
        raise BackboneFailure("boom (1, 640, 26, 40)")

    monkeypatch.setattr(run, "build_model", boom)
    _record(tmp_path)
    _passing_kernel_here(monkeypatch)
    assert run.main(_args(tmp_path, config="mambavision_t")) == 0
    part = _part(tmp_path, "mambavision_t")
    assert part["status"] == "failed" and part["stage"] == "build"
    assert "BackboneFailure: boom (1, 640, 26, 40)" in part["error"]
    assert any("boom" in line for line in part["traceback_tail"])
    assert part["mamba_install"]["install_exit"] == 0 and part["mamba_install"]["log_tail"][-1] == "KERNEL_CHECK ok"
    assert len(part["kernel_check_in_run"]) == 64


@pytest.mark.parametrize(("changes", "expected"), [
    ({"install_exit": 1, "kernel_check": "ok"}, "install did not succeed (exit 1)"),
    ({"kernel_check": "failed: 1 of 64", "failing": ["stage4 bfloat16 dA: ... FAIL"]}, "failing: stage4 bfloat16 dA"),
    ({"comparisons": 32}, "32 of 64 comparisons"),
    ({"session_id": "20261205T000000Z-other"}, "belongs to session '20261205T000000Z-other'"),
    ({"device": {"device": "cuda:0", "gpu": "NVIDIA L4", "arch": "sm_89", "uuid": "GPU-x"}}, "kernel check ran on"),
    ({"extension": {"sha256": "f" * 64}}, "is not the one checked"),
    (None, "no install record"),
])
def test_mambavision_needs_this_sessions_passing_kernel_check(tmp_path, monkeypatch, changes, expected):
    """Codex P1: the passing check must be this session's, VM's and device's, with install exit 0, all
    comparisons, and the extension installed now; otherwise mambavision_t is a failure at kernel_check
    and the model is never built."""
    from promptshield.spike import run

    def never(*a, **k):
        raise AssertionError("build_model must not run without a passing kernel check")

    monkeypatch.setattr(run, "build_model", never)
    _passing_kernel_here(monkeypatch)
    if changes is not None:
        _record(tmp_path, **changes)
    assert run.main(_args(tmp_path, config="mambavision_t")) == 0
    part = _part(tmp_path, "mambavision_t")
    assert part["status"] == "failed" and part["stage"] == "kernel_check"
    assert part["error"].startswith("BackboneFailure: ") and expected in part["error"]


def test_mambavision_needs_the_in_run_check_to_pass(tmp_path, monkeypatch):
    from promptshield.spike import run

    monkeypatch.setattr(run, "build_model", lambda *a, **k: (_ for _ in ()).throw(AssertionError("built")))
    _record(tmp_path)
    _passing_kernel_here(monkeypatch, ok=False)
    assert run.main(_args(tmp_path, config="mambavision_t")) == 0
    part = _part(tmp_path, "mambavision_t")
    assert part["stage"] == "kernel_check" and "kernel check in the run did not pass" in part["error"]


def test_run_refuses_a_session_from_another_vm(tmp_path, monkeypatch):
    from promptshield.spike import run, session

    folder = _session(tmp_path)
    monkeypatch.setattr(session, "boot_id", lambda path=None: "another-boot")
    assert run.main(_args(tmp_path)) == 2
    assert not (folder / "part-resnet50.json").exists()


def test_run_records_nonfinite_loss_as_failure(tmp_path, monkeypatch):
    from promptshield.spike import run, update

    monkeypatch.setattr(run, "build_model", _tiny_build)
    real = update.accumulated_update
    monkeypatch.setattr(update, "accumulated_update", lambda *a, **k: (real(*a, **k), float("nan"))[1])
    assert run.main(_args(tmp_path)) == 0
    part = _part(tmp_path)
    assert part["status"] == "failed" and "non-finite" in part["error"]


def test_run_refuses_existing_part(tmp_path, monkeypatch):
    from promptshield.spike import run

    monkeypatch.setattr(run, "build_model", _tiny_build)
    folder = _session(tmp_path)
    (folder / "part-resnet50.json").write_text("keep")
    assert run.main(_args(tmp_path)) == 2
    assert (folder / "part-resnet50.json").read_text() == "keep"


def test_run_refuses_unknown_config_missing_dataset_and_no_session(tmp_path):
    from promptshield.spike import run

    args = _args(tmp_path)
    assert run.main([*args[:1], "vgg", *args[2:]]) == 2
    bad = list(args)
    bad[bad.index("--dataset") + 1] = str(tmp_path / "missing")
    assert run.main(bad) == 2
    bad = list(args)
    bad[bad.index("--session") + 1] = str(tmp_path / "not-a-session")
    assert run.main(bad) == 2
    assert not list(_session(tmp_path).glob("part-*.json"))


def test_run_refuses_a_stale_tree_without_verified_session_data(tmp_path, monkeypatch, capsys):
    """Codex re-check P1: a v1 tree left in a reused checkout is never measured. Without a data step,
    with a failed one, or with --dataset outside the verified folder, nothing runs and nothing is written."""
    from promptshield.spike import run, session

    monkeypatch.setattr(run, "build_model", _tiny_build)
    stale = _dataset(tmp_path / "checkout")  # a complete, readable v1 tree from an earlier session
    folder = session.start(tmp_path / "sessions", "cpu")
    args = ["--config", "resnet50", "--dataset", str(stale), "--session", str(folder), "--device", "cpu",
            "--spike-config", str(_small_config(tmp_path))]
    assert run.main(args) == 2 and "no 'data' step" in capsys.readouterr().err
    _data_step(folder, tmp_path / "fresh", 2)  # the archive check refused: nothing unpacked
    assert run.main(args) == 2 and "exited 2" in capsys.readouterr().err
    _data_step(folder, tmp_path / "fresh", 0)
    assert run.main(args) == 2 and "not inside this session's verified data folder" in capsys.readouterr().err
    assert not list(folder.glob("part-*.json"))
