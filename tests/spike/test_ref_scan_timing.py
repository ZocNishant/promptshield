"""The reference-scan timing (a data point only, DECISIONS 2026-12-05): every mixer is pointed at the
counted reference scan, the timing runs, and a failure is written as a result."""

import json
import sys
import types

import pytest

pytestmark = pytest.mark.ml

_MIXER_SOURCE = '''
import torch
from torch import nn


def selective_scan_fn(*args, **kwargs):
    raise AssertionError("the kernel stand-in must not be called")


class MambaVisionMixer(nn.Module):
    """Calls the module-level selective_scan_fn at call time, as the MambaVision remote code does."""

    def __init__(self, c):
        super().__init__()
        self.A = nn.Parameter(-0.5 * torch.ones(c, 2))
        self.D = nn.Parameter(torch.ones(c))

    def forward(self, x):
        b, c = x.shape[:2]
        u = x.mean(dim=(2, 3))[..., None].expand(b, c, 4).contiguous()
        bc = torch.ones(b, 2, 4, dtype=x.dtype)
        y = selective_scan_fn(u, torch.full_like(u, 0.1), self.A, bc, bc, self.D, z=None, delta_bias=None,
                              delta_softplus=True, return_last_state=None)
        return x + y.mean(-1)[..., None, None]
'''


def _fake_remote_module(monkeypatch):
    mod = types.ModuleType("fake_mambavision_remote")
    exec(compile(_MIXER_SOURCE, "fake_mambavision_remote", "exec"), mod.__dict__)  # noqa: S102 - test fixture
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    return mod


def _tiny_mamba_build(mod):
    def build(name, *, pretrained, cfg):
        import torch
        from torch import nn

        from promptshield.models.heads import ImageHead, PatchHead, TwoHeadModel

        assert name == "mambavision_t"
        torch.manual_seed(0)
        backbone = nn.Sequential(nn.AdaptiveAvgPool2d((25, 40)), nn.Conv2d(3, 4, 1), mod.MambaVisionMixer(4))
        return TwoHeadModel(backbone, ImageHead(4), PatchHead(4)), {"backbone_info": {"source": "test"}}

    return build


def _small_config(tmp_path):
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    data = json.loads((repo / "configs/step4/spike.json").read_text(encoding="utf-8"))
    data.update(warmup=1, timed=2, e2e_timed=2, num_workers=0)
    path = tmp_path / "spike.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_use_reference_scan_patches_every_mixer_module(monkeypatch):
    import torch

    from promptshield.spike import ref_scan_timing

    mod = _fake_remote_module(monkeypatch)
    model = torch.nn.Sequential(mod.MambaVisionMixer(3), mod.MambaVisionMixer(3))
    counter = ref_scan_timing.use_reference_scan(model)
    model(torch.rand(2, 3, 5, 5))
    assert counter == {"calls": 2, "mixers": 2}
    with pytest.raises(RuntimeError, match="no MambaVisionMixer"):
        ref_scan_timing.use_reference_scan(torch.nn.Linear(2, 2))


def test_ref_scan_timing_writes_the_data_point(tmp_path, monkeypatch):
    from promptshield.spike import ref_scan_timing

    mod = _fake_remote_module(monkeypatch)
    monkeypatch.setattr(ref_scan_timing, "build_model", _tiny_mamba_build(mod))
    monkeypatch.setattr(ref_scan_timing, "ensure_importable", lambda: "stub")
    from promptshield.spike import session

    folder = session.start(tmp_path / "sessions", "cpu")
    out = folder / "ref-scan-timing.json"
    args = ["--session", str(folder), "--device", "cpu", "--spike-config", str(_small_config(tmp_path)),
            "--r-gpu", "5.0"]
    assert ref_scan_timing.main(args) == 0
    rec = json.loads(out.read_text())
    assert rec["session"]["session_id"] == folder.name
    assert rec["r_gpu"] == 5.0 and rec["environment"]["gpu"] == "cpu"
    assert rec["units_per_update"] == pytest.approx(rec["gpu_update"]["mean_s"] / 3600 * 5.0)
    assert rec["status"] == "ok" and rec["stage"] == "done" and rec["mamba_ssm_source"] == "stub"
    assert rec["micro_pairs"] == 8 and len(rec["gpu_update"]["times_s"]) == 2
    assert rec["reference_scan_calls_per_update"] == 1 and rec["mixers"] == 1  # one 8-pair micro-batch, one mixer
    assert "data point only" in rec["what"]
    assert ref_scan_timing.main(args) == 2  # never overwritten


def test_ref_scan_timing_records_failure(tmp_path, monkeypatch):
    from promptshield.spike import ref_scan_timing

    def boom(name, *, pretrained, cfg):
        raise RuntimeError("OOM at 1 pair")

    monkeypatch.setattr(ref_scan_timing, "build_model", boom)
    monkeypatch.setattr(ref_scan_timing, "ensure_importable", lambda: "stub")
    from promptshield.spike import session

    folder = session.start(tmp_path / "sessions", "cpu")
    assert ref_scan_timing.main(["--session", str(folder), "--device", "cpu",
                                 "--spike-config", str(_small_config(tmp_path))]) == 0
    rec = json.loads((folder / "ref-scan-timing.json").read_text())
    assert rec["status"] == "failed" and rec["stage"] == "build" and rec["error"] == "RuntimeError: OOM at 1 pair"
