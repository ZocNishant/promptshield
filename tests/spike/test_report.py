"""Task 7: merging the five parts with N, R_gpu, the Colab text and the VM uptime into spike.json."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fixtures import NAMES, part

from promptshield.spike import report


def _parts(tmp_path: Path, gpu="NVIDIA L4", skip=None, override=None) -> Path:
    folder = tmp_path / "parts"
    folder.mkdir()
    for name in NAMES:
        if name == skip:
            continue
        p = (override or {}).get(name) or part(name, gpu=gpu)
        (folder / f"part-{name}.json").write_text(json.dumps(p))
    return folder


def _uptime(tmp_path: Path, seconds: float = 5400.0) -> Path:
    path = tmp_path / "uptime"
    path.write_text(f"{seconds} 12345.6\n")
    return path


def _args(folder, uptime, out, n="301.5", r="1.96", text="Available: 301.5 compute units"):
    return ["--parts", str(folder), "--n-units", n, "--r-gpu", r, "--colab-text", text, "--out", str(out),
            "--uptime-file", str(uptime)]


def test_report_merges(tmp_path):
    folder = _parts(tmp_path)
    out = folder / "spike.json"
    assert report.main(_args(folder, _uptime(tmp_path), out)) == 0
    rep = json.loads(out.read_text())
    report.validate_report(rep)
    assert rep["gpu"] == "NVIDIA L4" and rep["l4"] == "measured" and rep["r_gpu_for"] == "NVIDIA L4"
    assert rep["n_units"] == 301.5 and rep["r_gpu"] == 1.96 and rep["spike_hours"] == 1.5
    assert set(rep["configs"]) == set(NAMES) and rep["spike_config"]["updates"] == 9564


def test_l4_flag():
    assert report.l4_status("NVIDIA L4") == "measured"
    assert report.l4_status("NVIDIA RTX PRO 6000 Blackwell Server Edition") == "unmeasured"
    assert report.l4_status("NVIDIA L40S") == "unmeasured"


@pytest.mark.parametrize("change", [
    {"n": "0"}, {"n": "-1"}, {"r": "-1"}, {"r": "nan"}, {"n": "inf"}, {"n": ""}, {"text": "  "}])
def test_report_refuses_bad_n_r_text(tmp_path, change):
    folder = _parts(tmp_path)
    out = folder / "spike.json"
    assert report.main(_args(folder, _uptime(tmp_path), out, **change)) == 2
    assert not out.exists()


def test_report_refuses_missing_part(tmp_path):
    folder = _parts(tmp_path, skip="deit_s16")
    assert report.main(_args(folder, _uptime(tmp_path), folder / "spike.json")) == 2
    assert not (folder / "spike.json").exists()


def test_report_refuses_mislabelled_part(tmp_path):
    folder = _parts(tmp_path, override={"deit_s16": part("resnet50")})
    assert report.main(_args(folder, _uptime(tmp_path), folder / "spike.json")) == 2


def test_report_refuses_mixed_gpus(tmp_path):
    folder = _parts(tmp_path, override={"deit_s16": part("deit_s16", gpu="NVIDIA L4"),
                                        "resnet50": part("resnet50", gpu="NVIDIA A100")})
    assert report.main(_args(folder, _uptime(tmp_path), folder / "spike.json")) == 2


def test_report_refuses_existing_output_and_missing_uptime(tmp_path):
    folder = _parts(tmp_path)
    out = folder / "spike.json"
    out.write_text("keep")
    assert report.main(_args(folder, _uptime(tmp_path), out)) == 2
    assert out.read_text() == "keep"
    assert report.main(_args(folder, tmp_path / "no-uptime", folder / "other.json")) == 2


def test_report_adds_prior_spike_hours(tmp_path):
    """A re-run on a new VM counts the earlier sessions too (DECISIONS 2026-12-05)."""
    folder = _parts(tmp_path)
    out = tmp_path / "spike.json"
    assert report.main(_args(folder, _uptime(tmp_path, 1800.0), out) + ["--prior-spike-hours", "0.149"]) == 0
    rep = json.loads(out.read_text())
    assert rep["spike_hours"] == pytest.approx(0.649) and rep["prior_spike_hours"] == 0.149
    assert "plus 0.149 h from earlier spike sessions" in rep["spike_hours_source"]


@pytest.mark.parametrize("bad", ["-1", "nan", "inf", "x"])
def test_report_refuses_bad_prior_spike_hours(tmp_path, bad):
    out = tmp_path / "spike.json"
    assert report.main(_args(_parts(tmp_path), _uptime(tmp_path), out) + ["--prior-spike-hours", bad]) == 2
    assert not out.exists()
