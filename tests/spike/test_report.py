"""Task 7: merging the five parts with N, R_gpu, the Colab text and the VM uptime into spike.json; sessions
on different GPU types merge (DECISIONS 2026-12-05, any supported Colab GPU)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fixtures import NAMES, part
from fixtures import report as fixture_report

from promptshield.spike import report
from promptshield.spike.configs import SpikeInputError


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
    assert rep["schema"] == "step4a-spike/2" and rep["n_units"] == 301.5
    assert rep["sessions"] == [{"gpu": "NVIDIA L4", "r_gpu": 1.96, "colab_text": "Available: 301.5 compute units",
                                "hours": 1.5, "configs": list(NAMES)}]
    assert rep["spike_hours"] == 1.5 and rep["spike_units"] == pytest.approx(1.5 * 1.96)
    assert set(rep["configs"]) == set(NAMES) and rep["spike_config"]["updates"] == 9564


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


def test_one_session_without_prior_report_is_one_gpu(tmp_path, capsys):
    """Parts measured in one session come from that VM's one GPU; parts of other sessions need their report."""
    folder = _parts(tmp_path, override={"resnet50": part("resnet50", gpu="NVIDIA A100-SXM4-40GB")})
    assert report.main(_args(folder, _uptime(tmp_path), folder / "spike.json")) == 2
    assert "need --prior-report" in capsys.readouterr().err


def test_report_refuses_existing_output_and_missing_uptime(tmp_path):
    folder = _parts(tmp_path)
    out = folder / "spike.json"
    out.write_text("keep")
    assert report.main(_args(folder, _uptime(tmp_path), out)) == 2
    assert out.read_text() == "keep"
    assert report.main(_args(folder, tmp_path / "no-uptime", folder / "other.json")) == 2


G4 = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
A100 = "NVIDIA A100-SXM4-40GB"


def _first_report(tmp_path) -> tuple[Path, dict]:
    """The first spike's v1 report: four parts ok and mambavision_t failed, on a G4 at 12.35/h."""
    parts = {name: part(name, gpu=G4) for name in NAMES}
    parts["mambavision_t"] = part("mambavision_t", gpu=G4, status="failed")
    rep = fixture_report(parts, n=283.25, r=12.35, spike_hours=0.149, gpu=G4)
    path = tmp_path / "first.json"
    path.write_text(json.dumps(rep))
    return path, parts


def test_rerun_on_another_gpu_merges_with_its_own_rate(tmp_path):
    """The MambaVision re-run on an A100 merges with the four G4 parts; each keeps its GPU and rate, and
    the spike's units are each session's hours at its own rate."""
    first, parts = _first_report(tmp_path)
    folder = tmp_path / "rerun"
    folder.mkdir()
    for name in NAMES:
        p = part(name, gpu=A100) if name == "mambavision_t" else parts[name]
        (folder / f"part-{name}.json").write_text(json.dumps(p))
    out = tmp_path / "spike.json"
    args = _args(folder, _uptime(tmp_path, 1800.0), out, n="283.25", r="5.0", text="A100 page")
    assert report.main([*args, "--prior-report", str(first)]) == 0
    rep = json.loads(out.read_text())
    assert [(s["gpu"], s["r_gpu"], s["configs"]) for s in rep["sessions"]] == [
        (G4, 12.35, ["deit_s16", "resnet50", "resnet50_kan", "resnet50_mlp"]), (A100, 5.0, ["mambavision_t"])]
    assert rep["sessions"][0]["colab_text"] == "Available: 301 compute units"
    assert rep["spike_hours"] == pytest.approx(0.649)
    assert rep["spike_units"] == pytest.approx(0.149 * 12.35 + 0.5 * 5.0)
    assert report.session_of(rep)["mambavision_t"]["gpu"] == A100
    assert report.normalize(rep) == rep


def test_rerun_refuses_a_different_n_or_nothing_new(tmp_path):
    first, parts = _first_report(tmp_path)
    folder = tmp_path / "rerun"
    folder.mkdir()
    for name in NAMES:
        (folder / f"part-{name}.json").write_text(json.dumps(parts[name]))
    args = _args(folder, _uptime(tmp_path), tmp_path / "a.json", n="283.25")
    assert report.main([*args, "--prior-report", str(first)]) == 2  # every part is the prior report's
    (folder / "part-mambavision_t.json").write_text(json.dumps(part("mambavision_t", gpu=A100)))
    args = _args(folder, _uptime(tmp_path), tmp_path / "b.json", n="300")
    assert report.main([*args, "--prior-report", str(first)]) == 2
    assert not (tmp_path / "a.json").exists() and not (tmp_path / "b.json").exists()


def test_validate_refuses_a_part_on_another_gpu_than_its_session(tmp_path):
    rep = report.normalize(fixture_report(gpu=G4))
    rep["configs"]["deit_s16"]["environment"]["gpu"] = A100
    with pytest.raises(SpikeInputError, match="its session's GPU"):
        report.validate_report(rep)


def test_v1_report_is_read_as_one_session():
    rep = report.normalize(fixture_report(n=283.25, r=12.35, spike_hours=0.149, gpu=G4))
    assert rep["sessions"] == [{"gpu": G4, "r_gpu": 12.35, "colab_text": "Available: 301 compute units",
                                "hours": 0.149, "configs": sorted(NAMES)}]
    assert rep["spike_units"] == pytest.approx(0.149 * 12.35)


def test_committed_first_spike_report_still_reads():
    path = Path(__file__).resolve().parents[2] / "results/step-4/spike/spike.json"
    rep = report.normalize(json.loads(path.read_text(encoding="utf-8")))
    assert len(rep["sessions"]) == 1 and rep["sessions"][0]["r_gpu"] == 12.35
