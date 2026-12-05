"""Task 7: merging a session's parts (and a prior report's) with N, R_gpu, the Colab text and the VM uptime
into spike.json. Sessions on different GPU types merge (DECISIONS 2026-12-05, any supported Colab GPU);
fresh parts must carry the session's id and one workload (Codex P2)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fixtures import NAMES, part
from fixtures import report as fixture_report

from promptshield.spike import report
from promptshield.spike.configs import SpikeInputError

G4 = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
A100 = "NVIDIA A100-SXM4-40GB"
L4 = "NVIDIA L4"
COMMIT = "c" * 40
WORK = {"git": {"commit": COMMIT, "dirty": False}, "dataset_manifest_sha256": "d" * 64, "spike_config_sha256": "s" * 64}


def _session(tmp_path: Path, gpu: str = L4, sid: str = "20261205T120000Z-0000aaaa") -> tuple[Path, dict]:
    folder = tmp_path / "sessions" / sid
    folder.mkdir(parents=True)
    sess = {"session_id": sid, "boot_id": None, "started_at": "2026-12-05T12:00:00+00:00",
            "device": {"device": "cuda:0", "gpu": gpu, "arch": "sm_89", "uuid": "GPU-1"},
            "git": {"commit": COMMIT, "dirty": False}}
    (folder / "session.json").write_text(json.dumps(sess))
    return folder, sess


def _fresh(folder: Path, sess: dict, names=NAMES, **kw) -> None:
    for name in names:
        p = part(name, gpu=sess["device"]["gpu"], **kw)
        p["session"] = {"session_id": sess["session_id"], "boot_id": sess["boot_id"]}
        p["workload"] = dict(WORK)
        (folder / f"part-{name}.json").write_text(json.dumps(p))


def _uptime(tmp_path: Path, seconds: float = 5400.0) -> Path:
    path = tmp_path / "uptime"
    path.write_text(f"{seconds} 12345.6\n")
    return path


def _args(folder, uptime, n="301.5", r="1.96", text="Available: 301.5 compute units"):
    return ["--session", str(folder), "--n-units", n, "--r-gpu", r, "--colab-text", text,
            "--uptime-file", str(uptime)]


def test_report_merges_one_session(tmp_path):
    folder, sess = _session(tmp_path)
    _fresh(folder, sess)
    assert report.main(_args(folder, _uptime(tmp_path))) == 0
    rep = json.loads((folder / "spike.json").read_text())
    report.validate_report(rep)
    assert rep["schema"] == "step4a-spike/2" and rep["n_units"] == 301.5 and rep["prior_report_sha256"] is None
    (s,) = rep["sessions"]
    assert s["session_id"] == sess["session_id"] and s["gpu"] == L4 and s["r_gpu"] == 1.96 and s["hours"] == 1.5
    assert s["configs"] == list(NAMES)
    assert rep["spike_units"] == pytest.approx(1.5 * 1.96) and rep["spike_config"]["updates"] == 9564


@pytest.mark.parametrize("change", [
    {"n": "0"}, {"n": "-1"}, {"r": "-1"}, {"r": "nan"}, {"n": "inf"}, {"n": ""}, {"text": "  "}])
def test_report_refuses_bad_n_r_text(tmp_path, change):
    folder, sess = _session(tmp_path)
    _fresh(folder, sess)
    assert report.main(_args(folder, _uptime(tmp_path), **change)) == 2
    assert not (folder / "spike.json").exists()


def test_report_refuses_missing_part_without_prior(tmp_path):
    folder, sess = _session(tmp_path)
    _fresh(folder, sess, names=[n for n in NAMES if n != "deit_s16"])
    assert report.main(_args(folder, _uptime(tmp_path))) == 2
    assert not (folder / "spike.json").exists()


def test_report_refuses_a_part_from_another_session(tmp_path, capsys):
    """Codex P2: a part in the folder that isn't this session's (a stale copy, another VM) is refused;
    earlier parts come only through --prior-report."""
    folder, sess = _session(tmp_path)
    _fresh(folder, sess)
    stale = json.loads((folder / "part-resnet50.json").read_text())
    stale["session"] = {"session_id": "20261204T000000Z-ffffffff", "boot_id": None}
    (folder / "part-resnet50.json").write_text(json.dumps(stale))
    assert report.main(_args(folder, _uptime(tmp_path))) == 2
    assert "not from session" in capsys.readouterr().err
    del stale["session"]  # a legacy part without a session id
    (folder / "part-resnet50.json").write_text(json.dumps(stale))
    assert report.main(_args(folder, _uptime(tmp_path))) == 2


def test_report_refuses_mixed_workloads_or_another_commit(tmp_path, capsys):
    folder, sess = _session(tmp_path)
    _fresh(folder, sess)
    p = json.loads((folder / "part-deit_s16.json").read_text())
    p["workload"] = {**WORK, "dataset_manifest_sha256": "0" * 64}
    (folder / "part-deit_s16.json").write_text(json.dumps(p))
    assert report.main(_args(folder, _uptime(tmp_path))) == 2
    assert "different workloads" in capsys.readouterr().err
    other = {**WORK, "git": {"commit": "a" * 40, "dirty": False}}
    for name in NAMES:
        p = json.loads((folder / f"part-{name}.json").read_text())
        p["workload"] = other
        (folder / f"part-{name}.json").write_text(json.dumps(p))
    assert report.main(_args(folder, _uptime(tmp_path))) == 2
    assert "the session started at" in capsys.readouterr().err


def test_report_refuses_another_vm_existing_output_and_missing_uptime(tmp_path, monkeypatch):
    from promptshield.spike import session

    folder, sess = _session(tmp_path)
    _fresh(folder, sess)
    assert report.main(_args(folder, tmp_path / "no-uptime")) == 2
    monkeypatch.setattr(session, "boot_id", lambda path=None: "another-vm")
    assert report.main(_args(folder, _uptime(tmp_path))) == 2
    monkeypatch.undo()
    (folder / "spike.json").write_text("keep")
    assert report.main(_args(folder, _uptime(tmp_path))) == 2
    assert (folder / "spike.json").read_text() == "keep"


def _first_report(tmp_path) -> Path:
    """The first spike's v1 report: four parts ok and mambavision_t failed, on a G4 at 12.35/h."""
    parts = {name: part(name, gpu=G4) for name in NAMES}
    parts["mambavision_t"] = part("mambavision_t", gpu=G4, status="failed")
    path = tmp_path / "first.json"
    path.write_text(json.dumps(fixture_report(parts, n=283.25, r=12.35, spike_hours=0.149, gpu=G4)))
    return path


def test_rerun_on_another_gpu_carries_the_prior_parts_explicitly(tmp_path):
    """The MambaVision re-run on an A100 is the only fresh part; the four G4 parts come from the prior
    report, keep its session and rate, and the prior report's SHA-256 is recorded."""
    import hashlib

    first = _first_report(tmp_path)
    folder, sess = _session(tmp_path, gpu=A100)
    _fresh(folder, sess, names=["mambavision_t"])
    args = _args(folder, _uptime(tmp_path, 1800.0), n="283.25", r="5.0", text="A100 page")
    assert report.main([*args, "--prior-report", str(first)]) == 0
    rep = json.loads((folder / "spike.json").read_text())
    assert [(s["gpu"], s["r_gpu"], s["configs"]) for s in rep["sessions"]] == [
        (G4, 12.35, ["deit_s16", "resnet50", "resnet50_kan", "resnet50_mlp"]), (A100, 5.0, ["mambavision_t"])]
    assert rep["sessions"][1]["session_id"] == sess["session_id"] and "session_id" not in rep["sessions"][0]
    assert rep["prior_report_sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
    assert rep["spike_units"] == pytest.approx(0.149 * 12.35 + 0.5 * 5.0)
    assert report.normalize(rep) == rep


def test_the_committed_rerun_report_can_be_the_prior(tmp_path):
    prior = Path(__file__).resolve().parents[2] / "results/step-4/spike-rerun/spike.json"
    folder, sess = _session(tmp_path, gpu=A100)
    _fresh(folder, sess, names=["mambavision_t"])
    fresh = json.loads((folder / "part-mambavision_t.json").read_text())
    fresh["spike_config"] = json.loads(prior.read_text())["spike_config"]
    (folder / "part-mambavision_t.json").write_text(json.dumps(fresh))
    args = _args(folder, _uptime(tmp_path, 600.0), n="283.25", r="5.0", text="A100 page")
    assert report.main([*args, "--prior-report", str(prior)]) == 0
    rep = json.loads((folder / "spike.json").read_text())
    assert [s["gpu"] for s in rep["sessions"]] == [G4, L4, A100]
    assert rep["sessions"][1]["configs"] == []  # the L4 session's hours still count; its part is replaced


def test_rerun_refuses_a_different_n(tmp_path):
    first = _first_report(tmp_path)
    folder, sess = _session(tmp_path, gpu=A100)
    _fresh(folder, sess, names=["mambavision_t"])
    assert report.main([*_args(folder, _uptime(tmp_path), n="300"), "--prior-report", str(first)]) == 2
    assert not (folder / "spike.json").exists()


def test_validate_refuses_a_part_on_another_gpu_than_its_session():
    rep = report.normalize(fixture_report(gpu=G4))
    rep["configs"]["deit_s16"]["environment"]["gpu"] = A100
    with pytest.raises(SpikeInputError, match="its session's GPU"):
        report.validate_report(rep)


def test_v1_report_is_read_as_one_session():
    rep = report.normalize(fixture_report(n=283.25, r=12.35, spike_hours=0.149, gpu=G4))
    assert rep["sessions"] == [{"gpu": G4, "r_gpu": 12.35, "colab_text": "Available: 301 compute units",
                                "hours": 0.149, "configs": sorted(NAMES)}]
    assert rep["spike_units"] == pytest.approx(0.149 * 12.35)


def test_committed_reports_still_read():
    root = Path(__file__).resolve().parents[2] / "results/step-4"
    first = report.normalize(json.loads((root / "spike/spike.json").read_text(encoding="utf-8")))
    assert len(first["sessions"]) == 1 and first["sessions"][0]["r_gpu"] == 12.35
    rerun = report.normalize(json.loads((root / "spike-rerun/spike.json").read_text(encoding="utf-8")))
    assert [s["r_gpu"] for s in rerun["sessions"]] == [12.35, 2.73]
