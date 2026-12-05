"""Sessions (Codex P1, 2026-12-05): a fresh folder per VM, every step's exit code recorded, and an export
that refuses a refused or crashed step, a missing output, a part from another session, or another VM.
Pure Python."""

import json
import sys

import pytest

from promptshield.spike import session


def test_start_makes_a_new_empty_folder_each_time(tmp_path):
    a = session.start(tmp_path / "s", "cpu")
    b = session.start(tmp_path / "s", "cpu")
    assert a != b and sorted(p.name for p in a.iterdir()) == ["session.json"]
    rec = session.load(a)
    assert rec["session_id"] == a.name and rec["device"] == {"device": "cpu", "gpu": "cpu"}
    assert len(rec["git"]["commit"]) == 40


def test_load_refuses_a_non_session_or_renamed_folder(tmp_path):
    with pytest.raises(session.SessionError):
        session.load(tmp_path)
    a = session.start(tmp_path / "s", "cpu")
    moved = a.rename(tmp_path / "s" / "renamed")
    with pytest.raises(session.SessionError, match="isn't its session id"):
        session.load(moved)


def test_verify_here_refuses_another_vm_or_device(tmp_path, monkeypatch):
    sess = session.load(session.start(tmp_path / "s", "cpu"))
    session.verify_here(sess, {"device": "cpu", "gpu": "cpu"})
    with pytest.raises(session.SessionError, match="another device|was started on"):
        session.verify_here(sess, {"device": "cuda:0", "gpu": "NVIDIA L4", "arch": "sm_89", "uuid": "GPU-1"})
    monkeypatch.setattr(session, "boot_id", lambda path=None: "another-vm")
    with pytest.raises(session.SessionError, match="another VM"):
        session.verify_here(sess)


def _step(folder, name, code):
    return session.main(["step", "--session", str(folder), "--name", name, "--",
                         sys.executable, "-c", f"raise SystemExit({code})"])


def _part(folder, name, sid):
    (folder / f"part-{name}.json").write_text(json.dumps({"config": name, "session": {"session_id": sid}}))


def _export(folder, dest, *extra):
    return session.main(["export", "--session", str(folder), "--dest", str(dest),
                         "--require", "install:0,1", "--require", "run-resnet50:0", "--file", "spike.json", *extra])


def test_export_requires_recorded_steps_files_and_own_parts(tmp_path, capsys):
    folder = session.start(tmp_path / "s", "cpu")
    dest = tmp_path / "drive" / folder.name
    assert _step(folder, "install", 1) == 1  # a recorded failure: allowed for install
    assert _step(folder, "run-resnet50", 2) == 2  # a refusal
    _part(folder, "resnet50", folder.name)
    (folder / "spike.json").write_text("{}")
    assert _export(folder, dest) == 2 and not dest.exists()
    assert "exited 2 (allowed [0])" in capsys.readouterr().err
    assert _step(folder, "run-resnet50", 0) == 0  # the last record of a step counts
    _part(folder, "deit_s16", "20261201T000000Z-oldoldol")  # a stale part
    assert _export(folder, dest) == 2 and "part-deit_s16.json is not from this session" in capsys.readouterr().err
    (folder / "part-deit_s16.json").unlink()
    assert _export(folder, dest) == 0 and (dest / "spike.json").exists() and (dest / "steps.jsonl").exists()
    assert _export(folder, dest) == 2  # never overwritten


def test_export_refuses_missing_step_or_file(tmp_path, capsys):
    folder = session.start(tmp_path / "s", "cpu")
    assert _export(folder, tmp_path / "d") == 2
    err = capsys.readouterr().err
    assert "step 'install' never ran" in err and "spike.json is missing" in err


def test_export_refuses_on_another_vm(tmp_path, monkeypatch, capsys):
    folder = session.start(tmp_path / "s", "cpu")
    _step(folder, "install", 0)
    _step(folder, "run-resnet50", 0)
    (folder / "spike.json").write_text("{}")
    monkeypatch.setattr(session, "boot_id", lambda path=None: "another-vm")
    assert _export(folder, tmp_path / "d") == 2 and "another VM" in capsys.readouterr().err


def test_step_records_the_command_and_exit_code(tmp_path):
    folder = session.start(tmp_path / "s", "cpu")
    assert _step(folder, "x", 3) == 3
    (rec,) = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
    assert rec["name"] == "x" and rec["exit_code"] == 3 and rec["cmd"][0] == sys.executable
