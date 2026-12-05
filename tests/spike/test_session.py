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
    dest = tmp_path / "out" / folder.name
    assert _data(folder, *_zip(tmp_path), tmp_path / "data") == 0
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



def _zip(tmp_path, name="v1/manifest.jsonl"):
    import hashlib
    import zipfile

    path = tmp_path / "drive" / "v1.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(name, "{}\n")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _data(folder, archive, sha, root):
    return session.main(["data", "--session", str(folder), "--zip", str(archive), "--sha256", sha,
                         "--root", str(root)])


def test_data_unpacks_into_a_fresh_session_folder_and_is_recorded(tmp_path):
    """Codex re-check P1: verified data goes into <root>/<session id>/, and the step is in the ledger."""
    folder = session.start(tmp_path / "s", "cpu")
    archive, sha = _zip(tmp_path)
    root = tmp_path / "data" / "sessions"
    assert _data(folder, archive, sha, root) == 0
    dest = (root / folder.name).resolve()
    assert (dest / "v1/manifest.jsonl").is_file()
    rec = session.steps(folder)["data"]
    assert rec["exit_code"] == 0 and rec["data_dir"] == str(dest) and rec["archive_sha256"] == sha
    assert session.require_data(folder, dest / "v1") == dest
    assert _data(folder, archive, sha, root) == 2  # the folder exists: never reused


def test_data_refusal_with_a_stale_tree_present_blocks_measurement_and_export(tmp_path, capsys):
    """A wrong archive is refused (exit 2, nothing unpacked) and recorded. The stale tree beside it, from a
    reused checkout, is never accepted for measurement, and the export refuses."""
    stale = tmp_path / "data" / "generated" / "v1"
    stale.mkdir(parents=True)
    (stale / "manifest.jsonl").write_text("{}\n")
    folder = session.start(tmp_path / "s", "cpu")
    archive, _ = _zip(tmp_path)
    root = tmp_path / "data" / "sessions"
    assert _data(folder, archive, "0" * 64, root) == 2
    assert session.steps(folder)["data"]["exit_code"] == 2 and not any((root / folder.name).rglob("*.jsonl"))
    for dataset in (stale, root / folder.name / "v1"):
        with pytest.raises(session.SessionError, match="exited 2"):
            session.require_data(folder, dataset)
    assert _data(folder, archive, "0" * 64, tmp_path / "other-root") == 2  # the step ran: start a new session
    capsys.readouterr()
    _step(folder, "install", 0)
    _step(folder, "run-resnet50", 0)
    (folder / "spike.json").write_text("{}")
    assert _export(folder, tmp_path / "d") == 2
    assert "step 'data' exited 2" in capsys.readouterr().err and not (tmp_path / "d").exists()


def test_data_is_only_recorded_by_the_data_command(tmp_path, capsys):
    folder = session.start(tmp_path / "s", "cpu")
    assert session.main(["step", "--session", str(folder), "--name", "data", "--", sys.executable, "-c", "0"]) == 2
    assert "only by 'session data'" in capsys.readouterr().err and session.steps(folder) == {}
    with pytest.raises(session.SessionError, match="no 'data' step"):
        session.require_data(folder, tmp_path)


def test_step_refuses_a_session_from_another_vm_before_running(tmp_path, monkeypatch, capsys):
    """Codex re-check P2: a foreign session runs nothing and gets no ledger line."""
    folder = session.start(tmp_path / "s", "cpu")
    monkeypatch.setattr(session, "boot_id", lambda path=None: "another-vm")
    marker = tmp_path / "ran"
    code = session.main(["step", "--session", str(folder), "--name", "x", "--", sys.executable, "-c",
                         f"open({str(marker)!r}, 'w')"])
    assert code == 2 and "another VM" in capsys.readouterr().err
    assert not marker.exists() and not (folder / "steps.jsonl").exists()


def _ready(tmp_path):
    folder = session.start(tmp_path / "s", "cpu")
    archive, sha = _zip(tmp_path)
    assert _data(folder, archive, sha, tmp_path / "data") == 0
    _step(folder, "install", 0)
    _step(folder, "run-resnet50", 0)
    (folder / "spike.json").write_text("{}")
    return folder


def test_export_is_staged_and_promoted_last(tmp_path, monkeypatch):
    """Codex re-check P2: an interrupted copy leaves only a hidden staging folder; the destination appears
    only complete, so a retry isn't refused by a partial export."""
    folder = _ready(tmp_path)
    dest = tmp_path / "drive" / "results" / folder.name
    real = session.shutil.copytree

    def interrupted(src, dst, **k):
        real(src, dst, **k)
        (dst / "spike.json").unlink()
        raise OSError("Drive disconnected")

    monkeypatch.setattr(session.shutil, "copytree", interrupted)
    with pytest.raises(OSError, match="Drive disconnected"):
        session.export(folder, dest, {"install": {0, 1}}, ["spike.json"])
    assert not dest.exists() and [p.name.startswith(f".{folder.name}.partial-") for p in dest.parent.iterdir()] == [True]
    monkeypatch.setattr(session.shutil, "copytree", real)
    assert _export(folder, dest) == 0
    assert (dest / "spike.json").exists() and session._digests(dest) == session._digests(folder)


def test_export_refuses_a_staged_copy_that_differs(tmp_path, monkeypatch):
    folder = _ready(tmp_path)
    dest = tmp_path / "out" / folder.name
    real = session.shutil.copytree

    def corrupt(src, dst, **k):
        real(src, dst, **k)
        (dst / "spike.json").write_text("changed")

    monkeypatch.setattr(session.shutil, "copytree", corrupt)
    with pytest.raises(session.SessionError, match="doesn't match"):
        session.export(folder, dest, {}, ["spike.json"])
    assert not dest.exists() and [p.name.startswith(f".{folder.name}.partial-") for p in dest.parent.iterdir()] == [True]
