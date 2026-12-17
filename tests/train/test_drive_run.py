"""A student run's Drive folder (DECISIONS: no mid-run resume): an unfinished folder is never reused, and
DONE.json is written last, only after every output is copied and its SHA-256 verified."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from promptshield.train import drive_run as dr


def _outputs(root: Path) -> tuple[Path, Path]:
    results, ckpt = root / "results", root / "checkpoints"
    results.mkdir(parents=True)
    ckpt.mkdir(parents=True)
    weights = b"weights" * 100
    (ckpt / "model.pt").write_bytes(weights)
    (ckpt / "train_log.jsonl").write_text('{"update": 1}\n')
    (ckpt / "patch_grids-val.npz").write_bytes(b"grids")
    (results / "predictions-val.jsonl").write_text('{"kind": "header"}\n')
    (results / "val_threshold.json").write_text("{}")
    (results / "run.json").write_text(json.dumps({"checkpoint_sha256": hashlib.sha256(weights).hexdigest()}))
    (results / ".lock").write_text("pid=1")
    return results, ckpt


def test_finish_copies_verifies_and_writes_done_last(tmp_path):
    results, ckpt = _outputs(tmp_path / "vm")
    run_dir = tmp_path / "drive" / "hard"
    done = dr.finish(run_dir, results, ckpt)
    assert sorted(done["files"]) == ["checkpoints/model.pt", "checkpoints/patch_grids-val.npz",
                                     "checkpoints/train_log.jsonl", "results/predictions-val.jsonl",
                                     "results/run.json", "results/val_threshold.json"]
    assert not (run_dir / "results" / ".lock").exists()
    assert dr.verified_done(run_dir) == done
    assert not list(run_dir.glob(".tmp-*"))
    with pytest.raises(dr.RunFolderRefused, match="already exists"):
        dr.finish(run_dir, results, ckpt)


def test_done_is_not_written_when_a_copy_differs(tmp_path, monkeypatch):
    results, ckpt = _outputs(tmp_path / "vm")
    run_dir = tmp_path / "drive" / "hard"
    real = shutil.copyfile

    def torn(src, dst):
        real(src, dst)
        if Path(dst).name == "model.pt":
            Path(dst).write_bytes(Path(dst).read_bytes()[:-1])  # a disconnect mid-copy

    monkeypatch.setattr(dr.shutil, "copyfile", torn)
    with pytest.raises(dr.RunFolderRefused, match="differs"):
        dr.finish(run_dir, results, ckpt)
    assert not (run_dir / dr.DONE).exists() and dr.verified_done(run_dir) is None


@pytest.mark.parametrize("missing", ["results/predictions-val.jsonl", "results/val_threshold.json", "results/run.json",
                                     "checkpoints/model.pt", "checkpoints/train_log.jsonl"])
def test_finish_requires_every_output(tmp_path, missing):
    _outputs(tmp_path / "vm")
    (tmp_path / "vm" / missing).unlink()
    with pytest.raises(dr.RunFolderRefused, match="missing output"):
        dr.finish(tmp_path / "drive" / "hard", tmp_path / "vm" / "results", tmp_path / "vm" / "checkpoints")
    assert not (tmp_path / "drive" / "hard" / dr.DONE).exists()


def test_finish_refuses_weights_that_are_not_run_json_s(tmp_path):
    results, ckpt = _outputs(tmp_path / "vm")
    (ckpt / "model.pt").write_bytes(b"other weights")
    with pytest.raises(dr.RunFolderRefused, match="not the weights"):
        dr.finish(tmp_path / "drive" / "hard", results, ckpt)


def test_prepare_with_no_folder_starts_fresh(tmp_path):
    assert dr.prepare(tmp_path / "hard", "20261217T000000Z") is None


@pytest.mark.parametrize("state", ["no_done", "torn_done", "file_changed", "file_missing"])
def test_prepare_moves_an_unfinished_run_aside(tmp_path, state):
    results, ckpt = _outputs(tmp_path / "vm")
    run_dir = tmp_path / "drive" / "hard"
    if state == "no_done":  # a disconnect during the copy: some files, no marker
        (run_dir / "results").mkdir(parents=True)
        (run_dir / "results" / "run.json").write_text("{}")
    else:
        dr.finish(run_dir, results, ckpt)
        if state == "torn_done":
            (run_dir / dr.DONE).write_text('{"format": "promptshield-student')
        elif state == "file_changed":
            (run_dir / "checkpoints" / "model.pt").write_bytes(b"changed")
        else:
            (run_dir / "results" / "val_threshold.json").unlink()
    before = sorted(p.relative_to(run_dir).as_posix() for p in run_dir.rglob("*"))
    moved = dr.prepare(run_dir, "20261217T120000Z")
    assert moved == tmp_path / "drive" / "hard.aborted-20261217T120000Z"
    assert not run_dir.exists()
    assert sorted(p.relative_to(moved).as_posix() for p in moved.rglob("*")) == before  # moved, not altered


def test_prepare_refuses_a_finished_run(tmp_path):
    results, ckpt = _outputs(tmp_path / "vm")
    run_dir = tmp_path / "drive" / "hard"
    dr.finish(run_dir, results, ckpt)
    with pytest.raises(dr.RunFolderRefused, match="finished run"):
        dr.prepare(run_dir, "20261217T120000Z")
    assert dr.verified_done(run_dir) is not None


def test_cli(tmp_path):
    results, ckpt = _outputs(tmp_path / "vm")
    run_dir = tmp_path / "drive" / "hard"
    (run_dir / "results").mkdir(parents=True)
    assert dr.main(["prepare", "--run-dir", str(run_dir), "--stamp", "S1"]) == 0
    assert (tmp_path / "drive" / "hard.aborted-S1").is_dir()
    assert dr.main(["finish", "--run-dir", str(run_dir), "--results", str(results), "--checkpoints", str(ckpt)]) == 0
    assert dr.main(["prepare", "--run-dir", str(run_dir), "--stamp", "S2"]) == 2
