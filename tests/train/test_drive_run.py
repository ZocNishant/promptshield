"""Student run attempts (DECISIONS: no mid-run resume): every attempt publishes to a fresh folder, the whole
bundle is verified there before DONE.json is written, and downstream picks the single finished attempt.
Codex's three reproductions on PR #66 are tests here (stale attempt files, a missing val patch grid, a
destination file changed during a later copy)."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from promptshield.train import drive_run as dr


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _outputs(root: Path, weights: bytes = b"weights" * 100, grid: bytes = b"grids") -> tuple[Path, Path]:
    """A VM attempt's outputs, consistent the way Stage A writes them."""
    results, ckpt = root / "results", root / "checkpoints"
    results.mkdir(parents=True)
    ckpt.mkdir(parents=True)
    (ckpt / "model.pt").write_bytes(weights)
    (ckpt / "patch_grids-val.npz").write_bytes(grid)
    (ckpt / "train_log.jsonl").write_text('{"update": 1}\n')
    header = {"kind": "header", "extra": {"patch_grids_sha256": _sha(grid)}}
    (results / "predictions-val.jsonl").write_text(json.dumps(header) + '\n{"index": 0}\n')
    (results / "val_threshold.json").write_text("{}")
    (results / "run.json").write_text(json.dumps({"checkpoint_sha256": _sha(weights),
                                                  "patch_grids_sha256": {"val": _sha(grid)}}))
    (results / ".lock").write_text("pid=1")
    return results, ckpt


def _attempt(run_dir: Path, n: int) -> Path:
    return run_dir / f"attempt-20261217T00000{n}000000Z"


def test_finish_publishes_a_verified_bundle_with_done_last(tmp_path):
    results, ckpt = _outputs(tmp_path / "vm")
    dest = _attempt(tmp_path / "drive" / "hard-s0", 1)
    done = dr.finish(dest, results, ckpt)
    assert sorted(done["files"]) == ["checkpoints/model.pt", "checkpoints/patch_grids-val.npz",
                                     "checkpoints/train_log.jsonl", "results/predictions-val.jsonl",
                                     "results/run.json", "results/val_threshold.json"]
    assert not (dest / "results" / ".lock").exists() and not list(dest.glob(".tmp-*"))
    assert dr.verified_done(dest) == done
    assert dr.select(dest.parent) == dest


# --- Codex reproduction 1: stale files from an earlier attempt ------------------------------------------------------

def test_finish_never_writes_into_an_existing_folder(tmp_path):
    """Rerunning finish after a failed copy wrote into the unfinished folder and left stale files there."""
    results, ckpt = _outputs(tmp_path / "vm")
    dest = _attempt(tmp_path / "drive" / "hard-s0", 1)
    (dest / "checkpoints").mkdir(parents=True)
    (dest / "checkpoints" / "stale.bin").write_bytes(b"from the previous attempt")
    with pytest.raises(dr.AttemptRefused, match="already exists"):
        dr.finish(dest, results, ckpt)
    assert not (dest / dr.DONE).exists()
    assert sorted(p.name for p in dest.rglob("*") if p.is_file()) == ["stale.bin"]  # untouched


def test_a_bundle_with_a_stale_extra_file_does_not_verify(tmp_path):
    """Codex had ``verified_done`` accept a bundle that still held a file from the previous attempt."""
    results, ckpt = _outputs(tmp_path / "vm")
    dest = _attempt(tmp_path / "drive" / "hard-s0", 1)
    dr.finish(dest, results, ckpt)
    (dest / "checkpoints" / "model-old.pt").write_bytes(b"from the previous attempt")
    assert dr.verified_done(dest) is None
    with pytest.raises(dr.AttemptRefused, match="no attempt with a verified"):
        dr.select(dest.parent)


# --- Codex reproduction 2: the val patch grid ------------------------------------------------------------------------

def test_missing_val_patch_grid_is_refused_and_never_marked_done(tmp_path):
    """Codex removed the grid while run.json still referenced it; DONE was written and accepted."""
    results, ckpt = _outputs(tmp_path / "vm")
    (ckpt / "patch_grids-val.npz").unlink()
    dest = _attempt(tmp_path / "drive" / "hard-s0", 1)
    with pytest.raises(dr.AttemptRefused, match="patch_grids-val.npz"):
        dr.finish(dest, results, ckpt)
    assert not dest.exists()


def test_a_published_bundle_that_loses_its_grid_no_longer_verifies(tmp_path):
    results, ckpt = _outputs(tmp_path / "vm")
    dest = _attempt(tmp_path / "drive" / "hard-s0", 1)
    dr.finish(dest, results, ckpt)
    (dest / "checkpoints" / "patch_grids-val.npz").unlink()
    assert dr.verified_done(dest) is None


@pytest.mark.parametrize("which", ["run_json_grid", "header_grid", "run_json_weights"])
def test_every_required_file_is_checked_against_the_run_record(tmp_path, which):
    results, ckpt = _outputs(tmp_path / "vm")
    run = json.loads((results / "run.json").read_text())
    if which == "run_json_grid":
        run["patch_grids_sha256"]["val"] = "0" * 64
    elif which == "run_json_weights":
        run["checkpoint_sha256"] = "0" * 64
    else:
        lines = (results / "predictions-val.jsonl").read_text().splitlines()
        lines[0] = json.dumps({"kind": "header", "extra": {"patch_grids_sha256": "0" * 64}})
        (results / "predictions-val.jsonl").write_text("\n".join(lines) + "\n")
    (results / "run.json").write_text(json.dumps(run))
    dest = _attempt(tmp_path / "drive" / "hard-s0", 1)
    with pytest.raises(dr.AttemptRefused, match="is not"):
        dr.finish(dest, results, ckpt)
    assert not dest.exists()


@pytest.mark.parametrize("missing", ["results/predictions-val.jsonl", "results/val_threshold.json", "results/run.json",
                                     "checkpoints/model.pt", "checkpoints/patch_grids-val.npz",
                                     "checkpoints/train_log.jsonl"])
def test_every_required_file_is_needed(tmp_path, missing):
    _outputs(tmp_path / "vm")
    (tmp_path / "vm" / missing).unlink()
    dest = _attempt(tmp_path / "drive" / "hard-s0", 1)
    with pytest.raises(dr.AttemptRefused):
        dr.finish(dest, tmp_path / "vm" / "results", tmp_path / "vm" / "checkpoints")
    assert not dest.exists()


# --- Codex reproduction 3: the whole destination is verified before DONE is exposed ----------------------------------

def test_a_destination_file_changed_during_a_later_copy_gets_no_done(tmp_path, monkeypatch):
    """Codex changed an earlier destination file during a later copy; the old final check ran after DONE
    was exposed and left it in place."""
    results, ckpt = _outputs(tmp_path / "vm")
    dest = _attempt(tmp_path / "drive" / "hard-s0", 1)
    real, copied = shutil.copyfile, []

    def copy_then_disturb(src, dst):
        real(src, dst)
        copied.append(Path(dst))
        if len(copied) == 6:  # the last copy: an earlier destination file changes under it
            copied[0].write_bytes(copied[0].read_bytes() + b"changed")

    monkeypatch.setattr(dr.shutil, "copyfile", copy_then_disturb)
    with pytest.raises(dr.AttemptRefused, match="does not verify"):
        dr.finish(dest, results, ckpt)
    assert not (dest / dr.DONE).exists() and not list(dest.glob(".tmp-*"))
    assert dr.verified_done(dest) is None


def test_a_torn_copy_gets_no_done(tmp_path, monkeypatch):
    results, ckpt = _outputs(tmp_path / "vm")
    dest = _attempt(tmp_path / "drive" / "hard-s0", 1)
    real = shutil.copyfile

    def torn(src, dst):
        real(src, dst)
        if Path(dst).name == "model.pt":
            Path(dst).write_bytes(Path(dst).read_bytes()[:-1])

    monkeypatch.setattr(dr.shutil, "copyfile", torn)
    with pytest.raises(dr.AttemptRefused, match="does not verify"):
        dr.finish(dest, results, ckpt)
    assert not (dest / dr.DONE).exists()


# --- downstream: the single finished attempt --------------------------------------------------------------------------

def test_select_ignores_unfinished_attempts_and_refuses_ambiguity(tmp_path):
    run_dir = tmp_path / "drive" / "hard-s0"
    with pytest.raises(dr.AttemptRefused, match="no attempt"):
        dr.select(run_dir)
    (_attempt(run_dir, 1) / "results").mkdir(parents=True)  # an interrupted attempt: no DONE
    first = _attempt(run_dir, 2)
    dr.finish(first, *_outputs(tmp_path / "vm1"))
    assert dr.select(run_dir) == first
    with pytest.raises(dr.AttemptRefused, match="already finished"):
        dr.check(run_dir)
    dr.finish(_attempt(run_dir, 3), *_outputs(tmp_path / "vm2", weights=b"other weights"))
    with pytest.raises(dr.AttemptRefused, match="2 finished attempts"):
        dr.select(run_dir)


def test_check_allows_a_new_attempt_when_none_finished(tmp_path):
    run_dir = tmp_path / "drive" / "hard-s0"
    dr.check(run_dir)
    (_attempt(run_dir, 1) / "results").mkdir(parents=True)
    dr.check(run_dir)


def test_finish_needs_an_attempt_folder_name(tmp_path):
    with pytest.raises(dr.AttemptRefused, match="attempt-"):
        dr.finish(tmp_path / "drive" / "hard-s0", *_outputs(tmp_path / "vm"))


def test_attempt_names_are_unique_per_launch():
    from datetime import UTC, datetime, timedelta

    t = datetime(2026, 12, 17, 12, 0, 0, tzinfo=UTC)
    assert dr.attempt_name(t) == "attempt-20261217T120000000000Z"
    assert dr.attempt_name(t) != dr.attempt_name(t + timedelta(microseconds=1))


def test_cli(tmp_path):
    results, ckpt = _outputs(tmp_path / "vm")
    run_dir = tmp_path / "drive" / "hard-s0"
    dest = _attempt(run_dir, 1)
    assert dr.main(["check", "--run-dir", str(run_dir)]) == 0
    assert dr.main(["finish", "--dest", str(dest), "--results", str(results), "--checkpoints", str(ckpt)]) == 0
    assert dr.main(["finish", "--dest", str(dest), "--results", str(results), "--checkpoints", str(ckpt)]) == 2
    assert dr.main(["select", "--run-dir", str(run_dir)]) == 0
    assert dr.main(["check", "--run-dir", str(run_dir)]) == 2
