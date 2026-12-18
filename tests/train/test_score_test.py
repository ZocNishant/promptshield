"""Stage A test scoring (``distill.score_test``): every lock, attempt, dataset and output check before any
test image is scored, the val re-check, the Drive claim before the first test forward, the once-only Drive
publish and its status. The model, its inference and the canonical-main gate are stubbed: what is tested is the
orchestration (the gate itself is tested on real git repos in ``tests/distill/test_test_lock.py``)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from promptshield.distill import score_test as st
from promptshield.distill import test_lock
from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.predictions import predictions_name, read_header

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "distill"))
from stage_a_helpers import build, logit

pytestmark = pytest.mark.ml
RUN = "soft-s1"
COMMIT = "c" * 40


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def dest_in(tmp_path):
    return lambda run=RUN: tmp_path / "drive" / "test-scores" / run


@pytest.fixture
def setup(data, fx, tmp_path, monkeypatch):
    """(lock, attempts, call, seen, tmp): ``call(drift=0.0)`` scores RUN with stubbed weights and inference,
    with the Drive root ``tmp/drive/test-scores`` and the VM root ``tmp/vmroot`` (recovery looks only there)."""
    import promptshield.spike.run as spike_run
    import promptshield.train.run as train_run

    lock, attempts, _ = build(data, tmp_path / "w", runs=(RUN, "hard-s0"))
    dest = dest_in(tmp_path)
    seed = lock["runs"][RUN]["seed"]
    seen = []

    def fake_infer(model, images, device, amp, workers, batch_size=16, drift=0.0):
        seen.append(images[0].split)
        shift = drift if images[0].split == "val" else 0.0
        return (np.array([logit(i, seed) + shift for i in images]), np.zeros((len(images), 25, 40), np.float32))

    monkeypatch.setattr(st, "load_weights", lambda path, sha, device: object())
    monkeypatch.setattr(spike_run, "environment", lambda dev: {"stub": True})
    monkeypatch.setattr(test_lock, "check_on_main", lambda commit, *a, **k: {"commit": commit, "stub": True})

    def call(drift=0.0, run=RUN, attempt=None, out=None, retry=False):
        monkeypatch.setattr(train_run, "infer", lambda *a, **k: fake_infer(*a, **k, drift=drift))
        out = out or tmp_path / "vm" / run
        return st.score(run, attempt or attempts[run], fx.root, out / "results", out / "checkpoints", "cpu", 0, lock,
                        COMMIT, retry_after_crash=retry, split_file=fx.split_file, repo=fx.repo,
                        root=dest(run).parent, vm_root=tmp_path / "vmroot")

    return lock, attempts, call, seen, tmp_path


def test_scores_both_test_splits_after_the_val_recheck(setup):
    lock, _, call, seen, tmp = setup
    rec = call()
    assert seen == ["val", "test_id", "test_ood"]  # val re-check first, then the two test splits
    results = tmp / "vm" / RUN / "results"
    entry = lock["runs"][RUN]
    for split in st.TEST_SPLITS:
        header = read_header(results / predictions_name(split))
        assert header["extra"]["frozen"] == entry["frozen"] and header["model_id"] == entry["model_id"]
        assert rec["files"][f"results/{predictions_name(split)}"] == test_lock.sha256_file(results / predictions_name(split))
    assert rec["val_recheck"]["max_abs_logit_diff"] == 0.0
    assert rec["lock_sha256"] == test_lock.LOCK_SHA256 and rec["weights_sha256"] == entry["weights_sha256"]
    assert test_lock.sha256_file(results / predictions_name("val")) == entry["predictions_val_sha256"]
    assert not {"auroc", "metrics", "results"} & set(rec)  # no metric is computed here


def test_val_recheck_failure_scores_no_test_image(setup):
    _, _, call, seen, tmp = setup
    with pytest.raises(st.ScoreRefused, match="val re-check failed"):
        call(drift=0.5)
    assert seen == ["val"]
    assert not list((tmp / "vm" / RUN / "results").glob("predictions-test_*"))
    assert not st.claim_path(dest_in(tmp)(), RUN).exists()  # no claim: no test forward happened


def test_refuses_before_anything_unless_the_lock_is_on_main(setup, monkeypatch):
    _, _, call, seen, tmp = setup

    def refuse(commit, *a, **k):
        raise test_lock.LockError(f"COMMIT {commit} is not on origin/main")

    monkeypatch.setattr(test_lock, "check_on_main", refuse)
    with pytest.raises(test_lock.LockError, match="not on origin/main"):
        call()
    assert seen == [] and not (tmp / "vm").exists() and not (tmp / "drive").exists()


def test_refuses_another_runs_attempt(setup):
    _, attempts, call, seen, _ = setup
    with pytest.raises(test_lock.LockError):
        call(attempt=attempts["hard-s0"])
    assert seen == []


def test_refuses_changed_weights(setup):
    _, attempts, call, seen, _ = setup
    (attempts[RUN] / "checkpoints" / "model.pt").write_bytes(b"other weights")
    with pytest.raises(st.ScoreRefused, match="verified"):  # DONE no longer verifies the bundle
        call()
    assert seen == []


def test_refuses_an_existing_output(setup):
    _, _, call, seen, tmp = setup
    (tmp / "vm" / RUN / "results").mkdir(parents=True)
    with pytest.raises(st.ScoreRefused, match="already exists"):
        call()
    assert seen == []


def test_refuses_another_dataset(setup):
    lock, _, call, seen, _ = setup
    lock["dataset_manifest_sha256"] = "f" * 64
    with pytest.raises(st.ScoreRefused, match="not the locked"):
        call()
    assert seen == []


def test_val_recheck_tolerance():
    images = [type("I", (), {"index": k}) for k in range(3)]
    committed = {0: 1.0, 1: -2.0, 2: 0.5}
    ok = st.val_recheck(np.array([1.05, -2.0, 0.5]), images, committed, 0.1)
    assert ok["max_abs_logit_diff"] == pytest.approx(0.05)
    with pytest.raises(st.ScoreRefused):
        st.val_recheck(np.array([1.2, -2.0, 0.5]), images, committed, 0.1)


# ---- publish once, status ----------------------------------------------------------------------------

def _publish(setup):
    lock, _, call, _, tmp = setup
    call()
    vm = tmp / "vm" / RUN
    dest = dest_in(tmp)()
    return lock, vm, dest


def test_publish_then_status_done_and_never_twice(setup):
    lock, vm, dest = _publish(setup)
    assert st.status(lock, RUN, dest.parent) == "claimed"
    done = st.publish(lock, RUN, vm / "results", vm / "checkpoints", dest.parent)
    assert set(done["files"]) == {f"{part}/{n}" for part, names in st.REQUIRED.items() for n in names}
    assert st.status(lock, RUN, dest.parent) == "done"
    with pytest.raises(st.ScoreRefused, match="scored once"):
        st.publish(lock, RUN, vm / "results", vm / "checkpoints", dest.parent)


def test_a_partial_drive_folder_of_the_current_claim_is_completed_not_rescored(setup):
    lock, vm, dest = _publish(setup)
    _, _, call, seen, tmp = setup
    st.publish(lock, RUN, vm / "results", vm / "checkpoints", dest.parent)
    (dest / st.DONE).unlink()  # the copy finished; the session died before DONE
    assert st.status(lock, RUN, dest.parent) == "partial"
    seen.clear()
    with pytest.raises(st.ScoreRefused, match="partial scoring"):
        call(out=tmp / "vm2" / RUN, retry=True)
    assert seen == []
    assert st.recover(lock, RUN, tmp / "vmroot", dest.parent) == "published"
    assert st.status(lock, RUN, dest.parent) == "done"


def test_recover_refuses_a_partial_folder_that_does_not_verify(setup):
    lock, vm, dest = _publish(setup)
    st.publish(lock, RUN, vm / "results", vm / "checkpoints", dest.parent)
    (dest / st.DONE).unlink()
    (dest / "results" / predictions_name("test_id")).unlink()
    with pytest.raises(st.ScoreRefused, match="not a complete bundle"):
        st.recover(lock, RUN, setup[4] / "vmroot", dest.parent)
    assert st.status(lock, RUN, dest.parent) == "partial"


def test_publish_refuses_a_changed_test_file(setup):
    lock, vm, dest = _publish(setup)
    p = vm / "results" / predictions_name("test_ood")
    p.write_text(p.read_text() + "\n")
    with pytest.raises(st.ScoreRefused, match="not a complete scored bundle"):
        st.publish(lock, RUN, vm / "results", vm / "checkpoints", dest.parent)
    assert not dest.exists()


def test_publish_refuses_a_record_for_other_weights(setup):
    lock, vm, dest = _publish(setup)
    path = vm / "results" / st.SCORE_FILE
    rec = json.loads(path.read_text())
    rec["weights_sha256"] = "f" * 64
    path.write_text(json.dumps(rec))
    with pytest.raises(st.ScoreRefused, match="other weights"):
        st.publish(lock, RUN, vm / "results", vm / "checkpoints", dest.parent)


# ---- the claim: taken before the first test forward (Codex P2) ------------------------------------------

def test_status_is_claimed_not_absent_after_scoring(setup):
    """Codex's first reproduction: after scoring (a disconnect before publish), status was ``absent``."""
    lock, _, call, seen, tmp = setup
    dest = dest_in(tmp)()
    assert st.status(lock, RUN, dest.parent) == "absent"
    rec = call()
    assert st.status(lock, RUN, dest.parent) == "claimed"
    claim = json.loads(st.claim_path(dest, RUN).read_text())
    assert st.claim_path(dest, RUN).name == f"{test_lock.LOCK_SHA256}-{RUN}.json"
    assert claim["run"] == RUN and claim["lock_sha256"] == test_lock.LOCK_SHA256 and claim["retries"] == []
    assert rec["claim"]["session"] == claim["session"] and rec["claim"]["retry_after_crash"] is False
    assert rec["on_main"]["commit"] == COMMIT
    seen.clear()
    with pytest.raises(st.ScoreRefused, match="claimed by an earlier session"):  # a second session, fresh VM paths
        call(out=tmp / "vm2" / RUN)
    assert seen == [] and not (tmp / "vm2").exists()


def test_no_second_scoring_after_done_even_with_fresh_vm_paths(setup):
    """Codex's second reproduction: after a verified DONE, a direct call with fresh VM paths scored again."""
    lock, _, call, seen, tmp = setup
    call()
    vm = tmp / "vm" / RUN
    st.publish(lock, RUN, vm / "results", vm / "checkpoints", dest_in(tmp)().parent)
    seen.clear()
    for k, retry in enumerate((False, True)):
        with pytest.raises(st.ScoreRefused, match="already has a verified DONE"):
            call(out=tmp / f"fresh{k}" / RUN, retry=retry)
    assert seen == []


def test_retry_after_crash_is_logged_and_supersedes_the_old_session(setup):
    lock, _, call, _, tmp = setup
    dest = dest_in(tmp)()
    first = call()  # crashed before publish
    second = call(out=tmp / "vm2" / RUN, retry=True)
    claim = json.loads(st.claim_path(dest, RUN).read_text())
    assert claim["session"] == second["claim"]["session"] != first["claim"]["session"]
    assert claim["retries"] == second["claim"]["retries"]
    assert [r["previous_session"] for r in claim["retries"]] == [first["claim"]["session"]]
    assert second["claim"]["retry_after_crash"] is True
    old = tmp / "vm" / RUN
    with pytest.raises(st.ScoreRefused, match="superseded"):  # the crashed session never publishes
        st.publish(lock, RUN, old / "results", old / "checkpoints", dest.parent)
    new = tmp / "vm2" / RUN
    st.publish(lock, RUN, new / "results", new / "checkpoints", dest.parent)
    assert st.status(lock, RUN, dest.parent) == "done"


def test_retry_flag_without_a_claim_is_refused(setup):
    _, _, call, seen, _ = setup
    with pytest.raises(st.ScoreRefused, match="no crash to retry"):
        call(retry=True)
    assert seen == []


def test_the_claim_is_exclusive(setup):
    lock, _, _, _, tmp = setup
    dest = dest_in(tmp)()
    st.take_claim(lock, RUN, dest, False, COMMIT)
    with pytest.raises(st.ScoreRefused, match="another session claimed"):
        st.take_claim(lock, RUN, dest, False, COMMIT)


def test_a_malformed_claim_stops_status(setup):
    lock, _, _, _, tmp = setup
    path = st.claim_path(dest_in(tmp)(), RUN)
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    with pytest.raises(st.ScoreRefused, match="not a claim"):
        st.status(lock, RUN, dest_in(tmp)().parent)


def test_the_drive_destination_is_fixed_not_an_argument(tmp_path, capsys):
    """Codex re-check: another ``test-scores/<run>`` root let a published run be scored again."""
    import inspect

    assert st.DRIVE_ROOT == Path("/content/drive/MyDrive/promptshield/v2-distill/test-scores")
    assert st.dest_for(RUN) == st.DRIVE_ROOT / RUN
    assert st.claim_path(st.dest_for(RUN), RUN) == st.DRIVE_ROOT / "claims" / f"{test_lock.LOCK_SHA256}-{RUN}.json"
    assert "dest" not in inspect.signature(st.score).parameters
    base = ["score", "--run", RUN, "--attempt", str(tmp_path), "--dataset", str(tmp_path), "--out", str(tmp_path / "o"),
            "--checkpoint-dir", str(tmp_path / "c")]
    assert st.main(base) == 2 and "required: --commit" in capsys.readouterr().err
    for cmd in (base + ["--commit", COMMIT], ["status", "--run", RUN], ["publish", "--run", RUN, "--results", "r",
                                                                          "--checkpoints", "c"]):
        assert st.main([*cmd, "--dest", str(tmp_path / "other" / RUN)]) == 2
        assert "unrecognized arguments: --dest" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


# ---- recovery before any re-score (Codex re-check P2) ----------------------------------------------------

def test_a_complete_vm_bundle_of_the_current_claim_is_published_not_rescored(setup):
    lock, _, call, seen, tmp = setup
    root = dest_in(tmp)().parent
    call(out=tmp / "vmroot" / "stamp1" / RUN)  # scored; the cell failed before publish
    assert st.status(lock, RUN, root) == "claimed"
    seen.clear()
    with pytest.raises(st.ScoreRefused, match="run `recover`"):
        call(out=tmp / "vmroot" / "stamp2" / RUN, retry=True)
    assert seen == [] and not (tmp / "vmroot" / "stamp2").exists()
    assert st.recover(lock, RUN, tmp / "vmroot", root) == "published"
    assert st.status(lock, RUN, root) == "done"
    assert st.recover(lock, RUN, tmp / "vmroot", root) == "done"


def test_recover_ignores_a_superseded_sessions_bundle_and_says_none(setup):
    lock, _, call, _, tmp = setup
    root = dest_in(tmp)().parent
    call(out=tmp / "lost" / RUN)  # the first session's VM is gone
    call(out=tmp / "vmroot" / "stamp2" / RUN, retry=True)  # retry succeeded, then crashed before publish
    path = st.claim_path(dest_in(tmp)(), RUN)
    claim = json.loads(path.read_text())
    claim["session"] = "f" * 32  # a later retry took the claim and never scored
    path.write_text(json.dumps(claim))
    assert st.recoverable(lock, RUN, tmp / "vmroot", root) is None
    assert st.recover(lock, RUN, tmp / "vmroot", root) == "none"


def test_recover_refuses_without_a_claim(setup):
    lock, _, _, _, tmp = setup
    with pytest.raises(st.ScoreRefused, match="nothing to recover"):
        st.recover(lock, RUN, tmp / "vmroot", dest_in(tmp)().parent)
