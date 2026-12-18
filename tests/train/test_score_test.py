"""Stage A test scoring (``distill.score_test``): every lock, attempt, dataset and output check before any
test image is scored, the val re-check, the once-only Drive publish and its status. The model and its
inference are stubbed: what is tested is the orchestration."""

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


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


@pytest.fixture
def setup(data, fx, tmp_path, monkeypatch):
    """(lock, attempt, call): ``call(drift=0.0)`` scores RUN with stubbed weights and inference."""
    import promptshield.spike.run as spike_run
    import promptshield.train.run as train_run

    lock, attempts, _ = build(data, tmp_path / "w", runs=(RUN, "hard-s0"))
    seed = lock["runs"][RUN]["seed"]
    seen = []

    def fake_infer(model, images, device, amp, workers, batch_size=16, drift=0.0):
        seen.append(images[0].split)
        shift = drift if images[0].split == "val" else 0.0
        return (np.array([logit(i, seed) + shift for i in images]), np.zeros((len(images), 25, 40), np.float32))

    monkeypatch.setattr(st, "load_weights", lambda path, sha, device: object())
    monkeypatch.setattr(spike_run, "environment", lambda dev: {"stub": True})

    def call(drift=0.0, run=RUN, attempt=None, out=None):
        monkeypatch.setattr(train_run, "infer", lambda *a, **k: fake_infer(*a, **k, drift=drift))
        out = out or tmp_path / "vm" / run
        return st.score(run, attempt or attempts[run], fx.root, out / "results", out / "checkpoints", "cpu", 0, lock,
                        split_file=fx.split_file, repo=fx.repo)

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
    dest = tmp / "drive" / "test-scores" / RUN
    return lock, vm, dest


def test_publish_then_status_done_and_never_twice(setup):
    lock, vm, dest = _publish(setup)
    assert st.status(lock, RUN, dest) == "absent"
    done = st.publish(lock, RUN, vm / "results", vm / "checkpoints", dest)
    assert set(done["files"]) == {f"{part}/{n}" for part, names in st.REQUIRED.items() for n in names}
    assert st.status(lock, RUN, dest) == "done"
    with pytest.raises(st.ScoreRefused, match="scored once"):
        st.publish(lock, RUN, vm / "results", vm / "checkpoints", dest)


def test_status_refuses_a_partial_folder(setup):
    lock, vm, dest = _publish(setup)
    st.publish(lock, RUN, vm / "results", vm / "checkpoints", dest)
    (dest / st.DONE).unlink()
    with pytest.raises(st.ScoreRefused, match="partial"):
        st.status(lock, RUN, dest)


def test_publish_refuses_a_changed_test_file(setup):
    lock, vm, dest = _publish(setup)
    p = vm / "results" / predictions_name("test_ood")
    p.write_text(p.read_text() + "\n")
    with pytest.raises(st.ScoreRefused, match="not a complete scored bundle"):
        st.publish(lock, RUN, vm / "results", vm / "checkpoints", dest)
    assert not dest.exists()


def test_publish_refuses_a_record_for_other_weights(setup):
    lock, vm, dest = _publish(setup)
    path = vm / "results" / st.SCORE_FILE
    rec = json.loads(path.read_text())
    rec["weights_sha256"] = "f" * 64
    path.write_text(json.dumps(rec))
    with pytest.raises(st.ScoreRefused, match="other weights"):
        st.publish(lock, RUN, vm / "results", vm / "checkpoints", dest)
