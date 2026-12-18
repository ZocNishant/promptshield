"""The Stage A pre-test lock: the committed lock is pinned, recorded in DECISIONS, rebuilt exactly from the
committed bundles, and refuses any changed file."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from promptshield.distill import test_lock
from promptshield.eval.dataset import load_eval_dataset

sys.path.insert(0, str(Path(__file__).parent))
from stage_a_helpers import build

REPO = Path(__file__).resolve().parents[2]
LOCK = REPO / test_lock.LOCK_FILE


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


# ---- the committed lock ---------------------------------------------------------------------------

def test_committed_lock_is_the_pinned_one():
    assert hashlib.sha256(LOCK.read_bytes()).hexdigest() == test_lock.LOCK_SHA256
    lock = test_lock.load_lock(LOCK)
    assert sorted(lock["runs"]) == sorted(test_lock.RUNS) and len(lock["runs"]) == 9
    assert lock["analysis"] == test_lock.ANALYSIS


def test_committed_lock_rebuilds_exactly_from_the_committed_bundles():
    assert test_lock.lock_bytes(test_lock.build_lock(REPO)) == LOCK.read_bytes()


def test_committed_lock_matches_every_bundle_and_shared_input():
    lock = test_lock.load_lock(LOCK)
    test_lock.check_shared(lock, REPO)
    for run in test_lock.RUNS:
        test_lock.check_bundle(lock, run, REPO / test_lock.STAGE_A / run)


def test_decisions_records_the_lock_and_every_hash():
    decisions = (REPO / "DECISIONS.md").read_text(encoding="utf-8")
    entry = decisions[decisions.index("Stage A pre-test lock"):]
    lock = test_lock.load_lock(LOCK)
    assert test_lock.LOCK_SHA256 in entry
    for run, e in lock["runs"].items():
        for key in ("weights_sha256", "val_threshold_sha256", "predictions_val_sha256", "done_sha256"):
            assert e[key] in entry, (run, key)


def test_check_cli_passes():
    assert test_lock.main(["check"]) == 0


def test_analysis_is_the_preregistered_one():
    a = test_lock.ANALYSIS
    assert [(c["x"], c["h"]) for c in a["comparisons"]] == [("soft", "hard"), ("both", "hard")]
    assert a["holm_family_size"] == 2 and a["alpha"] == 0.05 and a["n_resamples"] == 2_000
    assert a["transfer_auroc_bar"] == 0.60 and a["transfer_ci_lower_bar"] == 0.5 and a["guardrail_margin"] == 0.05
    assert a["held_out_families"] == ["fake_system_notice", "role_hijack"]
    lat = a["latency"]
    assert (lat["pages"], lat["warmup_pages"], lat["batch_size"], lat["split"]) == (200, 20, 1, "test_id")
    assert lat["target_student_p50_ms"] == 50.0 and lat["target_ratio"] == 10.0


# ---- refusals -------------------------------------------------------------------------------------

def test_load_lock_refuses_missing_and_unpinned(tmp_path):
    with pytest.raises(test_lock.LockError, match="no pre-test lock"):
        test_lock.load_lock(tmp_path / "missing.json")
    other = tmp_path / "lock.json"
    other.write_bytes(LOCK.read_bytes().replace(b'"alpha": 0.05', b'"alpha": 0.10'))
    with pytest.raises(test_lock.LockError, match="not the pinned"):
        test_lock.load_lock(other)


def test_build_refuses_an_existing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(test_lock, "build_lock", lambda repo=None: {"x": 1})
    out = tmp_path / "lock.json"
    out.write_text("{}")
    assert test_lock.main(["build", "--out", str(out)]) == 2
    assert out.read_text() == "{}"


@pytest.mark.parametrize("rel", ["results/predictions-val.jsonl", "results/val_threshold.json", "results/run.json",
                                 "DONE.json", "checkpoints/patch_grids-val.npz", "checkpoints/model.pt"])
def test_check_bundle_refuses_any_changed_file(data, tmp_path, rel):
    lock, attempts, _ = build(data, tmp_path, runs=("hard-s0",))
    attempt = attempts["hard-s0"]
    test_lock.check_bundle(lock, "hard-s0", attempt)
    path = attempt / rel
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(test_lock.LockError, match="differs from the lock"):
        test_lock.check_bundle(lock, "hard-s0", attempt)


def test_check_bundle_refuses_another_attempt(data, tmp_path):
    lock, attempts, _ = build(data, tmp_path, runs=("hard-s0",))
    other = attempts["hard-s0"].with_name("attempt-20261218T999999999999Z")
    attempts["hard-s0"].rename(other)
    with pytest.raises(test_lock.LockError, match="not the locked"):
        test_lock.check_bundle(lock, "hard-s0", other)


@pytest.mark.parametrize("change, match", [
    (lambda r: r.update(scored_splits=["val", "test_ood"]), "scored_splits"),
    (lambda r: r["git"].update(dirty=True), "clean checkout"),
    (lambda r: r["teacher"].update(excluded_pairs=[3]), "excluded"),
    (lambda r: r.update(seed=5), "not hard-s0"),
])
def test_run_entry_refuses_an_inconsistent_bundle(data, tmp_path, change, match):
    _, _attempts, repo = build(data, tmp_path, runs=("hard-s0",))
    folder = repo / test_lock.STAGE_A / "hard-s0"
    path = folder / "results" / "run.json"
    rec = json.loads(path.read_text())
    change(rec)
    path.write_text(json.dumps(rec))
    done = json.loads((folder / "DONE.json").read_text())  # keep DONE consistent, so only the content is wrong
    sha = test_lock.sha256_file(path)
    done["files"]["results/run.json"] = sha
    done["run_json_sha256"] = sha
    (folder / "DONE.json").write_text(json.dumps(done))
    with pytest.raises(test_lock.LockError, match=match):
        test_lock.run_entry(folder, "hard-s0")


# ---- the lock must be merged: COMMIT on the canonical main (Codex P1, re-check P1) ------------------

LOCK_BYTES = b'{"lock": "pinned"}\n'
PINNED = hashlib.sha256(LOCK_BYTES).hexdigest()


def _git(cwd: Path, *args: str) -> str:
    import subprocess

    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def upstream(tmp_path, monkeypatch):
    """(clone, main_commit, side_commit): a bare canonical repo (``origin.git``, also the clone's ``origin``)
    whose ``main`` has no lock, and a clone whose ``side`` branch (a PR head, pushed) commits the pinned lock."""
    for k, v in {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
                 "GIT_COMMITTER_EMAIL": "t@example.invalid", "GIT_CONFIG_GLOBAL": "/dev/null",
                 "GIT_CONFIG_NOSYSTEM": "1"}.items():
        monkeypatch.setenv(k, v)
    origin, clone = tmp_path / "origin.git", tmp_path / "clone"
    _git(tmp_path, "init", "--quiet", "--bare", "--initial-branch=main", str(origin))
    _git(tmp_path, "init", "--quiet", "--initial-branch=main", str(clone))
    _git(clone, "remote", "add", "origin", str(origin))
    (clone / "README").write_text("x\n")
    _git(clone, "add", "README")
    _git(clone, "commit", "--quiet", "-m", "main")
    _git(clone, "push", "--quiet", "origin", "main")
    main_commit = _git(clone, "rev-parse", "HEAD")
    _git(clone, "checkout", "--quiet", "-b", "side")
    (clone / test_lock.LOCK_FILE).parent.mkdir(parents=True)
    (clone / test_lock.LOCK_FILE).write_bytes(LOCK_BYTES)
    _git(clone, "add", str(test_lock.LOCK_FILE))
    _git(clone, "commit", "--quiet", "-m", "lock")
    _git(clone, "push", "--quiet", "origin", "side")
    return clone, main_commit, _git(clone, "rev-parse", "HEAD")


def _on_main(clone, commit, pinned=PINNED, url=None):
    return test_lock.check_on_main(commit, clone, pinned=pinned, url=url or str(clone.parent / "origin.git"))


def test_a_fork_as_origin_does_not_satisfy_the_gate(upstream, tmp_path):
    """Codex re-check: the PR head on a fork's main (the fork configured as origin) was accepted."""
    clone, _, side = upstream
    fork = tmp_path / "fork.git"
    _git(tmp_path, "clone", "--quiet", "--bare", str(tmp_path / "origin.git"), str(fork))
    _git(clone, "remote", "set-url", "origin", str(fork))
    _git(clone, "push", "--quiet", "origin", "side:main")  # merged on the fork only
    _git(clone, "fetch", "--quiet", "origin")
    assert _git(clone, "rev-parse", "origin/main") == side
    with pytest.raises(test_lock.LockError, match="is not on main of"):
        _on_main(clone, side)  # checked against the canonical URL, which lacks the lock
    _git(clone, "push", "--quiet", str(tmp_path / "origin.git"), "side:main")  # merged upstream
    assert _on_main(clone, side)["upstream_head"] == side


def test_the_default_url_is_the_canonical_repository():
    import inspect

    assert test_lock.CANONICAL_URL == "https://github.com/ZocNishant/promptshield"
    assert inspect.signature(test_lock.check_on_main).parameters["url"].default == test_lock.CANONICAL_URL


def test_a_clean_pr_head_with_the_exact_lock_is_refused_until_merged(upstream):
    clone, _, side = upstream
    assert _git(clone, "status", "--porcelain") == ""  # clean, the exact lock bytes, HEAD == COMMIT
    with pytest.raises(test_lock.LockError, match="is not on main of"):
        _on_main(clone, side)
    _git(clone, "push", "--quiet", "origin", "side:main")  # the PR merges (fast-forward)
    on = _on_main(clone, side)
    assert on["commit"] == side and on["upstream_head"] == side and on["lock_sha256"] == PINNED


def test_the_check_fetches_before_deciding(upstream, tmp_path):
    clone, _, side = upstream
    other = tmp_path / "other"
    _git(tmp_path, "clone", "--quiet", "--branch", "side", str(tmp_path / "origin.git"), str(other))
    _git(other, "push", "--quiet", "origin", "side:main")  # merged elsewhere; the clone has not fetched
    assert _git(clone, "rev-parse", "origin/main") != side  # the checkout's own tracking ref is stale
    assert _on_main(clone, side)["upstream_head"] == side


def test_refuses_a_lock_on_main_that_is_not_the_pinned_one(upstream):
    clone, _, side = upstream
    _git(clone, "push", "--quiet", "origin", "side:main")
    with pytest.raises(test_lock.LockError, match="not the pinned"):
        _on_main(clone, side, pinned="f" * 64)


def test_refuses_a_main_commit_without_the_lock(upstream):
    clone, main_commit, _ = upstream
    _git(clone, "checkout", "--quiet", main_commit)
    with pytest.raises(test_lock.LockError, match="has no"):
        _on_main(clone, main_commit)


@pytest.mark.parametrize("change, match", [
    (lambda clone, side: _git(clone, "checkout", "--quiet", "HEAD~1"), "not COMMIT"),
    (lambda clone, side: (clone / "README").write_text("edited\n"), "not clean"),
])
def test_refuses_another_head_or_a_dirty_tree(upstream, change, match):
    clone, _, side = upstream
    _git(clone, "push", "--quiet", "origin", "side:main")
    change(clone, side)
    with pytest.raises(test_lock.LockError, match=match):
        _on_main(clone, side)


@pytest.mark.parametrize("commit", ["", "abc", "A" * 40, None])
def test_refuses_a_malformed_commit(upstream, commit):
    with pytest.raises(test_lock.LockError, match="40 lowercase hex"):
        _on_main(upstream[0], commit)


def test_refuses_when_the_canonical_url_cannot_be_fetched(upstream):
    clone, _, side = upstream
    with pytest.raises(test_lock.LockError, match="could not fetch"):
        _on_main(clone, side, url=str(clone.parent / "missing.git"))
