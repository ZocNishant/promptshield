"""Fake Stage A bundles on the fixture dataset: a Drive-style attempt (with ``model.pt``), the committed copy
(without it), the lock entries built from them, and fake scored test files."""

import hashlib
import json
import math
import shutil
from pathlib import Path

from promptshield.distill import test_lock
from promptshield.distill.score_test import SCORE_FILE, SCORE_FORMAT, TEST_SPLITS
from promptshield.eval.predictions import (
    LOGIT_FIELD,
    SLOT_LOGITS_RULE,
    make_header,
    predictions_name,
    write_predictions,
)
from promptshield.eval.threshold_rule import RULE, publish_folder
from promptshield.train import drive_run


def _h(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def logit(image, seed: int, shift: float = 0.0) -> float:
    base = (1.0 + shift) if image.has_injection else -1.0  # shift moves the injected class only
    return base + ((image.index * 7919 + 31 * seed) % 13 - 6) / 5


def rows(data, split: str, seed: int, shift: float = 0.0) -> list[dict]:
    out = []
    for image in data.split(split):
        x = logit(image, seed, shift)
        out.append({"index": image.index, "score": 0.5 * (1 + math.tanh(x / 2)), "logit": x,
                    "slot_logits": [x - k for k in range(4)]})
    return out


def frozen(run: str) -> dict:
    seed = int(run.rsplit("-s", 1)[1])
    return {"weights_sha256": _h(f"weights:{run}".encode()), "config_sha256": _h(f"config:{run}".encode()),
            "git_commit": "a" * 40, "seed": seed}


def extra(run: str, grid_sha: str) -> dict:
    return {"frozen": frozen(run), "threshold_rule": RULE, "logit_field": LOGIT_FIELD,
            "slot_logits_rule": SLOT_LOGITS_RULE, "patch_grids_sha256": grid_sha, "arm": run.rsplit("-s", 1)[0]}


def write_attempt(data, root: Path, run: str, shift: float = 0.0) -> Path:
    """A finished Drive attempt ``root/<run>/attempt-…/`` with a verified DONE.json."""
    arm, seed = run.rsplit("-s", 1)
    attempt = root / run / f"attempt-2026121800000{seed}000000Z-{arm}"
    results, ckpt = attempt / "results", attempt / "checkpoints"
    results.mkdir(parents=True)
    ckpt.mkdir()
    weights = f"weights:{run}".encode()
    (ckpt / "model.pt").write_bytes(weights)
    grid = f"grid:{run}".encode()
    (ckpt / "patch_grids-val.npz").write_bytes(grid)
    (ckpt / "train_log.jsonl").write_text("{}\n")
    model_id = f"distill_{arm}"
    write_predictions(results / predictions_name("val"), make_header(model_id, "val", data, extra(run, _h(grid))),
                      rows(data, "val", int(seed), shift), data)
    publish_folder(results, data)
    run_json = {"arm": arm, "seed": int(seed), "scored_splits": ["val"], "git": {"commit": "a" * 40, "dirty": False},
                "teacher": {"excluded_pairs": [], "file_sha256": "b" * 64}, "checkpoint_sha256": _h(weights),
                "patch_grids_sha256": {"val": _h(grid)}}
    (results / "run.json").write_text(json.dumps(run_json))
    manifest = {p.relative_to(attempt).as_posix(): test_lock.sha256_file(p) for p in attempt.rglob("*") if p.is_file()}
    done = {"format": drive_run.FORMAT, "files": manifest, "weights_sha256": manifest["checkpoints/model.pt"],
            "run_json_sha256": manifest["results/run.json"], "attempt": attempt.name}
    (attempt / "DONE.json").write_text(json.dumps(done))
    assert drive_run.verified_done(attempt) is not None
    return attempt


def committed_copy(attempt: Path, repo: Path, run: str) -> Path:
    """The committed form: the attempt without model.pt, under ``repo/results/v2-distill/stage-a/<run>``."""
    dest = repo / test_lock.STAGE_A / run
    shutil.copytree(attempt, dest, ignore=shutil.ignore_patterns("model.pt"))
    return dest


def build(data, base: Path, runs=test_lock.RUNS, shifts: dict | None = None) -> tuple[dict, dict, Path]:
    """(lock, {run: attempt}, repo) for ``runs``; ``shifts`` moves an arm's logits (``{"soft": 0.5}``)."""
    drive, repo = base / "drive", base / "repo"
    attempts, entries = {}, {}
    for run in runs:
        attempt = write_attempt(data, drive, run, (shifts or {}).get(run.rsplit("-s", 1)[0], 0.0))
        attempts[run] = attempt
        entries[run] = test_lock.run_entry(committed_copy(attempt, repo, run), run)
    lock = {"format": test_lock.FORMAT, "rule": RULE, "dataset_manifest_sha256": data.fingerprint,
            "split_file_sha256": data.split_file_sha256, "analysis": test_lock.ANALYSIS, "runs": entries}
    return lock, attempts, repo


def write_scored(data, lock: dict, repo: Path, run: str, shift: float = 0.0) -> Path:
    """Fake scored test files and test_score.json in the committed run folder (as the results PR copies them)."""
    results = repo / test_lock.STAGE_A / run / "results"
    entry = lock["runs"][run]
    files = {}
    for split in TEST_SPLITS:
        header = make_header(entry["model_id"], split, data, extra(run, "c" * 64))
        write_predictions(results / predictions_name(split), header, rows(data, split, entry["seed"], shift), data)
        files[f"results/{predictions_name(split)}"] = test_lock.sha256_file(results / predictions_name(split))
        files[f"checkpoints/patch_grids-{split}.npz"] = "c" * 64
    record = {"format": SCORE_FORMAT, "run": run, "attempt": entry["attempt"], "lock_sha256": test_lock.LOCK_SHA256,
              "weights_sha256": entry["weights_sha256"], "files": files, "val_recheck": {"max_abs_logit_diff": 0.0}}
    (results / SCORE_FILE).write_text(json.dumps(record))
    return results


DECISIONS_HEADING = "2026-12-19 — v2 distillation: a Stage A run failed terminally"


def write_failure(lock: dict, repo: Path, run: str, /, **override) -> Path:
    """An explicit terminal-failure record for ``run`` (no test files) and the DECISIONS entry it names."""
    from promptshield.distill.verdict import FAILURE_FILE, FAILURE_FORMAT

    results = repo / test_lock.STAGE_A / run / "results"
    record = {"format": FAILURE_FORMAT, "run": run, "lock_sha256": test_lock.LOCK_SHA256,
              "attempt": lock["runs"][run]["attempt"], "reason": "the val re-check failed on every retry",
              "decisions": DECISIONS_HEADING, **override}
    (results / FAILURE_FILE).write_text(json.dumps(record))
    decisions = repo / "DECISIONS.md"
    if not decisions.exists():
        decisions.write_text(f"# Decisions\n\n## {DECISIONS_HEADING}\n- recorded.\n")
    return results / FAILURE_FILE
