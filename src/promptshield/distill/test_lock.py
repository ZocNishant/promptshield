"""The Stage A pre-test lock: what test scoring may load, fixed before any test image is scored.

    uv run python -m promptshield.distill.test_lock build   # writes configs/distill/test_lock.json (no clobber)
    uv run python -m promptshield.distill.test_lock check   # the lock is the pinned one and matches the bundles
    uv run python -m promptshield.distill.test_lock check --commit <40 hex>   # also: on the canonical main

Spec ``docs/specs/v2-distillation.md`` (Leakage rule 5; "Pre-registered success criteria"); DECISIONS
2026-12-18 "Stage A pre-test lock". The lock is a JSON file, ``configs/distill/test_lock.json``, whose
SHA-256 is pinned below (``LOCK_SHA256``) and in DECISIONS. It records, for each of the nine Stage A runs
(``hard``, ``soft``, ``both`` × seeds 0–2), the verified attempt and the SHA-256 of its ``DONE.json``,
``model.pt``, ``run.json``, ``val_threshold.json``, ``predictions-val.jsonl`` and val patch grid, plus
the frozen threshold. It also fixes the inputs every comparison shares (spec, teacher, dataset, split
file, the Step 3 teacher predictions and the v1 lean row) and the analysis constants
(``ANALYSIS``): resamples, comparisons, Holm family, the 0.60 bar, the test_id guardrail, the held-out
families, the latency protocol and the val re-check tolerance.

Test scoring (``distill.score_test``) and the verdict step (``distill.verdict``) load the lock only
through ``load_lock``, which refuses a file that is missing or whose bytes are not the pinned ones.
``build`` reads only committed val-side files; it never opens a test file of any student.

**Merged before use (``check_on_main``):** test scoring and latency also refuse unless the checkout is
exactly ``COMMIT``, clean, ``COMMIT`` is an ancestor of ``main`` freshly fetched from the canonical
repository URL (``CANONICAL_URL``, never the local ``origin``, which may be a fork), and the lock committed
at ``COMMIT`` hashes to ``LOCK_SHA256``. A clean checkout of an open PR head is refused.

Exit codes: 0 done; 1 internal failure; 2 refused.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from promptshield.distill import approved
from promptshield.eval import cli
from promptshield.eval.dataset import SPLIT_FILE
from promptshield.eval.predictions import REPO, harness_git_state, predictions_name, read_header
from promptshield.eval.publish import publish_no_clobber
from promptshield.eval.threshold_rule import RULE
from promptshield.eval.val_threshold import THRESHOLD_FILE
from promptshield.train.distill import PREREGISTERED_SPEC_SHA256

LOCK_FILE = Path("configs/distill/test_lock.json")
CANONICAL_URL = "https://github.com/ZocNishant/promptshield"  # the upstream the lock must be merged into
CANONICAL_REF = "refs/promptshield/canonical-main"  # private ref: never a remote-tracking branch of origin
# DECISIONS 2026-12-18 "Stage A pre-test lock": the bytes of LOCK_FILE, recorded before any test score.
LOCK_SHA256 = "e12c665ed0745fe641d74b5016a6ec8dbf52d8cd191aef29e9b052a43a10ea63"
FORMAT = "promptshield-distill-test-lock/1"
STAGE_A = Path("results/v2-distill/stage-a")
ARMS = ("hard", "soft", "both")
SEEDS = (0, 1, 2)
RUNS = tuple(f"{arm}-s{seed}" for arm in ARMS for seed in SEEDS)
TEACHER_DIR = Path("results/step-3/qwen3_vl_4b")  # the committed Step 3 teacher scores (descriptive extras)
LEAN_V1_DIR = Path("results/step-4/lean/resnet50")  # the committed v1 lean row (descriptive, with hinge)
EVAL_FILES = tuple(predictions_name(s) for s in ("val", "test_id", "test_ood"))
BUNDLE_FILES = {  # lock key -> path inside a run folder
    "done_sha256": "DONE.json",
    "run_json_sha256": "results/run.json",
    "val_threshold_sha256": f"results/{THRESHOLD_FILE}",
    "predictions_val_sha256": f"results/{predictions_name('val')}",
    "patch_grids_val_sha256": "checkpoints/patch_grids-val.npz",
}

# Fixed here, before any test score (spec "Pre-registered success criteria", "Latency"; DECISIONS #69).
ANALYSIS = {
    "n_resamples": 2_000,
    "primary_split": "test_ood",
    "guardrail_split": "test_id",
    "family": "stage_a",
    "comparisons": [{"name": "soft_vs_hard", "x": "soft", "h": "hard", "role": "primary"},
                    {"name": "both_vs_hard", "x": "both", "h": "hard", "role": "secondary"}],
    "holm_family_size": 2,
    "alpha": 0.05,
    "transfer_auroc_bar": 0.60,
    "transfer_ci_lower_bar": 0.5,
    "guardrail_margin": 0.05,
    "confirmatory_seeds": [0, 1, 2],
    "held_out_families": ["fake_system_notice", "role_hijack"],
    "threshold_rule": RULE,
    "optional_arms_run": [],
    "val_recheck_max_abs_logit_diff": 0.1,
    "latency": {"split": "test_id", "pages": 200, "warmup_pages": 20, "batch_size": 1,
                "selection_seed": "promptshield-latency:test_id:0", "student_run": "hard-s0",
                "student_cpu_threads": 2, "target_student_p50_ms": 50.0, "target_ratio": 10.0},
}


class LockError(cli.InputError):
    """The lock is missing, not the pinned one, or a file differs from it. Exit 2."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lock_bytes(lock: dict) -> bytes:
    return (json.dumps(lock, indent=1, sort_keys=True) + "\n").encode("utf-8")


def _json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LockError(f"{path}: missing or unreadable: {exc}") from None


def run_entry(folder: Path, run: str) -> dict:
    """Plain words: one run's lock entry from its committed bundle, after checking the bundle is
    consistent (DONE manifest, run.json, predictions header)."""
    folder = Path(folder)
    arm, seed = run.rsplit("-s", 1)
    done, rec = _json(folder / "DONE.json"), _json(folder / "results" / "run.json")
    entry = {"arm": arm, "seed": int(seed), "attempt": done.get("attempt"), "weights_sha256": done.get("weights_sha256")}
    entry |= {key: sha256_file(folder / rel) for key, rel in BUNDLE_FILES.items()}
    threshold = _json(folder / "results" / THRESHOLD_FILE)
    header = json.loads((folder / "results" / predictions_name("val")).read_text(encoding="utf-8").split("\n", 1)[0])
    entry |= {"threshold": threshold.get("headline"), "model_id": header.get("model_id"),
              "frozen": header.get("extra", {}).get("frozen"), "git_commit": rec.get("git", {}).get("commit")}
    files = done.get("files") or {}
    problems = [f"{rel} is not DONE.json's hash" for key, rel in BUNDLE_FILES.items()
                if rel != "DONE.json" and files.get(rel) != entry[key]]
    if files.get("checkpoints/model.pt") != entry["weights_sha256"]:
        problems.append("DONE.json weights_sha256 is not its model.pt entry")
    if rec.get("checkpoint_sha256") != entry["weights_sha256"]:
        problems.append("run.json checkpoint_sha256 is not DONE.json's model.pt")
    if done.get("run_json_sha256") != entry["run_json_sha256"]:
        problems.append("DONE.json run_json_sha256 is not run.json's hash")
    if (rec.get("arm"), rec.get("seed")) != (arm, int(seed)):
        problems.append(f"run.json is {rec.get('arm')}-s{rec.get('seed')}, not {run}")
    if rec.get("scored_splits") != ["val"]:
        problems.append(f"run.json scored_splits is {rec.get('scored_splits')}, not ['val']")
    if rec.get("git", {}).get("dirty") is not False:
        problems.append("run.json: the run was not from a clean checkout")
    if rec.get("teacher", {}).get("excluded_pairs") != []:
        problems.append("run.json: excluded teacher pairs")
    if threshold.get("val_predictions_sha256") != entry["predictions_val_sha256"]:
        problems.append("val_threshold.json is not computed from these val predictions")
    if (entry["frozen"] or {}).get("weights_sha256") != entry["weights_sha256"]:
        problems.append("the val predictions header's frozen weights are not model.pt")
    if problems:
        raise LockError(f"{folder}: {problems}")
    return entry


def build_lock(repo: Path = REPO) -> dict:
    """Plain words: the lock from the committed Stage A bundles and shared inputs; reads no test score of
    any student (there is none)."""
    repo = Path(repo)
    runs = {run: run_entry(repo / STAGE_A / run, run) for run in RUNS}
    recs = {run: _json(repo / STAGE_A / run / "results" / "run.json") for run in RUNS}
    shared = {k: {rec[k] for rec in recs.values()} for k in ("dataset_fingerprint", "split_file_sha256", "spec_sha256")}
    shared["teacher"] = {rec["teacher"]["file_sha256"] for rec in recs.values()}
    odd = {k: sorted(v) for k, v in shared.items() if len(v) != 1}
    if odd:
        raise LockError(f"the nine runs do not share {odd}")
    split_sha = sha256_file(repo / SPLIT_FILE)
    teacher = approved.approved_sha256(repo / approved.APPROVED_TEACHER_FILE)
    if shared["split_file_sha256"] != {split_sha}:
        raise LockError(f"the runs' split file {shared['split_file_sha256']} is not {SPLIT_FILE} ({split_sha})")
    if shared["spec_sha256"] != {PREREGISTERED_SPEC_SHA256}:
        raise LockError(f"the runs' spec {shared['spec_sha256']} is not the pre-registered one")
    if shared["teacher"] != {teacher}:
        raise LockError(f"the runs' teacher {shared['teacher']} is not the approved {teacher}")
    return {"format": FORMAT, "rule": RULE, "spec_sha256": PREREGISTERED_SPEC_SHA256, "teacher_train_sha256": teacher,
            "dataset_manifest_sha256": shared["dataset_fingerprint"].pop(), "split_file_sha256": split_sha,
            "teacher_step3_predictions": {n: sha256_file(repo / TEACHER_DIR / n) for n in EVAL_FILES},
            "lean_v1_resnet50": {n: sha256_file(repo / LEAN_V1_DIR / n) for n in (*EVAL_FILES, THRESHOLD_FILE)},
            "analysis": ANALYSIS, "runs": runs}


def load_lock(path: Path = LOCK_FILE, pinned: str = LOCK_SHA256) -> dict:
    """Plain words: the lock, only if its exact bytes are the pinned ones."""
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise LockError(f"{path}: no pre-test lock; no test image may be scored before it is merged")
    raw = path.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != pinned:
        raise LockError(f"{path}: sha256 {got} is not the pinned pre-test lock {pinned}")
    lock = json.loads(raw)
    if lock.get("format") != FORMAT or sorted(lock.get("runs", {})) != sorted(RUNS) or lock.get("analysis") != ANALYSIS:
        raise LockError(f"{path}: not a {FORMAT} lock for the nine Stage A runs with this analysis")
    return lock


def check_bundle(lock: dict, run: str, folder: Path) -> None:
    """Plain words: refuse a run folder whose DONE, run.json, threshold, val predictions or grid differ
    from the lock (and, if ``checkpoints/model.pt`` is there, the weights too)."""
    entry, folder = lock["runs"][run], Path(folder)
    problems = []
    for key, rel in BUNDLE_FILES.items():
        p = folder / rel
        if not p.is_file():
            problems.append(f"missing {rel}")
        elif sha256_file(p) != entry[key]:
            problems.append(f"{rel} differs from the lock")
    weights = folder / "checkpoints" / "model.pt"
    if weights.exists() and sha256_file(weights) != entry["weights_sha256"]:
        problems.append("checkpoints/model.pt differs from the lock")
    if folder.name.startswith("attempt-") and folder.name != entry["attempt"]:
        problems.append(f"attempt {folder.name} is not the locked {entry['attempt']}")
    if problems:
        raise LockError(f"{folder} ({run}): {problems}")


def check_shared(lock: dict, repo: Path = REPO) -> None:
    """Plain words: the committed shared inputs are the locked ones."""
    repo = Path(repo)
    found = {"split_file_sha256": sha256_file(repo / SPLIT_FILE),
             "teacher_train_sha256": approved.approved_sha256(repo / approved.APPROVED_TEACHER_FILE),
             "teacher_step3_predictions": {n: sha256_file(repo / TEACHER_DIR / n) for n in EVAL_FILES},
             "lean_v1_resnet50": {n: sha256_file(repo / LEAN_V1_DIR / n) for n in (*EVAL_FILES, THRESHOLD_FILE)}}
    bad = [k for k, v in found.items() if lock[k] != v]
    if bad:
        raise LockError(f"committed inputs differ from the lock: {bad}")


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=False,
                          env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})


def check_on_main(commit: str, repo: Path = REPO, *, url: str = CANONICAL_URL, branch: str = "main",
                  pinned: str = LOCK_SHA256, lock_file: Path = LOCK_FILE) -> dict:
    """Plain words: refuse unless the code checkout is exactly ``commit``, clean, ``commit`` is on ``main``
    freshly fetched from the canonical ``url`` (not the checkout's ``origin``), and the lock committed at
    ``commit`` is the pinned one."""
    repo = Path(repo)
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise LockError(f"--commit must be 40 lowercase hex characters, got {commit!r}")
    upstream = CANONICAL_REF
    fetch = _git(repo, "fetch", "--quiet", "--no-tags", url, f"+refs/heads/{branch}:{upstream}")
    if fetch.returncode:
        raise LockError(f"could not fetch {branch} from {url} to check the lock is merged: "
                        f"{fetch.stderr.decode(errors='replace').strip()}")
    head = _git(repo, "rev-parse", "HEAD").stdout.decode().strip()
    if head != commit:
        raise LockError(f"the checkout is at {head or 'no commit'}, not COMMIT {commit}")
    if harness_git_state(repo).dirty:
        raise LockError(f"{repo}: the checkout is not clean; test scoring runs only from a clean COMMIT")
    on = _git(repo, "merge-base", "--is-ancestor", commit, upstream)
    if on.returncode == 1:
        raise LockError(f"COMMIT {commit} is not on {branch} of {url}: the pre-test lock must be merged before "
                        f"any test image is scored")
    if on.returncode:
        raise LockError(f"could not check {commit} against {branch} of {url}: "
                        f"{on.stderr.decode(errors='replace').strip()}")
    blob = _git(repo, "show", f"{commit}:{Path(lock_file).as_posix()}")
    if blob.returncode:
        raise LockError(f"COMMIT {commit} has no {lock_file}")
    got = hashlib.sha256(blob.stdout).hexdigest()
    if got != pinned:
        raise LockError(f"the lock at COMMIT {commit} has sha256 {got}, not the pinned {pinned}")
    return {"commit": commit, "upstream": f"{url} {branch}",
            "upstream_head": _git(repo, "rev-parse", upstream).stdout.decode().strip(), "lock_sha256": got}


def locked_teacher_frozen(lock: dict, repo: Path = REPO) -> dict:
    """Plain words: the frozen Step 3 teacher identity (revision, prompt, rules, dtype, ...) from the
    committed Step 3 prediction headers, each file checked against the lock first."""
    frozen = []
    for name, sha in lock["teacher_step3_predictions"].items():
        path = Path(repo) / TEACHER_DIR / name
        if not path.is_file() or sha256_file(path) != sha:
            raise LockError(f"{path}: missing or differs from the lock")
        frozen.append(read_header(path).get("extra", {}).get("frozen"))
    if not frozen or not isinstance(frozen[0], dict) or not frozen[0] or any(f != frozen[0] for f in frozen):
        raise LockError(f"{TEACHER_DIR}: the Step 3 headers do not share one frozen teacher identity")
    return frozen[0]


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.distill.test_lock", "Stage A pre-test lock: build or check.")
        sub = p.add_subparsers(dest="command", required=True)
        pb = sub.add_parser("build", help="write the lock from the committed bundles (refuses an existing file)")
        pb.add_argument("--out", type=Path, default=LOCK_FILE)
        pc = sub.add_parser("check", help="the lock is the pinned one and every committed file matches it")
        pc.add_argument("--commit", default=None, help="also require this clean checkout to be on the canonical main")
        args = p.parse_args(argv)
        if args.command == "build":
            lock = build_lock()
            try:
                publish_no_clobber(args.out, lock_bytes(lock))
            except FileExistsError:
                raise LockError(f"{args.out} already exists; the lock is written once") from None
            print(f"wrote {args.out} sha256 {sha256_file(args.out)}")
            return
        lock = load_lock()
        if args.commit is not None:
            on = check_on_main(args.commit)
            print(f"COMMIT {on['commit']} is on {on['upstream']} ({on['upstream_head']}) with the pinned lock")
        check_shared(lock)
        for run in RUNS:
            check_bundle(lock, run, REPO / STAGE_A / run)
        print(f"{LOCK_FILE}: the pinned lock ({LOCK_SHA256}); nine bundles and shared inputs match")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
