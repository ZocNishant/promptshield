"""Stage A test scoring: score test_id and test_ood **once** per locked run, and publish a verified bundle.

    python -m promptshield.distill.score_test status  --run hard-s0
    python -m promptshield.distill.score_test recover --run hard-s0      # publish a complete bundle of the claim
    python -m promptshield.distill.score_test score   --run hard-s0 --attempt <Drive>/.../hard-s0/attempt-<UTC> \\
        --dataset data/generated/v1 --out <VM>/<run>/results --checkpoint-dir <VM>/<run>/checkpoints \\
        --commit <40 hex> --device cuda [--retry-after-crash]
    python -m promptshield.distill.score_test publish --run hard-s0 --results <VM>/<run>/results \\
        --checkpoints <VM>/<run>/checkpoints

The Drive destination is fixed, never an argument: ``DRIVE_ROOT/<run>`` (``DRIVE_ROOT`` is
``MyDrive/promptshield/v2-distill/test-scores``), with the claim at ``DRIVE_ROOT/claims/<lock sha256>-<run>.json``.

Spec ``docs/specs/v2-distillation.md`` (Leakage rule 5, "Thresholds and evaluation"); DECISIONS 2026-12-18
"Stage A pre-test lock". Plain words, in order, for ``score`` (each refusal exits 2 before any test image
is scored):

0. the checkout is exactly ``--commit``, clean, on ``main`` freshly fetched from the canonical URL, and the lock
   committed there is the pinned one (``distill.test_lock.check_on_main``): an unmerged lock scores nothing;
1. the pre-test lock is the pinned one (``distill.test_lock.load_lock``);
2. the attempt folder is the locked attempt of this run, its ``DONE.json`` verifies its bundle
   (``train.drive_run.verified_done``), and its ``DONE.json``, ``run.json``, threshold record, val
   predictions, val grid and ``model.pt`` hash to the lock;
3. the dataset is the locked one (manifest fingerprint and split file);
4. ``--out`` and ``--checkpoint-dir`` do not exist yet (a fresh folder for every scoring), and the fixed Drive
   destination has no verified ``DONE.json`` and no partial folder; an existing claim refuses unless
   ``--retry-after-crash`` is passed, and that flag with no claim refuses. A retry also refuses while a complete
   bundle of the current claim's session exists on the VM (under ``--vm-root``) or on Drive: ``recover``
   publishes it instead of re-scoring;
5. the locked val predictions and threshold record are copied into ``--out`` and checked again;
6. the weights are read once, hashed against the lock, and loaded from those bytes;
7. **val re-check:** val is re-scored with the loaded weights and every image-head logit must be
   within ``val_recheck_max_abs_logit_diff`` (lock) of the committed one, so the test files come from
   the model that set t;

8. **the claim:** right before the first test forward, ``DRIVE_ROOT/claims/<lock sha256>-<run>.json`` is
   created exclusively (``O_EXCL``) on Drive. It is never removed: after a crash, the run stays ``claimed``
   and is scored again only with ``--retry-after-crash``, which rewrites the claim with a new session and
   appends the retry to its ``retries``; the scoring record names the session and the retries;

then test_id and test_ood are scored with the training run's own inference path (``train.run.write_split``:
bf16 autocast on CUDA, score, logit, four slot logits, full patch grids), under the val file's
``extra.frozen``. ``test_score.json`` is written last: the lock and file hashes, the environment, the
val re-check and timings. **No metric is computed or printed.** The threshold stays the committed one.

``publish`` copies the outputs into a new Drive folder (refused if it exists), verifies the whole bundle
there, and writes ``DONE.json`` last; it refuses a record whose claim session is not the claim's current
one (a superseded session never publishes). ``status`` says ``done`` (a verified ``DONE.json``: the run
was scored, never score it again), ``claimed`` (a claim and no folder: a session started test inference
and did not publish), ``partial`` (a folder without a verified ``DONE.json``) or ``absent`` (score it).
``recover`` (for ``claimed`` or ``partial``) prints ``published`` after writing ``DONE.json`` for a Drive
folder that verifies as the current claim's bundle, or after publishing a verified VM bundle of the current
claim's session; ``none`` if there is no such bundle (then a retry may re-score); it refuses a partial
folder that does not verify (the human records it in DECISIONS and moves it aside).

**One scoring session at a time.** Two sessions retrying the same run concurrently are not serialized
(GitHub issue #73); the notebook states the operating rule.

Exit codes: 0 done; 1 internal failure; 2 refused.
"""

import hashlib
import io
import json
import os
import shutil
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from promptshield import gpu as gpus
from promptshield.distill import test_lock
from promptshield.eval import cli
from promptshield.eval.dataset import SPLIT_FILE, EvalDataset, load_eval_dataset
from promptshield.eval.predictions import REPO, harness_git_state, predictions_name, read_header, read_predictions
from promptshield.eval.threshold_rule import verify_folder
from promptshield.eval.val_threshold import THRESHOLD_FILE
from promptshield.train import drive_run

TEST_SPLITS = ("test_id", "test_ood")
SCORE_FILE = "test_score.json"
SCORE_FORMAT = "promptshield-distill-test-score/1"
DONE = "DONE.json"
DONE_FORMAT = "promptshield-distill-test-done/1"
CLAIM_FORMAT = "promptshield-distill-test-claim/1"
DRIVE_ROOT = Path("/content/drive/MyDrive/promptshield/v2-distill/test-scores")  # the only Drive destination
VM_ROOT = Path("/content/test-scores")  # where the notebook's VM folders live: <VM_ROOT>/<stamp>/<run>/
REQUIRED = {"results": (predictions_name("val"), THRESHOLD_FILE, *(predictions_name(s) for s in TEST_SPLITS),
                        SCORE_FILE),
            "checkpoints": tuple(f"patch_grids-{s}.npz" for s in TEST_SPLITS)}
TEST_FILES = (*(f"results/{predictions_name(s)}" for s in TEST_SPLITS),
              *(f"checkpoints/patch_grids-{s}.npz" for s in TEST_SPLITS))
# header keys write_split sets itself; everything else in the val header's extra is carried over unchanged
_SET_BY_WRITE_SPLIT = ("frozen", "logit_field", "slot_logits_rule", "threshold_rule", "patch_grids_sha256")


class ScoreRefused(test_lock.LockError):
    """A lock, attempt, dataset or output check failed, or the val re-check did not reproduce. Exit 2."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def check_attempt(lock: dict, run: str, attempt: Path) -> None:
    """Plain words: the attempt is the locked one and every file of it, weights included, is locked."""
    attempt = Path(attempt)
    if drive_run.verified_done(attempt) is None:
        raise ScoreRefused(f"{attempt}: no verified {drive_run.DONE}; not a finished attempt")
    if not (attempt / "checkpoints" / "model.pt").is_file():
        raise ScoreRefused(f"{attempt}: no checkpoints/model.pt")
    test_lock.check_bundle(lock, run, attempt)


def check_dataset(lock: dict, dataset: EvalDataset) -> None:
    if dataset.fingerprint != lock["dataset_manifest_sha256"] or dataset.split_file_sha256 != lock["split_file_sha256"]:
        raise ScoreRefused(f"dataset {dataset.fingerprint} / split file {dataset.split_file_sha256} are not the locked "
                           f"{lock['dataset_manifest_sha256']} / {lock['split_file_sha256']}")


def check_fresh(*folders: Path) -> None:
    for folder in folders:
        if Path(folder).exists() or Path(folder).is_symlink():
            raise ScoreRefused(f"{folder} already exists; every scoring writes to a new folder")


def copy_val(lock: dict, run: str, attempt: Path, out: Path) -> None:
    """Plain words: the locked val predictions and threshold record, next to where the test files go."""
    entry = lock["runs"][run]
    for name, key in ((predictions_name("val"), "predictions_val_sha256"), (THRESHOLD_FILE, "val_threshold_sha256")):
        shutil.copyfile(Path(attempt) / "results" / name, Path(out) / name)
        if test_lock.sha256_file(Path(out) / name) != entry[key]:
            raise ScoreRefused(f"{out / name}: the copy differs from the lock")


def load_weights(path: Path, sha256: str, device: str):
    """Plain words: read the checkpoint bytes once, check them against the lock, load from those bytes."""
    import torch

    from promptshield.spike.configs import load_spike_config
    from promptshield.train.model import build_train_model

    raw = Path(path).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != sha256:
        raise ScoreRefused(f"{path}: sha256 {got} is not the locked {sha256}")
    model, _ = build_train_model("resnet50", pretrained=False, cfg=load_spike_config())
    model.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


def val_recheck(new_logits: np.ndarray, images, committed: dict[int, float], tolerance: float) -> dict:
    """Plain words: the largest |new − committed| image-head logit on val; refuse above ``tolerance``."""
    old = np.array([committed[i.index] for i in images], dtype=float)
    diff = np.abs(np.asarray(new_logits, dtype=float) - old)
    if not np.all(np.isfinite(diff)):
        raise ScoreRefused("val re-check: a non-finite logit")
    report = {"n_images": int(diff.size), "max_abs_logit_diff": float(diff.max()),
              "mean_abs_logit_diff": float(diff.mean()), "tolerance": tolerance}
    if report["max_abs_logit_diff"] > tolerance:
        raise ScoreRefused(f"val re-check failed: max |logit diff| {report['max_abs_logit_diff']:.4g} > {tolerance}; "
                           f"these weights or this path do not reproduce the committed val scores. No test image "
                           f"was scored.")
    return report


def carried_extra(val_header: dict) -> dict:
    return {k: v for k, v in val_header["extra"].items() if k not in _SET_BY_WRITE_SPLIT}


# ---- the claim on Drive: taken before the first test forward, never removed -------------------------

def dest_for(run: str, root: Path = DRIVE_ROOT) -> Path:
    """Plain words: the run's fixed Drive folder."""
    return Path(root) / run


def claim_path(dest: Path, run: str) -> Path:
    return Path(dest).parent / "claims" / f"{test_lock.LOCK_SHA256}-{run}.json"


def read_claim(path: Path, run: str) -> dict:
    try:
        claim = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ScoreRefused(f"{path}: unreadable claim ({exc}); stop and record it in DECISIONS") from None
    if (not isinstance(claim, dict) or claim.get("format") != CLAIM_FORMAT or claim.get("run") != run
            or claim.get("lock_sha256") != test_lock.LOCK_SHA256 or not isinstance(claim.get("session"), str)
            or not isinstance(claim.get("retries"), list)):
        raise ScoreRefused(f"{path}: not a claim for {run} under the pinned lock; stop and record it in DECISIONS")
    return claim


def check_dest(lock: dict, run: str, dest: Path, retry_after_crash: bool) -> None:
    """Plain words: refuse before any work if the run is scored (DONE), partial, or claimed without
    ``--retry-after-crash`` (or the flag is passed with nothing to retry)."""
    dest = Path(dest)
    state = status(lock, run, dest.parent)
    if state == "done":
        raise ScoreRefused(f"{dest}: {run} already has a verified {DONE}; a run is scored once")
    if state == "partial":
        raise ScoreRefused(f"{dest}: exists without a verified {DONE} (a partial scoring). Run `recover`; if it "
                           f"refuses, record it in DECISIONS and move the folder aside.")
    if state == "claimed" and not retry_after_crash:
        raise ScoreRefused(f"{claim_path(dest, run)}: {run} was claimed by an earlier session that did not publish. "
                           f"If it crashed, record it in DECISIONS and pass --retry-after-crash; otherwise stop.")
    if state == "absent" and retry_after_crash:
        raise ScoreRefused(f"--retry-after-crash: {run} has no claim, so there is no crash to retry")


def take_claim(lock: dict, run: str, dest: Path, retry_after_crash: bool, commit: str) -> dict:
    """Plain words: create the claim exclusively, or (retry) rewrite it with a new session and the retry
    appended. Returns the claim now on Drive."""
    path = claim_path(dest, run)
    session, now = uuid.uuid4().hex, _now()
    if retry_after_crash:
        old = read_claim(path, run)
        claim = {**old, "session": session, "commit": commit,
                 "retries": [*old["retries"], {"previous_session": old["session"], "session": session, "at": now,
                                               "commit": commit}]}
        tmp = path.parent / f".tmp-{session}-{path.name}"
        tmp.write_text(json.dumps(claim, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    else:
        claim = {"format": CLAIM_FORMAT, "run": run, "lock_sha256": test_lock.LOCK_SHA256,
                 "attempt": lock["runs"][run]["attempt"], "session": session, "claimed_at": now, "commit": commit,
                 "retries": []}
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            raise ScoreRefused(f"{path}: another session claimed {run} first; no test image was scored") from None
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(claim, indent=1, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
    got = read_claim(path, run)
    if got["session"] != session:
        raise ScoreRefused(f"{path}: the claim is not this session's; no test image was scored")
    return got


def score(run: str, attempt: Path, dataset_root: Path, out: Path, ckpt_dir: Path, device: str,
          workers: int, lock: dict, commit: str, retry_after_crash: bool = False, split_file: Path = Path(SPLIT_FILE),
          repo: Path = REPO, root: Path = DRIVE_ROOT, vm_root: Path = VM_ROOT) -> dict:
    from promptshield.spike.run import environment
    from promptshield.train.run import infer, write_split

    on_main = test_lock.check_on_main(commit)
    if run not in lock["runs"]:
        raise ScoreRefused(f"{run!r} is not a locked run ({sorted(lock['runs'])})")
    entry = lock["runs"][run]
    dest = dest_for(run, root)
    check_dest(lock, run, dest, retry_after_crash)
    if retry_after_crash:
        found = recoverable(lock, run, vm_root, root)
        if found is not None:
            raise ScoreRefused(f"{found}: a complete bundle of the current claim exists; run `recover` to publish it "
                               f"instead of re-scoring")
    check_attempt(lock, run, attempt)
    dataset = load_eval_dataset(dataset_root, split_file=split_file, repo=repo)
    check_dataset(lock, dataset)
    check_fresh(out, ckpt_dir)
    try:
        dev = gpus.describe(device)
    except gpus.UnsupportedGPU as exc:
        raise ScoreRefused(f"unsupported device: {exc}") from None
    git = harness_git_state()  # the code checkout (repo is only where the split file and phrases live)
    out.mkdir(parents=True)
    ckpt_dir.mkdir(parents=True)
    copy_val(lock, run, attempt, out)
    verify_folder(out, dataset)  # the record still recomputes from the copied val predictions
    val = read_predictions(out / predictions_name("val"), dataset, "val")
    header = val.header
    if header["extra"].get("frozen") != entry["frozen"] or header["model_id"] != entry["model_id"]:
        raise ScoreRefused(f"{out}: the val header's identity is not the locked one")
    amp = dev["device"].startswith("cuda")
    started, t0 = _now(), time.perf_counter()
    model = load_weights(Path(attempt) / "checkpoints" / "model.pt", entry["weights_sha256"], dev["device"])
    val_images = dataset.split("val")
    new_logits, _ = infer(model, val_images, dev["device"], amp, workers)
    recheck = val_recheck(new_logits, val_images, val.logits[None],
                          lock["analysis"]["val_recheck_max_abs_logit_diff"])
    check_dest(lock, run, dest, retry_after_crash)  # again, just before the claim
    claim = take_claim(lock, run, dest, retry_after_crash, commit)
    for split in TEST_SPLITS:  # only now: the weights are the locked ones and reproduce val
        write_split(dataset, out, ckpt_dir, split, model, dev["device"], amp, workers, header["model_id"],
                    entry["frozen"], carried_extra(header))
    files = {f"results/{predictions_name(s)}": test_lock.sha256_file(out / predictions_name(s)) for s in TEST_SPLITS}
    files |= {f"checkpoints/patch_grids-{s}.npz": test_lock.sha256_file(ckpt_dir / f"patch_grids-{s}.npz")
              for s in TEST_SPLITS}
    record = {"format": SCORE_FORMAT, "run": run, "attempt": Path(attempt).name, "lock_sha256": test_lock.LOCK_SHA256,
              "weights_sha256": entry["weights_sha256"], "model_id": header["model_id"], "frozen": entry["frozen"],
              "val": {"predictions_sha256": entry["predictions_val_sha256"],
                      "threshold_sha256": entry["val_threshold_sha256"]},
              "files": files, "val_recheck": recheck, "amp": amp, "device": dev, "environment": environment(dev),
              "git": {"commit": git.commit, "dirty": git.dirty}, "on_main": on_main,
              "claim": {"path": str(claim_path(dest, run)), "session": claim["session"],
                        "retry_after_crash": retry_after_crash, "retries": claim["retries"]},
              "dataset_manifest_sha256": dataset.fingerprint,
              "split_file_sha256": dataset.split_file_sha256, "started_at": started,
              "seconds": time.perf_counter() - t0, "finished_at": _now(),
              "note": "test_id and test_ood scored once with the locked weights; no metric computed here"}
    (out / SCORE_FILE).write_text(json.dumps(record, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return record


# ---- publish to Drive, status -----------------------------------------------------------------

def _files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*")
                  if p.is_file() and p.name != DONE and not p.name.startswith("."))


def bundle_problems(lock: dict, run: str, path_of, present: set[str], manifest: dict[str, str]) -> list[str]:
    """Plain words: what is wrong with a scored bundle against its manifest and the lock (empty: it verifies)."""
    problems = [f"missing required {part}/{n}" for part, names in REQUIRED.items() for n in names
                if f"{part}/{n}" not in manifest]
    problems += [f"extra file {rel}" for rel in sorted(present - set(manifest))]
    for rel, sha in sorted(manifest.items()):
        p = path_of(rel)
        if not p.is_file():
            problems.append(f"missing {rel}")
        elif test_lock.sha256_file(p) != sha:
            problems.append(f"{rel} does not hash to {sha}")
    if problems:
        return problems
    entry = lock["runs"][run]
    if manifest[f"results/{predictions_name('val')}"] != entry["predictions_val_sha256"]:
        problems.append("the val predictions are not the locked ones")
    if manifest[f"results/{THRESHOLD_FILE}"] != entry["val_threshold_sha256"]:
        problems.append("the threshold record is not the locked one")
    try:
        record = json.loads(path_of(f"results/{SCORE_FILE}").read_text(encoding="utf-8"))
        frozen = {s: read_header(path_of(f"results/{predictions_name(s)}"))["extra"].get("frozen") for s in TEST_SPLITS}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, *cli.INPUT_ERRORS) as exc:
        return [f"unreadable {SCORE_FILE} or test header: {exc}"]
    if record.get("format") != SCORE_FORMAT or record.get("run") != run or record.get("lock_sha256") != test_lock.LOCK_SHA256:
        problems.append(f"{SCORE_FILE} is not this run's record under the pinned lock")
    if record.get("weights_sha256") != entry["weights_sha256"] or record.get("attempt") != entry["attempt"]:
        problems.append(f"{SCORE_FILE} names other weights or another attempt than the lock")
    problems += [f"{rel} is not {SCORE_FILE}'s hash" for rel, sha in (record.get("files") or {}).items()
                 if manifest.get(rel) != sha]
    if set(record.get("files") or {}) != set(TEST_FILES):
        problems.append(f"{SCORE_FILE} does not list exactly the test files")
    problems += [f"{s}: header frozen is not the locked run's" for s, f in frozen.items() if f != entry["frozen"]]
    return problems


def publish(lock: dict, run: str, results: Path, checkpoints: Path, root: Path = DRIVE_ROOT) -> dict:
    """Plain words: copy into a new Drive folder, verify the whole bundle there, then write DONE last."""
    dest = dest_for(run, root)
    sources = {"results": Path(results), "checkpoints": Path(checkpoints)}
    manifest = {}
    for part, src in sources.items():
        if not src.is_dir():
            raise ScoreRefused(f"missing {src}: the scoring did not finish")
        for p in sorted(q for q in src.rglob("*") if q.is_file() and not q.name.startswith(".")):
            manifest[f"{part}/{p.relative_to(src).as_posix()}"] = test_lock.sha256_file(p)

    def vm(rel: str) -> Path:
        part, _, sub = rel.partition("/")
        return sources[part] / sub

    problems = bundle_problems(lock, run, vm, set(manifest), manifest)
    if problems:
        raise ScoreRefused(f"the VM outputs are not a complete scored bundle: {problems}")
    record = json.loads(vm(f"results/{SCORE_FILE}").read_text(encoding="utf-8"))
    path = claim_path(dest, run)
    if not path.is_file():
        raise ScoreRefused(f"{path}: no claim; these outputs were not scored by the claiming session")
    if (record.get("claim") or {}).get("session") != read_claim(path, run)["session"]:
        raise ScoreRefused(f"{path}: the claim's session is not this record's (a later retry superseded it)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        dest.mkdir()
    except FileExistsError:
        raise ScoreRefused(f"{dest} already exists; a run is scored once") from None
    for rel in manifest:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(vm(rel), dest / rel)
    problems = bundle_problems(lock, run, lambda rel: dest / rel, set(_files(dest)), manifest)
    if problems:
        raise ScoreRefused(f"{dest}: the copy does not verify, so no {DONE}: {problems}. Record it in DECISIONS.")
    return _write_done(dest, run, manifest)


def _write_done(dest: Path, run: str, manifest: dict) -> dict:
    done = {"format": DONE_FORMAT, "run": run, "files": manifest, "lock_sha256": test_lock.LOCK_SHA256,
            "finished_at": _now()}
    tmp = dest / f".tmp-{uuid.uuid4().hex}-{DONE}"
    tmp.write_text(json.dumps(done, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, dest / DONE)
    return done


# ---- recovery: publish a complete bundle of the current claim instead of re-scoring ----------------------

def _session_of(results: Path) -> str | None:
    try:
        record = json.loads((Path(results) / SCORE_FILE).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return (record.get("claim") or {}).get("session") if isinstance(record, dict) else None


def _drive_manifest(dest: Path) -> dict[str, str]:
    return {rel: test_lock.sha256_file(dest / rel) for rel in _files(dest)}


def recoverable(lock: dict, run: str, vm_root: Path = VM_ROOT, root: Path = DRIVE_ROOT) -> Path | None:
    """Plain words: where a complete, verifying bundle of the current claim's session is (the Drive folder
    or a VM folder ``<vm_root>/<stamp>/<run>``), or None."""
    dest = dest_for(run, root)
    path = claim_path(dest, run)
    if not path.exists():
        return None
    session = read_claim(path, run)["session"]
    if dest.is_dir():
        manifest = _drive_manifest(dest)
        ok = (_session_of(dest / "results") == session
              and not bundle_problems(lock, run, lambda rel: dest / rel, set(manifest), manifest))
        return dest if ok else None
    for folder in sorted(Path(vm_root).glob(f"*/{run}")) if Path(vm_root).is_dir() else []:
        if _session_of(folder / "results") != session:
            continue
        manifest = {f"{part}/{p.relative_to(folder / part).as_posix()}": test_lock.sha256_file(p)
                    for part in REQUIRED for p in sorted((folder / part).rglob("*"))
                    if p.is_file() and not p.name.startswith(".")}
        if not bundle_problems(lock, run, lambda rel, f=folder: f / rel, set(manifest), manifest):
            return folder
    return None


def recover(lock: dict, run: str, vm_root: Path = VM_ROOT, root: Path = DRIVE_ROOT) -> str:
    """Plain words: ``published`` after completing the Drive folder or publishing a VM bundle of the current
    claim, ``done`` if already done, ``none`` if no such bundle exists; refuse a partial Drive folder that
    is not a complete bundle of the current claim."""
    state = status(lock, run, root)
    if state == "done":
        return "done"
    if state == "absent":
        raise ScoreRefused(f"{run} has no claim; there is nothing to recover")
    found = recoverable(lock, run, vm_root, root)
    dest = dest_for(run, root)
    if state == "partial":
        if found != dest:
            raise ScoreRefused(f"{dest}: a partial folder that is not a complete bundle of the current claim. Stop: "
                               f"record it in DECISIONS and move it aside.")
        _write_done(dest, run, _drive_manifest(dest))
        return "published"
    if found is None:
        return "none"
    publish(lock, run, found / "results", found / "checkpoints", root)
    return "published"


def status(lock: dict, run: str, root: Path = DRIVE_ROOT) -> str:
    """Plain words: ``done`` (verified DONE: never score again), ``claimed`` (a session started test
    inference and did not publish), ``partial`` (a folder without a verified DONE), or ``absent``."""
    dest = dest_for(run, root)
    if not dest.exists() and not dest.is_symlink():
        path = claim_path(dest, run)
        if path.exists() or path.is_symlink():
            read_claim(path, run)  # a malformed claim refuses
            return "claimed"
        return "absent"
    try:
        done = json.loads((dest / DONE).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        done = None
    if (isinstance(done, dict) and done.get("format") == DONE_FORMAT and done.get("run") == run
            and isinstance(done.get("files"), dict)
            and not bundle_problems(lock, run, lambda rel: dest / rel, set(_files(dest)), done["files"])):
        return "done"
    return "partial"


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.distill.score_test", "Stage A: score test once per locked run.")
        sub = p.add_subparsers(dest="command", required=True)
        ps = sub.add_parser("score", help="verify the lock and attempt, re-check val, then score test_id and test_ood")
        ps.add_argument("--run", required=True, choices=test_lock.RUNS)
        ps.add_argument("--attempt", type=Path, required=True, help="the locked attempt folder (Drive)")
        ps.add_argument("--dataset", type=Path, required=True)
        ps.add_argument("--out", type=Path, required=True)
        ps.add_argument("--checkpoint-dir", type=Path, required=True)
        ps.add_argument("--commit", required=True, help="the checked-out commit; must be on the canonical main")
        ps.add_argument("--retry-after-crash", action="store_true",
                        help="score a claimed run again (only after a recorded crash; logged in the claim and record)")
        ps.add_argument("--device", default="cuda")
        ps.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
        ps.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        ps.add_argument("--vm-root", type=Path, default=VM_ROOT, help="where earlier VM bundles may be recovered from")
        pp = sub.add_parser("publish", help="copy to a new Drive folder, verify, then DONE.json last")
        pp.add_argument("--run", required=True, choices=test_lock.RUNS)
        pp.add_argument("--results", type=Path, required=True)
        pp.add_argument("--checkpoints", type=Path, required=True)
        pr = sub.add_parser("recover", help="publish a complete bundle of the current claim: published, done or none")
        pr.add_argument("--run", required=True, choices=test_lock.RUNS)
        pr.add_argument("--vm-root", type=Path, default=VM_ROOT)
        pt = sub.add_parser("status", help="done, claimed, partial or absent")
        pt.add_argument("--run", required=True, choices=test_lock.RUNS)
        args = p.parse_args(argv)
        lock = test_lock.load_lock()
        if args.command == "score":
            rec = score(args.run, args.attempt, args.dataset, args.out, args.checkpoint_dir, args.device,
                        args.workers, lock, args.commit, retry_after_crash=args.retry_after_crash,
                        split_file=args.split_file, vm_root=args.vm_root)
            print(f"{args.run}: scored test_id and test_ood once; val re-check max |logit diff| "
                  f"{rec['val_recheck']['max_abs_logit_diff']:.3g}; wrote {args.out / SCORE_FILE} last")
        elif args.command == "publish":
            done = publish(lock, args.run, args.results, args.checkpoints)
            print(f"{args.run}: copied and verified {len(done['files'])} files; wrote {dest_for(args.run) / DONE} last")
        elif args.command == "recover":
            print(recover(lock, args.run, args.vm_root))
        else:
            print(status(lock, args.run))

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
