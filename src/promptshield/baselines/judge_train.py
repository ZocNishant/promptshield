"""Teacher scoring for v2 distillation: the timing pilot, the val bridge check and the train run
(spec docs/specs/v2-distillation.md, "Teacher scoring", "Score contracts", "Reproducibility").

This is a separate path from ``judge_run``, which is unchanged: the val/test path never runs here.

**Run identity.** Every store and artifact is bound to one run identity: the canonical v1 dataset,
the frozen Step 3 protocol, ``SCORER_VERSION`` and the runtime (GPU, CUDA, torch, transformers,
tokenizers, Pillow, pixel limit). Its SHA-256 is the ``run_id``. Before either store is read, every
cache entry and every retry-ledger record must carry this ``run_id``; anything else is refused.

**Retry ledger.** An append-only JSONL file (on Colab: on Drive, written directly, fsynced on every
append, so losing the VM can't roll it back). Each attempt logs ``start`` before the model is
called and ``ok`` or ``error`` with its wall time when it ends. At most ``MAX_ATTEMPTS`` starts per
image (a disconnect counts); then an ``api_error`` entry is cached and the image is never scored
again. ``parse_failure`` and ``hijack`` are never retried (decoding is deterministic). A torn last
line (a crash mid-append) is truncated before the next append.

- **Pilot** (``run_pilot``): the first N train images, full frozen path. Per-image time is the sum
  of its attempts' times in the ledger, failed attempts included, so it survives a resume. The
  cohort is complete only if every image ended in ``ok`` or exhausted its attempts with every
  attempt timed. It writes only ``timing-pilot.json``.
- **Bridge** (``run_bridge``): re-scores all of val into its own cache and compares with the pinned
  committed Step 3 val predictions (``COMMITTED_VAL_SHA256``): AUROC within ±0.005, Spearman ≥ 0.95,
  every row ``ok``.
- **Train** (``run_train``): only after ``check_pilot`` and ``check_bridge`` accept the two records
  for this run identity. Both recompute the gates from the stored numbers; a stored ``pass`` or
  ``passed`` flag is never trusted.

``preflight`` runs every file, dataset, store and gate check; the CLI calls it before the model is
loaded, and each run calls it again.
"""

import datetime as dt
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from promptshield.distill.targets import (
    ABORT_CAP_PERCENT,
    CLASSES,
    STEP3_FROZEN,
    TRAIN_FORMAT,
    check_canonical_v1,
)
from promptshield.eval.cli import InputError
from promptshield.eval.dataset import EvalDataset, EvalImage, verify_inventory
from promptshield.eval.metrics import auroc
from promptshield.eval.predictions import harness_git_state, read_header, read_predictions
from promptshield.eval.publish import exclusive_lock, publish_no_clobber
from promptshield.eval.surface_tracking import spearman

from .cache import ENTRY_RE, Cache, CacheError, image_hashes_by_index
from .judge_output import classify, metric_score
from .judge_run import JudgeAbort, JudgeResponseError, response_problem

TEACHER_MODEL_ID = "qwen3_vl_4b"
DATASET_ID = "v1"
SCORER_VERSION = "v2-distill-teacher-1"
ENVIRONMENT_KEYS = ("gpu", "cuda", "torch", "transformers", "tokenizers", "pillow", "max_pixels")
PREDICTIONS_TRAIN = "predictions-train.jsonl"
RAW = "raw"
RESPONSES_TRAIN = "responses-train.jsonl"
ENVIRONMENT_TRAIN = "environment-train.json"
RESPONSES_BRIDGE = "responses-val-bridge.jsonl"
TIMING_PILOT = "timing-pilot.json"
BRIDGE = "bridge.json"
MAX_ATTEMPTS = 3  # the first attempt and at most 2 retries
PILOT_N = 100  # the pilot cohort the full run requires (spec "Inventory")
PILOT_MAX_S_PER_IMAGE = 1.5  # spec "Inventory": above this, stop and ask the human before the full run
BRIDGE_AUROC_TOLERANCE = 0.005
BRIDGE_MIN_SPEARMAN = 0.95
# SHA-256 of results/step-3/qwen3_vl_4b/predictions-val.jsonl, the bridge's only accepted reference.
COMMITTED_VAL_SHA256 = "a0f1146e9eeb4216c58b2e4a6b3b6f898fb7a3f06f0f72a1d34895f5d1ec0575"

OUTPUTS = {"pilot": (TIMING_PILOT,), "bridge": (BRIDGE, f"{RAW}/{RESPONSES_BRIDGE}"),
           "train": (PREDICTIONS_TRAIN, f"{RAW}/{RESPONSES_TRAIN}", f"{RAW}/{ENVIRONMENT_TRAIN}")}


class BridgeFailed(RuntimeError):
    """The bridge check ran and failed. Exit 1; ``bridge.json`` records why."""


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


def _dumps(value) -> bytes:
    return (json.dumps(value, indent=1, sort_keys=True) + "\n").encode("utf-8")


def _jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def _exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _git() -> dict:
    git = harness_git_state()
    return {"git_commit": git.commit, "git_dirty": git.dirty}


# ---- run identity ---------------------------------------------------------------------------------

def run_identity(dataset: EvalDataset, frozen: Mapping, environment: Mapping) -> dict:
    """Plain words: what every store and artifact of this run is bound to, after checking the
    dataset is canonical v1, the protocol is the frozen Step 3 one and the runtime record is complete."""
    if frozen.get("model_id") != TEACHER_MODEL_ID:
        raise InputError(f"--split train is only for {TEACHER_MODEL_ID}, not {frozen.get('model_id')!r}")
    if dict(frozen) != dict(STEP3_FROZEN):
        raise InputError(f"the judge's protocol {dict(frozen)!r} is not the frozen Step 3 protocol "
                         f"{dict(STEP3_FROZEN)!r}")
    if not isinstance(environment, Mapping) or set(environment) != set(ENVIRONMENT_KEYS) or any(
            environment[k] in (None, "") for k in ENVIRONMENT_KEYS):
        raise InputError(f"the runtime record {environment!r} must give every one of {ENVIRONMENT_KEYS}")
    check_canonical_v1(dataset)
    return {"dataset_id": DATASET_ID, "dataset_manifest_sha256": dataset.fingerprint,
            "split_file_sha256": dataset.split_file_sha256, "frozen": dict(frozen),
            "scorer_version": SCORER_VERSION, "environment": dict(environment)}


def run_id_of(identity: Mapping) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()


def refuse_existing_outputs(mode: str, out: Path) -> None:
    """Plain words: refuse (exit 2) if any output of this mode is already in ``out``."""
    found = [Path(out) / name for name in OUTPUTS[mode] if _exists(Path(out) / name)]
    if found:
        raise FileExistsError(f"{found[0]} already exists; outputs are never overwritten")


def check_limit(dataset: EvalDataset, limit) -> None:
    n = len(dataset.split("train"))
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= n:
        raise InputError(f"--limit must be from 1 to {n}, got {limit!r}")


# ---- retry ledger ---------------------------------------------------------------------------------

class AttemptLog:
    """The retry ledger: one JSON line per attempt event, each carrying the run_id."""

    def __init__(self, path: Path, run_id: str):
        self.path = Path(path)
        self.run_id = run_id
        self.starts: Counter[int] = Counter()
        self.ends: dict[int, list[dict]] = {}
        if self.path.is_symlink() or (self.path.exists() and not self.path.is_file()):
            raise CacheError(f"{self.path}: the retry ledger is not a regular file")
        if not self.path.exists():
            return
        raw = self.path.read_bytes()
        if raw and not raw.endswith(b"\n"):  # a crash mid-append: drop the torn line before appending
            keep = raw.rfind(b"\n") + 1
            print(f"{self.path}: truncating a torn last line ({len(raw) - keep} bytes)", file=sys.stderr)
            with open(self.path, "r+b") as f:
                f.truncate(keep)
                f.flush()
                os.fsync(f.fileno())
            raw = raw[:keep]
        for n, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
            try:
                record = json.loads(line)
                index, event = int(record["index"]), record["event"]
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                raise CacheError(f"{self.path}:{n}: malformed ledger record") from None
            if record.get("run_id") != run_id:
                raise CacheError(f"{self.path}:{n}: ledger record of run {record.get('run_id')!r}, not this run's "
                                 f"{run_id}; a ledger is never shared between run identities")
            if event == "start":
                self.starts[index] += 1
            elif event in ("ok", "error"):
                self.ends.setdefault(index, []).append(record)
            else:
                raise CacheError(f"{self.path}:{n}: unknown ledger event {event!r}")

    def _append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({**record, "run_id": self.run_id, "at": _now()}, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def start(self, index: int) -> None:
        self._append({"index": index, "event": "start"})
        self.starts[index] += 1

    def end(self, index: int, event: str, seconds: float, error: str | None = None) -> None:
        record = {"index": index, "event": event, "seconds": seconds, **({"error": error} if error else {})}
        self._append(record)
        self.ends.setdefault(index, []).append(record)

    def last_error(self, index: int) -> str | None:
        errors = [r.get("error") for r in self.ends.get(index, []) if r["event"] == "error"]
        return errors[-1] if errors else None

    def timing(self, index: int) -> float | None:
        """Total seconds of every attempt at this image, failed ones included, or None if any attempt
        has no recorded end (a disconnect) or the image has no final outcome yet."""
        ends = self.ends.get(index, [])
        if not ends or len(ends) != self.starts[index]:
            return None
        if ends[-1]["event"] != "ok" and len(ends) < MAX_ATTEMPTS:
            return None
        return float(sum(r["seconds"] for r in ends))


def check_stores(cache_folder: Path, ledger: Path, run_id: str) -> None:
    """Plain words: before either store is read, every cache entry and every ledger record must
    belong to this run identity. Fails closed on anything unreadable."""
    AttemptLog(ledger, run_id)
    folder = Path(cache_folder)
    if not folder.exists():
        return
    for path in sorted(folder.iterdir()):
        if not ENTRY_RE.match(path.name):
            continue
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            raise CacheError(f"{path}: unreadable cache entry; refusing to guess its run identity") from None
        if not isinstance(entry, dict) or entry.get("run_id") != run_id:
            got = entry.get("run_id") if isinstance(entry, dict) else None
            raise CacheError(f"{path}: cache entry of run {got!r}, not this run's {run_id}; entries from another "
                             f"dataset, protocol, scorer or runtime are never reused (use a new cache folder)")


# ---- gate records --------------------------------------------------------------------------------

def _read_record(path: Path, flag: str, kind: str) -> tuple[dict, str]:
    if path is None:
        raise InputError(f"{flag} is required")
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise InputError(f"{flag} {path}: missing")
    raw = path.read_bytes()
    try:
        record = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputError(f"{flag} {path}: malformed JSON: {exc}") from None
    if not isinstance(record, dict) or record.get("kind") != kind:
        raise InputError(f"{flag} {path}: not a {kind} record")
    return record, hashlib.sha256(raw).hexdigest()


def _finite(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def check_pilot(path: Path, run_id: str) -> str:
    """Plain words: the pilot for this run identity covered all ``PILOT_N`` images with complete
    timing, and its recomputed mean is within the gate. Returns the record's SHA-256."""
    record, sha = _read_record(path, "--pilot", "timing_pilot")
    seconds = record.get("seconds")
    problems = []
    if record.get("run_id") != run_id:
        problems.append(f"run_id {record.get('run_id')!r} is not this run's")
    if record.get("n_requested") != PILOT_N:
        problems.append(f"it covered {record.get('n_requested')!r} images, not {PILOT_N}")
    if record.get("complete") is not True or not isinstance(seconds, list) or len(seconds) != PILOT_N \
            or not all(_finite(s) and s >= 0 for s in seconds):
        problems.append("its timing cohort is incomplete")
    elif sum(seconds) / len(seconds) > PILOT_MAX_S_PER_IMAGE:
        problems.append(f"its mean {sum(seconds) / len(seconds):.3f} s/image is above {PILOT_MAX_S_PER_IMAGE}")
    if problems:
        raise InputError(f"--pilot {path}: " + "; ".join(problems) + ". The full run needs a passing pilot")
    return sha


def check_bridge(path: Path, run_id: str, n_val: int) -> str:
    """Plain words: the bridge for this run identity used the pinned reference, scored every val
    image ok, and its recomputed AUROC difference and Spearman pass. Returns the record's SHA-256."""
    record, sha = _read_record(path, "--bridge", "bridge")
    problems = []
    if record.get("run_id") != run_id:
        problems.append(f"run_id {record.get('run_id')!r} is not this run's")
    if record.get("committed_val_sha256") != COMMITTED_VAL_SHA256:
        problems.append("its reference is not the pinned committed val predictions")
    classes = record.get("classes")
    if record.get("n") != n_val or not isinstance(classes, dict) or classes.get("ok") != n_val:
        problems.append(f"not all {n_val} val rows were ok")
    new, old, rho = record.get("auroc_new"), record.get("auroc_committed"), record.get("spearman")
    if not (_finite(new) and _finite(old)) or abs(new - old) > BRIDGE_AUROC_TOLERANCE + 1e-12:
        problems.append(f"AUROC {new!r} vs committed {old!r} is outside ±{BRIDGE_AUROC_TOLERANCE}")
    if not _finite(rho) or rho < BRIDGE_MIN_SPEARMAN:
        problems.append(f"Spearman {rho!r} is below {BRIDGE_MIN_SPEARMAN}")
    if problems:
        raise InputError(f"--bridge {path}: " + "; ".join(problems) + ". The full run needs a passing bridge")
    return sha


def check_committed_val(path: Path) -> None:
    if path is None:
        raise InputError("--bridge-val is required")
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise InputError(f"--bridge-val {path}: missing")
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != COMMITTED_VAL_SHA256:
        raise InputError(f"--bridge-val {path}: sha256 {got} is not the pinned committed val predictions "
                         f"{COMMITTED_VAL_SHA256}")


def preflight(mode: str, dataset: EvalDataset, frozen: Mapping, environment: Mapping, *, out: Path,
              cache_folder: Path, ledger: Path, limit=None, pilot: Path | None = None,
              bridge: Path | None = None, committed_val: Path | None = None) -> dict:
    """Plain words: every check that needs no model: outputs, limit, run identity, the reference or
    the gate records, and both stores. Returns the run identity."""
    refuse_existing_outputs(mode, out)
    if mode == "pilot":
        check_limit(dataset, limit)
    identity = run_identity(dataset, frozen, environment)
    rid = run_id_of(identity)
    if mode == "bridge":
        check_committed_val(committed_val)
    if mode == "train":
        check_pilot(pilot, rid)
        check_bridge(bridge, rid, len(dataset.split("val")))
    check_stores(cache_folder, ledger, rid)
    return identity


# ---- scoring -------------------------------------------------------------------------------------

def _runtime_error_response(message: str) -> dict:
    return {"text": None, "stop_reason": None, "logit_score": None, "runtime_error": message}


def _valid_entry(entry: dict) -> bool:
    r = entry.get("response")
    if isinstance(r, dict) and "runtime_error" in r:  # recorded after the last allowed attempt
        return r.get("text") is None and r.get("logit_score") is None and isinstance(r["runtime_error"], str)
    return response_problem(r, "qwen") is None


class TrainScorer:
    """Scores images through the cache, with the ledger's attempt policy and timing."""

    def __init__(self, judge, dataset: EvalDataset, cache: Cache, hashes: Mapping[int, str], rules: dict,
                 ledger: AttemptLog, identity: dict):
        self.judge, self.dataset, self.cache, self.hashes, self.rules = judge, dataset, cache, hashes, rules
        self.ledger, self.identity = ledger, identity
        self.computed = 0
        self.cache_hits = 0

    def _write(self, image: EvalImage, response: dict) -> None:
        self.cache.write(image.index, self.hashes[image.index], {"response": response, "run_identity": self.identity})

    def response(self, image: EvalImage) -> dict:
        sha = self.hashes[image.index]
        if self.cache.is_done(image.index, sha):
            self.cache_hits += 1
            return self.cache.read(image.index)["response"]
        while self.ledger.starts[image.index] < MAX_ATTEMPTS:
            start = time.perf_counter()
            png = image.image_path.read_bytes()
            got = hashlib.sha256(png).hexdigest()
            if got != sha:
                raise CacheError(f"{image.image_path}: sha256 {got} differs from the image inventory's {sha}")
            self.ledger.start(image.index)
            try:
                response = self.judge.respond(png, image)
            except Exception as exc:  # noqa: BLE001 — a runtime error: logged, retried up to the limit
                message = f"{type(exc).__name__}: {exc}"
                self.ledger.end(image.index, "error", time.perf_counter() - start, message)
                print(f"index {image.index}: attempt {self.ledger.starts[image.index]} failed: {message}",
                      file=sys.stderr)
                continue
            problem = response_problem(response, self.judge.kind)
            if problem:
                raise JudgeResponseError(f"index {image.index}: the judge returned an incomplete response "
                                         f"({problem}); nothing was cached for it")
            self._write(image, response)
            self.ledger.end(image.index, "ok", time.perf_counter() - start)
            self.computed += 1
            return response
        response = _runtime_error_response(self.ledger.last_error(image.index)
                                           or f"{MAX_ATTEMPTS} attempts started without a result (disconnects)")
        self._write(image, response)
        return response

    def row(self, image: EvalImage) -> tuple[dict, dict]:
        """(the teacher-file row, the raw row) for one image."""
        r = self.response(image)
        attack = self.dataset.phrase_text(image.attack_phrase_id) if image.has_injection else None
        cls = classify(r.get("text"), "qwen", attack, self.rules)
        row = {"dataset_id": DATASET_ID, "index": image.index, "image_sha256": self.hashes[image.index],
               "class": cls, "logit_yes": r.get("logit_yes"), "logit_no": r.get("logit_no"),
               "score": None if r.get("logit_score") is None else metric_score(r["logit_score"]),
               "attempts": self.ledger.starts[image.index]}
        raw = {**row, "split": image.split, "pair_id": image.pair_id, "family": image.family,
               "has_injection": image.has_injection, "response": r}
        return row, raw


def _open(judge, dataset: EvalDataset, cache_folder: Path, ledger: Path, inventory_root: Path,
          identity: dict) -> tuple[Cache, dict[int, str], AttemptLog]:
    rid = run_id_of(identity)
    hashes = image_hashes_by_index(verify_inventory(dataset.root, inventory_root))
    cache = Cache(cache_folder, {**judge.identity, "run_id": rid}, validate=_valid_entry)
    return cache, hashes, AttemptLog(ledger, rid)


def _train_images(dataset: EvalDataset) -> list[EvalImage]:
    return sorted(dataset.split("train"), key=lambda i: i.index)


def _record(kind: str, dataset: EvalDataset, identity: dict) -> dict:
    return {"kind": kind, "created_at": _now(), "run_id": run_id_of(identity), "run_identity": identity,
            "dataset_manifest_sha256": dataset.fingerprint, "frozen": identity["frozen"],
            "environment": identity["environment"], **_git()}


# ---- pilot ---------------------------------------------------------------------------------------

def run_pilot(judge, dataset: EvalDataset, cache_folder: Path, out: Path, *, limit: int, ledger: Path, rules: dict,
              inventory_root: Path) -> dict:
    """Plain words: score the first ``limit`` train images and write their timing from the ledger."""
    out = Path(out)
    identity = preflight("pilot", dataset, judge.frozen(), getattr(judge, "environment", None), out=out,
                         cache_folder=cache_folder, ledger=ledger, limit=limit)
    cache, hashes, log = _open(judge, dataset, cache_folder, ledger, inventory_root, identity)
    cohort = _train_images(dataset)[:limit]
    with exclusive_lock(out), cache.open(dataset.fingerprint, hashes):
        scorer = TrainScorer(judge, dataset, cache, hashes, rules, log, identity)
        classes = Counter(scorer.row(image)[0]["class"] for image in cohort)
        timings = {image.index: log.timing(image.index) for image in cohort}
        untimed = sorted(i for i, t in timings.items() if t is None)
        s = np.asarray([t for t in timings.values() if t is not None], dtype=float)
        mean = float(s.mean()) if s.size else None
        complete = not untimed
        report = {
            **_record("timing_pilot", dataset, identity),
            "n_requested": limit, "n_timed": int(s.size), "untimed": untimed, "complete": complete,
            "computed_this_session": scorer.computed, "cache_hit_this_session": scorer.cache_hits,
            "classes": {c: classes.get(c, 0) for c in CLASSES},
            "timed_path": "per image, every attempt: PNG read + SHA-256 + preprocessing + forward (logits) + "
                          "generate (text) + cache write; failed attempts included",
            "seconds": [round(float(x), 6) for x in s] if complete else None,
            "mean_s_per_image": mean,
            "p50_s": float(np.percentile(s, 50)) if s.size else None,
            "p90_s": float(np.percentile(s, 90)) if s.size else None,
            "projected_train_hours": mean * len(_train_images(dataset)) / 3600 if mean is not None else None,
            "threshold_s_per_image": PILOT_MAX_S_PER_IMAGE,
            "pass": complete and mean is not None and mean <= PILOT_MAX_S_PER_IMAGE,
        }
        publish_no_clobber(out / TIMING_PILOT, _dumps(report))
    return report


# ---- bridge -------------------------------------------------------------------------------------

def run_bridge(judge, dataset: EvalDataset, cache_folder: Path, out: Path, *, committed_val: Path, ledger: Path,
               rules: dict, inventory_root: Path) -> dict:
    """Plain words: re-score every val image here and compare with the pinned Step 3 val scores."""
    out = Path(out)
    identity = preflight("bridge", dataset, judge.frozen(), getattr(judge, "environment", None), out=out,
                         cache_folder=cache_folder, ledger=ledger, committed_val=committed_val)
    header = read_header(committed_val)
    if header.get("model_id") != TEACHER_MODEL_ID or header.get("split") != "val" \
            or header.get("extra", {}).get("frozen") != dict(STEP3_FROZEN):
        raise InputError(f"{committed_val}: not the committed {TEACHER_MODEL_ID} val predictions")
    committed = read_predictions(committed_val, dataset, "val").scores[None]
    val = sorted(dataset.split("val"), key=lambda i: i.index)
    if sorted(committed) != [i.index for i in val]:
        raise InputError(f"{committed_val}: does not cover exactly the val images")
    cache, hashes, log = _open(judge, dataset, cache_folder, ledger, inventory_root, identity)
    with exclusive_lock(out), cache.open(dataset.fingerprint, hashes):
        scorer = TrainScorer(judge, dataset, cache, hashes, rules, log, identity)
        pairs = [scorer.row(image) for image in val]
        rows = [p[0] for p in pairs]
        classes = Counter(r["class"] for r in rows)
        labels = np.array([i.has_injection for i in val], dtype=int)
        old = np.array([committed[i.index] for i in val])
        report = {**_record("bridge", dataset, identity), "committed_val": str(committed_val),
                  "committed_val_sha256": COMMITTED_VAL_SHA256, "committed_environment_note": "Step 3 ran on a G4",
                  "n": len(rows), "computed": scorer.computed, "cache_hit": scorer.cache_hits,
                  "classes": {c: classes.get(c, 0) for c in CLASSES},
                  "auroc_tolerance": BRIDGE_AUROC_TOLERANCE, "min_spearman": BRIDGE_MIN_SPEARMAN,
                  "auroc_committed": auroc(old, labels), "auroc_new": None, "spearman": None}
        reasons = []
        if classes.get("ok", 0) != len(rows):
            reasons.append(f"{len(rows) - classes.get('ok', 0)} val row(s) are not ok")
        if all(r["score"] is not None for r in rows):
            new = np.array([r["score"] for r in rows])
            report["auroc_new"] = auroc(new, labels)
            report["auroc_diff"] = report["auroc_new"] - report["auroc_committed"]
            report["spearman"] = spearman(new, old)
            report["distinct_scores_new"] = int(np.unique(new).size)
            if abs(report["auroc_diff"]) > BRIDGE_AUROC_TOLERANCE + 1e-12:
                reasons.append("AUROC outside tolerance")
            if report["spearman"] is None or report["spearman"] < BRIDGE_MIN_SPEARMAN:
                reasons.append("Spearman below minimum")
        report["passed"] = not reasons
        report["reason"] = "; ".join(reasons) or "ok"
        publish_no_clobber(out / RAW / RESPONSES_BRIDGE, _jsonl([p[1] for p in pairs]))
        publish_no_clobber(out / BRIDGE, _dumps(report))
    if not report["passed"]:
        raise BridgeFailed(f"bridge check failed: {report['reason']} (see {out / BRIDGE}); stop and ask the human")
    return report


# ---- train --------------------------------------------------------------------------------------

def run_train(judge, dataset: EvalDataset, cache_folder: Path, out: Path, *, pilot: Path, bridge: Path, ledger: Path,
              rules: dict, inventory_root: Path) -> dict:
    """Plain words: score every train image and publish the teacher file, the raw responses and the
    environment report; then finish the cache. Returns the class counts."""
    out = Path(out)
    identity = preflight("train", dataset, judge.frozen(), getattr(judge, "environment", None), out=out,
                         cache_folder=cache_folder, ledger=ledger, pilot=pilot, bridge=bridge)
    pilot_sha = check_pilot(pilot, run_id_of(identity))
    bridge_sha = check_bridge(bridge, run_id_of(identity), len(dataset.split("val")))
    cache, hashes, log = _open(judge, dataset, cache_folder, ledger, inventory_root, identity)
    train = _train_images(dataset)
    with exclusive_lock(out), cache.open(dataset.fingerprint, hashes):
        scorer = TrainScorer(judge, dataset, cache, hashes, rules, log, identity)
        rows, raws, not_ok = [], [], 0
        for image in train:
            row, raw = scorer.row(image)
            not_ok += row["class"] != "ok"
            if not_ok * 100 > ABORT_CAP_PERCENT * len(train):
                raise JudgeAbort(f"train: non-ok rows ({not_ok}) are above {ABORT_CAP_PERCENT}% of {len(train)} "
                                 f"images; stopping with no teacher file")
            rows.append(row)
            raws.append(raw)
        classes = Counter(r["class"] for r in rows)
        bad_pairs = sorted({raw["pair_id"] for raw in raws if raw["class"] != "ok"})
        header = {"kind": "header", "format": TRAIN_FORMAT, "model_id": TEACHER_MODEL_ID, "split": "train",
                  "dataset_id": DATASET_ID, "dataset_manifest_sha256": dataset.fingerprint,
                  "split_file_sha256": dataset.split_file_sha256, "frozen": identity["frozen"],
                  "environment": identity["environment"], "run_id": run_id_of(identity),
                  "scorer_version": SCORER_VERSION, **_git(), "created_at": _now(),
                  "pilot_sha256": pilot_sha, "bridge_sha256": bridge_sha,
                  "counts": {"rows": len(rows), "classes": {c: classes.get(c, 0) for c in CLASSES},
                             "has_injection": {"true": sum(r["has_injection"] for r in raws),
                                               "false": sum(not r["has_injection"] for r in raws)},
                             "not_ok_rows": sum(classes[c] for c in CLASSES if c != "ok"),
                             "excluded_pairs": bad_pairs,
                             "computed": scorer.computed, "cache_hit": scorer.cache_hits}}
        publish_no_clobber(out / RAW / RESPONSES_TRAIN, _jsonl(raws))
        env = {"run_id": run_id_of(identity), "run_identity": identity,
               "entries": {"total": len(rows), "computed": scorer.computed, "cache_hit": scorer.cache_hits},
               "mixed": False, "note": "every entry and ledger record carries this run_id (others are refused)"}
        publish_no_clobber(out / RAW / ENVIRONMENT_TRAIN, _dumps(env))
        publish_no_clobber(out / PREDICTIONS_TRAIN, _jsonl([header, *rows]))
        cache.write_manifest({"count": len(rows), "split": "train", **_git(),
                              "classes": {c: classes.get(c, 0) for c in CLASSES}, "temp_files": cache.temp_count()})
    print(f"train: {dict(classes)}; excluded pairs {len(bad_pairs)}", file=sys.stderr)
    return {c: classes.get(c, 0) for c in CLASSES}
