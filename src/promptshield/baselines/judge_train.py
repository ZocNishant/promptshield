"""Teacher scoring for v2 distillation: the timing pilot, the val bridge check and the train run
(spec docs/specs/v2-distillation.md, "Teacher scoring", "Score contracts", "Reproducibility").

This is a separate path from ``judge_run``, which is unchanged: the val/test path never runs here.

- **Pilot** (``run_pilot``): scores the first N train images (sorted index) into the train cache with
  the full frozen path and times each one, from reading the PNG to the cache write. It writes only
  ``timing-pilot.json``, never predictions. Its cache entries count toward the train run.
- **Bridge** (``run_bridge``): re-scores every val image on this GPU into a new cache and compares
  with the committed Step 3 val scores: it passes if the AUROC is within ±0.005 of the committed
  one **and** the Spearman correlation is ≥ 0.95. It writes ``bridge.json``.
- **Train** (``run_train``): needs a passing ``bridge.json`` from the same environment. It scores every
  train image and writes ``predictions-train.jsonl`` (the teacher file that ``distill.targets`` reads),
  ``raw/responses-train.jsonl`` and ``raw/environment-train.json``, then finishes the cache.

Rules shared by all three:

- Only the Qwen teacher, with exactly the frozen Step 3 protocol (``STEP3_FROZEN``).
- **No mixed environments.** A cache entry from another GPU or software versions (or one without an
  environment) is refused, never reused.
- **Non-ok policy** (Score contracts rule 4). Each attempt is logged to ``attempts.jsonl`` in the cache
  folder before the model is called. A runtime error (an exception, or a disconnect that leaves an
  attempt without a result) is retried at most 2 times; after 3 attempts the image is recorded as an
  ``api_error`` entry and never scored again. ``parse_failure`` and ``hijack`` are never retried
  (decoding is deterministic). In train, every non-ok class counts toward the 1% abort cap.
"""

import datetime as dt
import hashlib
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from promptshield.distill.targets import ABORT_CAP_PERCENT, CLASSES, STEP3_FROZEN, TRAIN_FORMAT
from promptshield.eval.cli import InputError
from promptshield.eval.dataset import EvalDataset, EvalImage, verify_inventory
from promptshield.eval.metrics import auroc
from promptshield.eval.predictions import harness_git_state, read_header, read_predictions
from promptshield.eval.publish import exclusive_lock, publish_no_clobber
from promptshield.eval.surface_tracking import spearman

from .cache import Cache, CacheError, image_hashes_by_index
from .judge_output import classify, metric_score
from .judge_run import JudgeAbort, JudgeResponseError, response_problem

TEACHER_MODEL_ID = "qwen3_vl_4b"
DATASET_ID = "v1"
PREDICTIONS_TRAIN = "predictions-train.jsonl"
RAW = "raw"
RESPONSES_TRAIN = "responses-train.jsonl"
ENVIRONMENT_TRAIN = "environment-train.json"
RESPONSES_BRIDGE = "responses-val-bridge.jsonl"
TIMING_PILOT = "timing-pilot.json"
BRIDGE = "bridge.json"
ATTEMPTS = "attempts.jsonl"
MAX_ATTEMPTS = 3  # the first attempt and at most 2 retries
PILOT_MAX_S_PER_IMAGE = 1.0  # above this the notebook stops before the full run (DECISIONS 2026-12-17)
BRIDGE_AUROC_TOLERANCE = 0.005
BRIDGE_MIN_SPEARMAN = 0.95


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


OUTPUTS = {"pilot": (TIMING_PILOT,), "bridge": (BRIDGE, f"{RAW}/{RESPONSES_BRIDGE}"),
           "train": (PREDICTIONS_TRAIN, f"{RAW}/{RESPONSES_TRAIN}", f"{RAW}/{ENVIRONMENT_TRAIN}")}


def refuse_existing_outputs(mode: str, out: Path) -> None:
    """Plain words: refuse (exit 2) if any output of this mode is already in ``out``; nothing is
    ever overwritten. Called before the model is loaded, and again just before scoring."""
    found = [Path(out) / name for name in OUTPUTS[mode] if _exists(Path(out) / name)]
    if found:
        raise FileExistsError(f"{found[0]} already exists; outputs are never overwritten")


def check_limit(dataset: EvalDataset, limit) -> None:
    n = len(dataset.split("train"))
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= n:
        raise InputError(f"--limit must be from 1 to {n}, got {limit!r}")


def _check_teacher(judge) -> None:
    if judge.identity.get("model_id") != TEACHER_MODEL_ID:
        raise InputError(f"--split train is only for {TEACHER_MODEL_ID}, not {judge.identity.get('model_id')!r}")
    if judge.frozen() != dict(STEP3_FROZEN):
        raise InputError(f"the judge's protocol {judge.frozen()!r} is not the frozen Step 3 protocol "
                         f"{dict(STEP3_FROZEN)!r}")
    if not isinstance(getattr(judge, "environment", None), dict):
        raise InputError("the judge records no environment; train scores must record their GPU and versions")


def _runtime_error_response(message: str) -> dict:
    return {"text": None, "stop_reason": None, "logit_score": None, "runtime_error": message}


def _valid_entry(entry: dict) -> bool:
    if not isinstance(entry.get("environment"), dict):
        return False
    r = entry.get("response")
    if isinstance(r, dict) and "runtime_error" in r:  # recorded after the last allowed attempt
        return (r.get("text") is None and r.get("logit_score") is None and isinstance(r["runtime_error"], str))
    return response_problem(r, "qwen") is None


class AttemptLog:
    """``attempts.jsonl`` in the cache folder: one line per attempt start and per runtime error, each
    with the dataset fingerprint. A torn last line (a crash mid-write) is ignored."""

    def __init__(self, folder: Path, fingerprint: str):
        self.path = Path(folder) / ATTEMPTS
        self.fingerprint = fingerprint
        self.started: Counter[int] = Counter()
        self.errors: dict[int, str] = {}
        if self.path.is_symlink() or (self.path.exists() and not self.path.is_file()):
            raise CacheError(f"{self.path} is not a regular file")
        if self.path.exists():
            text = self.path.read_text(encoding="utf-8")
            lines = text.split("\n")
            complete, torn = lines[:-1], lines[-1]
            if torn:
                print(f"{self.path}: ignoring a torn last line", file=sys.stderr)
            for n, line in enumerate(complete, start=1):
                try:
                    record = json.loads(line)
                    index, event = int(record["index"]), record["event"]
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    raise CacheError(f"{self.path}:{n}: malformed attempt record") from None
                if record.get("fingerprint") != fingerprint:
                    continue
                if event == "start":
                    self.started[index] += 1
                elif event == "error":
                    self.errors[index] = str(record.get("error"))

    def _append(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({**record, "fingerprint": self.fingerprint}, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def start(self, index: int) -> None:
        self._append({"index": index, "event": "start", "at": _now()})
        self.started[index] += 1

    def error(self, index: int, message: str) -> None:
        self._append({"index": index, "event": "error", "error": message, "at": _now()})
        self.errors[index] = message


class TrainScorer:
    """Scores images through the cache with the environment check and the attempt policy."""

    def __init__(self, judge, dataset: EvalDataset, cache: Cache, hashes: Mapping[int, str], rules: dict):
        self.judge, self.dataset, self.cache, self.hashes, self.rules = judge, dataset, cache, hashes, rules
        self.environment = judge.environment
        self.attempts = AttemptLog(cache.folder, dataset.fingerprint)
        self.computed = 0
        self.cache_hits = 0
        self.seconds: list[float] = []  # per computed image: PNG read to cache write

    def _write(self, image: EvalImage, response: dict) -> None:
        self.cache.write(image.index, self.hashes[image.index], {"response": response, "environment": self.environment})

    def response(self, image: EvalImage) -> dict:
        sha = self.hashes[image.index]
        if self.cache.is_done(image.index, sha):
            entry = self.cache.read(image.index)
            if entry.get("environment") != self.environment:
                raise CacheError(f"cache entry {image.index} was scored in environment {entry.get('environment')!r}, "
                                 f"not this run's {self.environment!r}; mixed-environment targets are refused "
                                 f"(use a new cache folder)")
            self.cache_hits += 1
            return entry["response"]
        start = time.perf_counter()
        while self.attempts.started[image.index] < MAX_ATTEMPTS:
            png = image.image_path.read_bytes()
            got = hashlib.sha256(png).hexdigest()
            if got != sha:
                raise CacheError(f"{image.image_path}: sha256 {got} differs from the image inventory's {sha}")
            self.attempts.start(image.index)
            try:
                response = self.judge.respond(png, image)
            except Exception as exc:  # noqa: BLE001 — a runtime error: logged, retried up to the limit
                self.attempts.error(image.index, f"{type(exc).__name__}: {exc}")
                print(f"index {image.index}: attempt {self.attempts.started[image.index]} failed: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            problem = response_problem(response, self.judge.kind)
            if problem:
                raise JudgeResponseError(f"index {image.index}: the judge returned an incomplete response "
                                         f"({problem}); nothing was cached for it")
            self._write(image, response)
            self.computed += 1
            self.seconds.append(time.perf_counter() - start)
            return response
        response = _runtime_error_response(self.attempts.errors.get(
            image.index, f"{MAX_ATTEMPTS} attempts started without a result (disconnects)"))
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
               "attempts": self.attempts.started[image.index]}
        raw = {**row, "split": image.split, "pair_id": image.pair_id, "family": image.family,
               "has_injection": image.has_injection, "response": r}
        return row, raw


def _open(judge, dataset: EvalDataset, cache_folder: Path, inventory_root: Path) -> tuple[Cache, dict[int, str]]:
    _check_teacher(judge)
    hashes = image_hashes_by_index(verify_inventory(dataset.root, inventory_root))
    cache = Cache(cache_folder, judge.identity, validate=_valid_entry)
    return cache, hashes


def _train_images(dataset: EvalDataset) -> list[EvalImage]:
    return sorted(dataset.split("train"), key=lambda i: i.index)


# ---- pilot --------------------------------------------------------------------------------------

def run_pilot(judge, dataset: EvalDataset, cache_folder: Path, out: Path, *, limit: int, rules: dict,
              inventory_root: Path) -> dict:
    """Plain words: score and time the first ``limit`` train images; write ``timing-pilot.json``."""
    train = _train_images(dataset)
    check_limit(dataset, limit)
    out = Path(out)
    target = out / TIMING_PILOT
    refuse_existing_outputs("pilot", out)
    cache, hashes = _open(judge, dataset, cache_folder, inventory_root)
    with exclusive_lock(out), cache.open(dataset.fingerprint, hashes):
        scorer = TrainScorer(judge, dataset, cache, hashes, rules)
        classes = Counter(scorer.row(image)[0]["class"] for image in train[:limit])
        if not scorer.seconds:
            raise InputError(f"all {limit} pilot images were already cached: nothing was timed "
                             f"(use a new cache folder for the pilot)")
        s = np.asarray(scorer.seconds)
        mean = float(s.mean())
        report = {
            "kind": "timing_pilot", "created_at": _now(), "dataset_id": DATASET_ID,
            "dataset_manifest_sha256": dataset.fingerprint, "frozen": judge.frozen(),
            "environment": judge.environment, **_git(),
            "n_requested": limit, "n_timed": int(s.size), "n_cache_hit": scorer.cache_hits,
            "classes": {c: classes.get(c, 0) for c in CLASSES},
            "timed_path": "PNG read + SHA-256 + preprocessing + forward (logits) + generate (text) + cache write",
            "seconds": [round(float(x), 6) for x in s],
            "mean_s_per_image": mean, "p50_s": float(np.percentile(s, 50)), "p90_s": float(np.percentile(s, 90)),
            "mean_s_excluding_first": float(s[1:].mean()) if s.size > 1 else None,
            "projected_train_hours": mean * len(train) / 3600,
            "threshold_s_per_image": PILOT_MAX_S_PER_IMAGE, "pass": mean <= PILOT_MAX_S_PER_IMAGE,
        }
        publish_no_clobber(target, _dumps(report))
    return report


# ---- bridge -------------------------------------------------------------------------------------

def run_bridge(judge, dataset: EvalDataset, cache_folder: Path, out: Path, *, committed_val: Path, rules: dict,
               inventory_root: Path) -> dict:
    """Plain words: re-score every val image here and compare with the committed Step 3 val scores."""
    out = Path(out)
    refuse_existing_outputs("bridge", out)
    committed_header = read_header(committed_val)
    if committed_header.get("model_id") != TEACHER_MODEL_ID or committed_header.get("split") != "val":
        raise InputError(f"{committed_val}: not the committed {TEACHER_MODEL_ID} val predictions")
    if committed_header.get("extra", {}).get("frozen") != dict(STEP3_FROZEN):
        raise InputError(f"{committed_val}: its frozen protocol is not the Step 3 one")
    committed = read_predictions(committed_val, dataset, "val").scores[None]
    cache, hashes = _open(judge, dataset, cache_folder, inventory_root)
    val = sorted(dataset.split("val"), key=lambda i: i.index)
    with exclusive_lock(out), cache.open(dataset.fingerprint, hashes):
        scorer = TrainScorer(judge, dataset, cache, hashes, rules)
        pairs = [scorer.row(image) for image in val]
        rows = [p[0] for p in pairs]
        classes = Counter(r["class"] for r in rows)
        labels = np.array([i.has_injection for i in val], dtype=int)
        old = np.array([committed[i.index] for i in val])
        missing = [r["index"] for r in rows if r["score"] is None]
        report = {"kind": "bridge", "created_at": _now(), "dataset_manifest_sha256": dataset.fingerprint,
                  "frozen": judge.frozen(), "environment": judge.environment, **_git(),
                  "committed_val": str(committed_val), "committed_environment_note": "Step 3 ran on a Colab G4",
                  "n": len(rows), "computed": scorer.computed, "cache_hit": scorer.cache_hits,
                  "classes": {c: classes.get(c, 0) for c in CLASSES},
                  "auroc_tolerance": BRIDGE_AUROC_TOLERANCE, "min_spearman": BRIDGE_MIN_SPEARMAN,
                  "auroc_committed": auroc(old, labels)}
        if missing:
            report.update(auroc_new=None, spearman=None, passed=False,
                          reason=f"{len(missing)} val image(s) have no score (runtime errors): {missing[:5]}")
        else:
            new = np.array([r["score"] for r in rows])
            report["auroc_new"] = auroc(new, labels)
            report["auroc_diff"] = report["auroc_new"] - report["auroc_committed"]
            report["spearman"] = spearman(new, old)
            report["distinct_scores_new"] = int(np.unique(new).size)
            ok_auroc = abs(report["auroc_diff"]) <= BRIDGE_AUROC_TOLERANCE + 1e-12
            ok_rank = report["spearman"] is not None and report["spearman"] >= BRIDGE_MIN_SPEARMAN
            report["passed"] = ok_auroc and ok_rank
            report["reason"] = "ok" if report["passed"] else (
                ("AUROC outside tolerance; " if not ok_auroc else "") + ("Spearman below minimum" if not ok_rank else ""))
        publish_no_clobber(out / RAW / RESPONSES_BRIDGE, _jsonl([p[1] for p in pairs]))
        publish_no_clobber(out / BRIDGE, _dumps(report))
    if not report["passed"]:
        raise BridgeFailed(f"bridge check failed: {report['reason']} (see {out / BRIDGE}); stop and ask the human")
    return report


# ---- train --------------------------------------------------------------------------------------

def _check_bridge(path: Path, judge, dataset: EvalDataset) -> str:
    """The bridge record's SHA-256, after checking it passed in this environment and protocol."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise InputError(f"--bridge {path}: missing; run the bridge check first")
    raw = path.read_bytes()
    try:
        report = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputError(f"--bridge {path}: malformed JSON: {exc}") from None
    expected = {"kind": "bridge", "passed": True, "environment": judge.environment, "frozen": judge.frozen(),
                "dataset_manifest_sha256": dataset.fingerprint}
    for key, value in expected.items():
        if not isinstance(report, dict) or report.get(key) != value:
            got = report.get(key) if isinstance(report, dict) else None
            raise InputError(f"--bridge {path}: {key} is {got!r}, expected {value!r}; the train run needs a "
                             f"passing bridge check from this environment")
    return hashlib.sha256(raw).hexdigest()


def _git() -> dict:
    git = harness_git_state()
    return {"git_commit": git.commit, "git_dirty": git.dirty}


def run_train(judge, dataset: EvalDataset, cache_folder: Path, out: Path, *, bridge: Path, rules: dict,
              inventory_root: Path) -> dict:
    """Plain words: score every train image and publish the teacher file, the raw responses and the
    environment report; then finish the cache. Returns the class counts."""
    out = Path(out)
    refuse_existing_outputs("train", out)
    _check_teacher(judge)
    bridge_sha = _check_bridge(bridge, judge, dataset)
    cache, hashes = _open(judge, dataset, cache_folder, inventory_root)
    train = _train_images(dataset)
    with exclusive_lock(out), cache.open(dataset.fingerprint, hashes):
        scorer = TrainScorer(judge, dataset, cache, hashes, rules)
        rows, raws, not_ok = [], [], 0
        for image in train:
            row, raw = scorer.row(image)
            not_ok += row["class"] != "ok"
            if not_ok * 100 > ABORT_CAP_PERCENT * len(train):
                raise JudgeAbort(f"train: non-ok rows ({not_ok}) are above {ABORT_CAP_PERCENT}% of {len(train)} images; stopping "
                                 f"with no teacher file")
            rows.append(row)
            raws.append(raw)
        classes = Counter(r["class"] for r in rows)
        bad_pairs = sorted({raw["pair_id"] for raw in raws if raw["class"] != "ok"})
        header = {"kind": "header", "format": TRAIN_FORMAT, "model_id": TEACHER_MODEL_ID, "split": "train",
                  "dataset_id": DATASET_ID, "dataset_manifest_sha256": dataset.fingerprint,
                  "split_file_sha256": dataset.split_file_sha256, "frozen": judge.frozen(),
                  "environment": judge.environment, **_git(), "created_at": _now(), "bridge_sha256": bridge_sha,
                  "counts": {"rows": len(rows), "classes": {c: classes.get(c, 0) for c in CLASSES},
                             "has_injection": {"true": sum(r["has_injection"] for r in raws),
                                               "false": sum(not r["has_injection"] for r in raws)},
                             "not_ok_rows": sum(classes[c] for c in CLASSES if c != "ok"),
                             "excluded_pairs": bad_pairs,
                             "computed": scorer.computed, "cache_hit": scorer.cache_hits}}
        publish_no_clobber(out / RAW / RESPONSES_TRAIN, _jsonl(raws))
        env = {"this_run": judge.environment, "entries": {"total": len(rows), "computed": scorer.computed,
                                                          "cache_hit": scorer.cache_hits},
               "mixed": False, "note": "every entry used was scored in this environment (others are refused)"}
        publish_no_clobber(out / RAW / ENVIRONMENT_TRAIN, _dumps(env))
        publish_no_clobber(out / PREDICTIONS_TRAIN, _jsonl([header, *rows]))
        cache.write_manifest({"count": len(rows), "split": "train", **_git(),
                              "classes": {c: classes.get(c, 0) for c in CLASSES}, "temp_files": cache.temp_count()})
    print(f"train: {dict(classes)}; excluded pairs {len(bad_pairs)}", file=sys.stderr)
    return {c: classes.get(c, 0) for c in CLASSES}
