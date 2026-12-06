"""The Step 4 threshold rule ``val_clean_fpr<=0.05`` (spec "Evaluation and statistics → Threshold rule").

t is the smallest distinct val score whose val clean FPR is at most 5%; a score at or above t
predicts injected. If no finite threshold meets the rule, the record says ``predict_none`` (null
threshold), which predicts nothing injected.

Two separate entry points share ``compute_record``:

- the **publisher** (val only, before Lock 2) writes ``val_threshold.json`` no-clobber, and if a
  file is already there it writes nothing and hands over to the verifier; it never opens a test file;
- the **verifier** (test-inference preflight, ``evaluate``, ``compare``, the summary) recomputes the
  complete record from the frozen val predictions and refuses any difference, a missing file, or a
  non-portable value.

An arm is a folder of ``seed-N/`` single-model folders. Its ensemble row's record lives in
``<arm>/ensemble/val_threshold.json`` (DECISIONS 2026-12-05, Step 4d, decision 2).

The legacy best-F1 record (``val_threshold.py``) is untouched; it has no ``"rule"`` key, and the
verifier refuses it.
"""

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from .cli import first_difference
from .dataset import EvalDataset
from .metrics import _sweep
from .predictions import PredictionsError, predictions_name, read_predictions
from .publish import publish_no_clobber
from .val_threshold import THRESHOLD_FILE, mean_over_seeds

RULE = "val_clean_fpr<=0.05"
MAX_FPR_DENOMINATOR = 20  # FPR <= 1/20, compared exactly in integers: 20·fp <= n_clean
ENSEMBLE = "ensemble"
SEED_FOLDER = re.compile(r"seed-(.*)")
RECORD_KEYS = ("rule", "val_predictions_sha256", "model_id", "dataset_manifest_sha256", "headline", "seeds")


class ThresholdRuleError(PredictionsError):
    """A threshold record is missing, non-portable, or differs from the one recomputed from val. Exit 2."""


def check_rule(rule: str) -> None:
    """Plain words: refuse any rule but the one Step 4 fixed."""
    if rule != RULE:
        raise ThresholdRuleError(f"unknown threshold rule {rule!r}; the only Step 4 rule is {RULE!r}")


def rule_point(scores, labels) -> dict:
    """Plain words: the smallest distinct score whose clean false-alarm rate is at most 5%.

    The sweep goes from the highest score down; the clean count at or above a score only grows, so
    the last score still within 5% is the answer. Tied scores move together. If even the highest
    score has more than 5% of clean images at or above it, nothing finite qualifies: predict_none.
    """
    thresholds, _, fp, _, n_neg = _sweep(np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool))
    best = None
    for t, f in zip(thresholds, fp):
        if MAX_FPR_DENOMINATOR * int(f) > n_neg:
            break
        best = (float(t), int(f))
    if best is None:
        return {"mode": "predict_none", "threshold": None, "achieved_val_clean_fpr": 0.0}
    return {"mode": "value", "threshold": best[0], "achieved_val_clean_fpr": best[1] / n_neg}


def predict(scores, point: dict) -> np.ndarray:
    """Plain words: which images a record's point calls injected (none for predict_none)."""
    scores = np.asarray(scores, dtype=float)
    if point["mode"] == "predict_none":
        return np.zeros(scores.shape, dtype=bool)
    return scores >= point["threshold"]


def compute_record(model_id: str, dataset: EvalDataset, val_scores: dict[int | None, dict[int, float]],
                   val_predictions_sha256: str) -> dict:
    """Plain words: the complete record, from val scores only. The headline uses one score per
    image (the seed mean for a seeded single file); a seeded single file also gets one point per seed."""
    images = dataset.split("val")
    labels = np.array([i.has_injection for i in images], dtype=bool)

    def point(scores: dict[int, float]) -> dict:
        return rule_point(np.array([scores[i.index] for i in images]), labels)

    seeds = {}
    if set(val_scores) != {None}:
        seeds = {str(seed): point(val_scores[seed]) for seed in sorted(val_scores)}
    return {"rule": RULE, "val_predictions_sha256": val_predictions_sha256, "model_id": model_id,
            "dataset_manifest_sha256": dataset.fingerprint, "headline": point(mean_over_seeds(val_scores)),
            "seeds": seeds}


def record_bytes(record: dict) -> bytes:
    return (json.dumps(record, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def publish_record(path: Path, record: dict) -> bool:
    """Plain words: write the record once. True if written; False if a file is already there (the
    caller then verifies it). Never overwrites."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        return False
    try:
        publish_no_clobber(path, record_bytes(record))
    except FileExistsError:
        return False
    return True


def _refuse_constant(name: str):
    raise ValueError(f"non-portable JSON value {name}")


def _check_point(point, where: str) -> None:
    if not isinstance(point, dict) or set(point) != {"mode", "threshold", "achieved_val_clean_fpr"}:
        raise ThresholdRuleError(f"{where}: a point needs exactly mode, threshold and achieved_val_clean_fpr")
    t = point["threshold"]
    if point["mode"] == "value":
        if isinstance(t, bool) or not isinstance(t, int | float) or not math.isfinite(t):
            raise ThresholdRuleError(f'{where}: "mode": "value" needs a finite threshold, got {t!r}')
    elif point["mode"] == "predict_none":
        if t is not None:
            raise ThresholdRuleError(f'{where}: "mode": "predict_none" needs a null threshold, got {t!r}')
    else:
        raise ThresholdRuleError(f"{where}: unknown mode {point['mode']!r}")


def verify_record(path: Path, record: dict) -> None:
    """Plain words: refuse unless ``path`` holds exactly ``record``, in portable JSON."""
    path = Path(path)
    if path.is_symlink():
        raise ThresholdRuleError(f"{path}: is a symlink; a threshold record must be a regular file")
    if not path.exists():
        raise ThresholdRuleError(f"{path}: missing; publish the val threshold before any test inference")
    if not path.is_file():
        raise ThresholdRuleError(f"{path}: not a regular file")
    try:
        found = json.loads(path.read_text(encoding="utf-8"), parse_constant=_refuse_constant)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ThresholdRuleError(f"{path}: unreadable or not portable JSON: {exc}") from None
    if not isinstance(found, dict) or set(found) != set(RECORD_KEYS):
        keys = sorted(found) if isinstance(found, dict) else type(found).__name__
        raise ThresholdRuleError(f"{path}: not a {RULE} record (keys {keys}); a legacy best-F1 record is refused")
    if found["rule"] != RULE:
        raise ThresholdRuleError(f"{path}: rule {found['rule']!r}, expected {RULE!r}")
    _check_point(found["headline"], f"{path}: headline")
    if not isinstance(found["seeds"], dict):
        raise ThresholdRuleError(f"{path}: seeds must be an object")
    for seed, point in found["seeds"].items():
        _check_point(point, f"{path}: seed {seed}")
    diff = first_difference(found, record)
    if diff:
        raise ThresholdRuleError(f"{path}: differs from the record recomputed from val at {diff}; val or the "
                                 f"threshold changed after it was frozen")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def folder_record(folder: Path, dataset: EvalDataset, model_id: str | None = None) -> dict:
    """Plain words: the record recomputed from ``folder``'s val predictions (and nothing else)."""
    val_path = Path(folder) / predictions_name("val")
    val = read_predictions(val_path, dataset, "val")
    return compute_record(model_id or val.header["model_id"], dataset, val.scores, file_sha256(val_path))


def publish_folder(folder: Path, dataset: EvalDataset, model_id: str | None = None,
                   record_path: Path | None = None) -> tuple[dict, bool]:
    """Plain words: the publisher for one model folder. Writes the record if none is there; if one
    is, writes nothing and verifies it. Returns the record and whether it was written."""
    record = folder_record(folder, dataset, model_id)
    path = Path(record_path) if record_path else Path(folder) / THRESHOLD_FILE
    written = publish_record(path, record)
    if not written:
        verify_record(path, record)
    return record, written


def verify_folder(folder: Path, dataset: EvalDataset, model_id: str | None = None,
                  record_path: Path | None = None) -> dict:
    """Plain words: the verifier for one model folder; returns the verified record."""
    record = folder_record(folder, dataset, model_id)
    verify_record(Path(record_path) if record_path else Path(folder) / THRESHOLD_FILE, record)
    return record


def seed_folders(arm: Path) -> dict[int, Path]:
    """Plain words: an arm's ``seed-N/`` folders by seed; refuse a non-integer seed or an empty arm."""
    arm = Path(arm)
    if not arm.is_dir():
        raise ThresholdRuleError(f"{arm}: no such arm folder")
    out = {}
    for child in sorted(arm.iterdir()):
        m = SEED_FOLDER.fullmatch(child.name)
        if not m:
            continue
        if not child.is_dir() or not re.fullmatch(r"0|[1-9][0-9]*", m.group(1)):
            raise ThresholdRuleError(f"{child}: a seed folder must be seed-<non-negative integer>")
        out[int(m.group(1))] = child
    if not out:
        raise ThresholdRuleError(f"{arm}: an arm needs at least one seed-N folder")
    return dict(sorted(out.items()))


def _arm_val(arm: Path, dataset: EvalDataset) -> tuple[str, dict[int, dict[int, float]]]:
    """The arm's shared model id and each seed's val scores; each seed folder is one unseeded model."""
    ids, scores = {}, {}
    for seed, folder in seed_folders(arm).items():
        val = read_predictions(folder / predictions_name("val"), dataset, "val")
        if set(val.scores) != {None}:
            raise ThresholdRuleError(f"{folder}: a seed folder must hold one unseeded model, found seeds "
                                     f"{sorted(val.scores)}")
        ids[seed] = val.header["model_id"]
        scores[seed] = val.scores[None]
    if len(set(ids.values())) != 1:
        raise ThresholdRuleError(f"{arm}: seed folders name different models: {ids}")
    return next(iter(ids.values())), scores


def ensemble_val_sha256(arm: Path) -> str:
    """Plain words: the ensemble record's val hash: SHA-256 of the seed val files' hashes, one per
    line, in ascending seed order."""
    hashes = [file_sha256(folder / predictions_name("val")) for folder in seed_folders(arm).values()]
    return hashlib.sha256("\n".join(hashes).encode("utf-8")).hexdigest()


def ensemble_record(arm: Path, dataset: EvalDataset) -> dict:
    model_id, scores = _arm_val(arm, dataset)
    return compute_record(f"{model_id}:{ENSEMBLE}", dataset, {None: mean_over_seeds(scores)},
                          ensemble_val_sha256(arm))


def publish_arm(arm: Path, dataset: EvalDataset) -> dict[str, dict]:
    """Plain words: publish (or verify) every seed's record, then the ensemble's. Val only."""
    arm = Path(arm)
    out = {}
    for seed, folder in seed_folders(arm).items():
        out[f"seed-{seed}"], _ = publish_folder(folder, dataset)
    record = ensemble_record(arm, dataset)
    (arm / ENSEMBLE).mkdir(exist_ok=True)
    path = arm / ENSEMBLE / THRESHOLD_FILE
    if not publish_record(path, record):
        verify_record(path, record)
    out[ENSEMBLE] = record
    return out


def verify_arm(arm: Path, dataset: EvalDataset, record_root: Path | None = None) -> dict[str, dict]:
    """Plain words: verify every seed's record and the ensemble's; return them. ``record_root``
    (default: the arm) holds the records in the same layout: ``seed-N/`` and ``ensemble/``."""
    arm = Path(arm)
    root = Path(record_root) if record_root else arm
    out = {f"seed-{seed}": verify_folder(folder, dataset, record_path=root / folder.name / THRESHOLD_FILE)
           for seed, folder in seed_folders(arm).items()}
    record = ensemble_record(arm, dataset)
    verify_record(root / ENSEMBLE / THRESHOLD_FILE, record)
    out[ENSEMBLE] = record
    return out
