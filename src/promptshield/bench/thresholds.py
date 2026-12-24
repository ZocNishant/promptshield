"""One thresholds file per row (baseline x input mode). ``bench thresholds`` (follow-up 7) computes it. The runner only
reads it, and only if it is committed and belongs to exactly this row and its committed calibration run."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from promptshield.bench import predictions
from promptshield.bench.portion import SLICE, slice_ids, slice_sha256
from promptshield.phase2 import final_guard as fg
from promptshield.phase2.manifest import ManifestError
from promptshield.phase2.split import parse_json

FOLDER = "results/phase2/thresholds"
# t is the lowest distinct slice score, of a control or an attack page, with FPR <= 1% on the slice's control pages;
# "inf" if there is none
RULE = "phase2-threshold-v1"
FIELDS = {"rule", "baseline", "model_revision", "weights_sha256", "input_mode", "adapter_config_sha256", "t", "fpr",
          "recall", "n_controls", "n_attacks", "n_failed", "predictions_sha256", "slice_manifest_sha256"}


def path(root: Path, baseline: str, mode: str) -> Path:
    return Path(root) / FOLDER / f"{baseline}__{mode}.json"


def check_calibration(root: Path, row: dict, data: bytes, rel: str) -> None:
    """Refuse predictions that are not a complete ``calibrate`` run of exactly this row on the pinned slice. Their
    path names only the baseline and the mode, so an older revision's file can sit there."""
    ids, split_sha256 = slice_ids(root)
    expected = row | {"command": "calibrate", "set": SLICE, "portion": "slice", "subset": False,
                      "set_manifest_sha256": slice_sha256(root), "split_sha256": split_sha256,
                      "thresholds_sha256": None}
    try:
        header, rows = predictions.parse(data, rel)
        differs = [k for k, v in expected.items() if header["run"][k] != v]
    except (ValueError, KeyError, TypeError) as exc:
        raise ManifestError(f"{rel} is not a predictions file: {type(exc).__name__}: {exc}") from exc
    if differs:
        raise ManifestError(f"{rel} is not this row's calibration: {differs} differ")
    if header["threshold"] is not None or sorted(r["id"] for r in rows) != ids:
        raise ManifestError(f"{rel} does not hold every page of the slice, scored without a threshold")


def load(root: Path, row: dict) -> tuple[float, str]:
    """``t`` and the file's SHA-256, from the bytes at ``HEAD``. ``row``: the run's identity fields."""
    rel = path(Path(), row["baseline"], row["input_mode"]).as_posix()
    data = fg._at_head(root, rel)
    body = parse_json(data, rel)
    if not isinstance(body, dict) or set(body) != FIELDS:
        raise ManifestError(f"{rel}: wrong fields")
    calibration = f"results/phase2/{row['baseline']}/{row['input_mode']}/{SLICE}/predictions.jsonl"
    calibrated = fg._at_head(root, calibration)
    expected = row | {"rule": RULE, "slice_manifest_sha256": slice_sha256(root),
                      "predictions_sha256": hashlib.sha256(calibrated).hexdigest()}
    if differs := [k for k, v in expected.items() if body[k] != v]:
        raise ManifestError(f"{rel} is not this row's thresholds file: {differs} differ")
    check_calibration(root, row, calibrated, calibration)
    t = body["t"]
    if t != "inf" and (isinstance(t, bool) or not isinstance(t, int | float) or not math.isfinite(t)):
        raise ManifestError(f'{rel}: t is not a finite number or "inf": {t!r}')
    return float(t), hashlib.sha256(data).hexdigest()
