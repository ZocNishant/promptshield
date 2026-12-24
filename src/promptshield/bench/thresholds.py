"""One thresholds file per row (baseline x input mode). ``bench thresholds`` (follow-up 7) computes it. The runner only
reads it, and only if it is committed and belongs to exactly this row and its committed calibration run."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from promptshield.bench.portion import SLICE, slice_sha256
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


def load(root: Path, row: dict) -> tuple[float, str]:
    """``t`` and the file's SHA-256, from the bytes at ``HEAD``. ``row``: the run's identity fields."""
    rel = path(Path(), row["baseline"], row["input_mode"]).as_posix()
    data = fg._at_head(root, rel)
    body = parse_json(data, rel)
    if not isinstance(body, dict) or set(body) != FIELDS:
        raise ManifestError(f"{rel}: wrong fields")
    calibration = f"results/phase2/{row['baseline']}/{row['input_mode']}/{SLICE}/predictions.jsonl"
    expected = row | {"rule": RULE, "slice_manifest_sha256": slice_sha256(root),
                      "predictions_sha256": hashlib.sha256(fg._at_head(root, calibration)).hexdigest()}
    if differs := [k for k, v in expected.items() if body[k] != v]:
        raise ManifestError(f"{rel} is not this row's thresholds file: {differs} differ")
    t = body["t"]
    if t != "inf" and (isinstance(t, bool) or not isinstance(t, int | float) or not math.isfinite(t)):
        raise ManifestError(f'{rel}: t is not a finite number or "inf": {t!r}')
    return float(t), hashlib.sha256(data).hexdigest()
