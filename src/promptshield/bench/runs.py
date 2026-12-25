"""Reading a finished run back from ``HEAD``. Calibration, evaluation and latency runs all go through here, so none of
them is used unless its manifest, its identity and its results belong together."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping
from pathlib import Path

from promptshield.bench import baselines, predictions
from promptshield.phase2 import final_guard as fg
from promptshield.phase2.manifest import ManifestError
from promptshield.phase2.split import parse_json


def committed(root: Path, rel: str) -> set[str]:
    """The files at ``HEAD`` under a folder, as paths relative to it."""
    out = fg._git(root, "ls-tree", "-r", "-z", "--name-only", "HEAD", "--", f"{rel}/").decode()
    return {p.removeprefix(f"{rel}/") for p in out.split("\0") if p}


def exists(root: Path, rel: str) -> bool:
    """Whether a finished run is committed there. A folder that holds anything else is refused."""
    names, folder = committed(root, rel), Path(root) / rel
    if not names and not (folder.is_dir() and any(not p.name.startswith(".") for p in folder.iterdir())):
        return False
    if not {"manifest.json", "run.json"} <= names:
        raise ManifestError(f"{rel} is a partial or uncommitted run")
    return True


def on_disk(root: Path, rel: str) -> bytes:
    """For the BrowseSafe++ test runs, which are never committed."""
    path = Path(root) / rel
    if path.is_symlink() or not path.is_file():
        raise ManifestError(f"missing file: {rel}")
    return path.read_bytes()


def read(root: Path, rel: str, name: str, expected: Mapping,
         load: Callable[[Path, str], bytes] = fg._at_head) -> tuple[dict, dict, bytes, str]:
    """(manifest, run identity, the results file's bytes, its SHA-256), if they belong together and to ``expected``."""
    # the manifest last: a run that stopped before writing it has everything else
    data, run_data, manifest_data = (load(root, f"{rel}/{n}") for n in (name, "run.json", "manifest.json"))
    manifest, run = parse_json(manifest_data, f"{rel}/manifest.json"), parse_json(run_data, f"{rel}/run.json")
    try:
        named = {f["path"]: f["sha256"] for f in manifest["files"]}
        differs = [k for k, v in expected.items() if run[k] != v]
    except (KeyError, TypeError) as exc:
        raise ManifestError(f"{rel} is malformed: {type(exc).__name__}: {exc}") from exc
    digest = hashlib.sha256(data).hexdigest()
    if named != {name: digest, "run.json": hashlib.sha256(run_data).hexdigest()}:
        raise ManifestError(f"{rel}: the committed files are not the ones its manifest names")
    if differs:
        raise ManifestError(f"{rel} is a run of another row or input: {differs} differ")
    return manifest, run, data, digest


def read_predictions(root: Path, rel: str, expected: Mapping, threshold: float | None,
                     load: Callable[[Path, str], bytes] = fg._at_head) -> tuple[list[dict], str]:
    """The checked rows and the file's SHA-256, scored in this run and at this threshold. ``expected`` names the
    baseline, whose tile policy the rows must follow."""
    policy = baselines.REGISTRY[expected["baseline"]].tiles
    _, run, data, digest = read(root, rel, "predictions.jsonl", expected, load)
    try:
        header, rows = predictions.parse(data, rel, policy)
        same = header["run"] == run and header["threshold"] == threshold
    except (ValueError, KeyError, TypeError) as exc:
        raise ManifestError(f"{rel}/predictions.jsonl is not a predictions file: {type(exc).__name__}: {exc}") from exc
    if not same:
        raise ManifestError(f"{rel}/predictions.jsonl is not from this run or threshold")
    return rows, digest


def read_sample(root: Path, rel: str, expected: Mapping, ids: list[str]) -> tuple[dict, dict, list[dict]]:
    """(run identity, timing, rows) of a finished ``calibrate --subset`` run on disk, if ``runner.score`` can have written it
    for ``expected`` and these pages."""
    manifest, run, _, _ = read(root, rel, "predictions.jsonl", expected, on_disk)
    rows, _ = read_predictions(root, rel, run, None, on_disk)
    errors = sum(r["status"] == "error" for r in rows)
    if [r["id"] for r in rows] != ids or run["n_items"] != len(ids):
        raise ManifestError(f"{rel}: the pages are not the seeded sample")
    try:
        counts = {k: manifest[k] for k in ("n_items", "n_errors", "valid")}
        timing = manifest["timing"]
        times = [timing["load_seconds"], timing["seconds"]]
        memory = timing["gpu_memory_used_after_scoring_bytes"]
        ok = (counts == {"n_items": len(rows), "n_errors": errors, "valid": predictions.is_valid(errors, len(rows))}
              and type(timing["pages"]) is int and 0 <= timing["pages"] <= len(rows)
              and all(type(t) in (int, float) and 0 <= t < math.inf for t in times)
              and (memory is None or type(memory) is int and memory >= 0))
    except (KeyError, TypeError) as exc:
        raise ManifestError(f"{rel}/manifest.json is malformed: {type(exc).__name__}: {exc}") from exc
    if not ok:
        raise ManifestError(f"{rel}/manifest.json does not fit the predictions")
    return run, timing, rows
