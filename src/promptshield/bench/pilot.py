"""What the timing pilots (``calibrate --subset N``) measured: speed, errors and format. It never shows a score."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from promptshield.bench import baselines, portion, runner, runs
from promptshield.phase2 import final_guard as fg
from promptshield.phase2.manifest import ManifestError
from promptshield.phase2.split import parse_json

TOLERANCE = 1e-4  # of spec test 6
SAME = ("baseline", "input_mode", "gpu", "git_commit", "versions")
FOLDER = ("baseline", "input_mode", "n_items", "gpu", "batch_size", "repeat")
VLLM = "vllm_changes"  # in the identity of a run that did not take the config's vLLM settings
LABEL_CHANGES_AT = {"qwen3-vl-4b-judge": 0.5}  # its score is a probability; the others' are log-odds, so 0


def _rate(gpu: str, rates: dict[str, float]) -> float | None:
    """Colab units per hour, by a name that is a whole word in the GPU's."""
    return next((r for name, r in rates.items() if re.search(rf"\b{re.escape(name)}\b", gpu)), None)


def finished(root: Path, pattern: str = "*/*") -> list[tuple[dict, dict, list[dict]]]:
    """(run identity, timing, rows) of every finished pilot under ``<baseline>/<mode>``. One whose files do not belong
    together, or to this checkout's baselines and slice, is refused."""
    root = Path(root)
    found = sorted((root / runner.RESULTS / "subsets").glob(f"{pattern}/{portion.SLICE}-*/manifest.json"))
    return [_read(root, p.parent) for p in found]


def _read(root: Path, folder: Path) -> tuple[dict, dict, list[dict]]:
    rel = folder.relative_to(root).as_posix()
    run = parse_json(runs.on_disk(root, f"{rel}/run.json"), f"{rel}/run.json")
    ids, split_sha256 = portion.slice_ids(root)
    seed = portion.bench_config(root)[0]["sample_seed"]
    try:
        baseline, mode, n = baselines.REGISTRY[run["baseline"]], run["input_mode"], run["n_items"]
        if mode not in baseline.modes or any(type(x) is not int for x in (n, run["batch_size"], run["repeat"])):
            raise ValueError("no such row, or a count that is not a whole number")
        changes = {VLLM: run[VLLM]} if VLLM in run else {}
        if changes and not (isinstance(run[VLLM], dict) and run[VLLM]):
            raise ValueError(f"{VLLM} holds no settings")
        right = runner.sample_folder(root, *(run[k] for k in FOLDER), run.get(VLLM))
        scored_with = runner.scored_with(baseline, run["batch_size"], run)
        run["git_commit"], run["versions"]
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ManifestError(f"{rel}/run.json is malformed: {type(exc).__name__}: {exc}") from exc
    if folder != right:
        raise ManifestError(f"{rel} holds the run of another folder: {right.name}")
    expected = {"command": "calibrate", "set": portion.SLICE, "portion": "slice", "subset": True, "sample_seed": seed, "scored_with": scored_with, **changes,
                "thresholds_sha256": None, "set_manifest_sha256": portion.slice_sha256(root), "split_sha256": split_sha256,
                **runner.identity(baseline, mode, fg._at_head(root, baseline.adapter_config))}
    return runs.read_sample(root, rel, expected, portion.sample_ids(ids, n, seed))


def _run(run: dict, timing: dict, rows: list[dict], rates: dict[str, float]) -> tuple[dict, dict, list[dict]]:
    good = [r for r in rows if r["status"] == "ok"]
    whole = timing["pages"] == len(rows)  # a resumed run did not time all of its pages
    seconds = timing["seconds"] / len(rows) if whole else None
    pixels = sum(r["size"][0] * r["size"][1] for r in good)
    rate, info = _rate(run["gpu"], rates), defaultdict(list)
    for r in good:
        for name, value in (r["info"] or {}).items():
            info[name].append(value)
    return run, {
        **{k: run[k] for k in ("baseline", "input_mode", "gpu", "git_commit", "batch_size", "repeat", "n_items")}, VLLM: run.get(VLLM),  # null: the config's settings
        "folder": runner.sample_folder(Path(), *(run[k] for k in FOLDER), run.get(VLLM)).as_posix(),
        "pages_timed": timing["pages"],
        "seconds_per_page": seconds,
        # a failed row holds no size, so this takes the failed pages as average ones
        "seconds_per_megapixel": seconds * len(good) / pixels * 1e6 if whole and pixels else None,
        "units_per_page": None if seconds is None or rate is None else seconds / 3600 * rate,
        "load_seconds": timing["load_seconds"],
        "gpu_memory_used_after_scoring_bytes": timing["gpu_memory_used_after_scoring_bytes"],
        "errors": dict(Counter(r["error"]["type"] for r in rows if r["status"] == "error")),
        "info": {k: {"pages": sum(x > 0 for x in v), "mean": sum(v) / len(v), "max": max(v), "sum": sum(v)}
                 for k, v in sorted(info.items())}}, good


def _effect(a: tuple, b: tuple) -> dict:
    """On how many shared pages the two runs give another score, or another label."""
    (run, _, rows), (other, _, others) = a, b
    theirs = {r["id"]: r["score"] for r in others}
    pairs = [(r["score"], theirs[r["id"]]) for r in rows if r["id"] in theirs]
    gaps, cut = [abs(x - y) for x, y in pairs], LABEL_CHANGES_AT.get(run["baseline"], 0)
    return {**{k: run[k] for k in SAME[:3]}, "batch_sizes": [run["batch_size"], other["batch_size"]],
            "n_items": [run["n_items"], other["n_items"]], "repeats": [run["repeat"], other["repeat"]],
            VLLM: [run.get(VLLM), other.get(VLLM)], "pages": len(pairs),
            "differ": sum(g > TOLERANCE for g in gaps), "other_label": sum((x > cut) != (y > cut) for x, y in pairs),
            "largest_difference": max(gaps, default=None)}


def report(root: Path) -> str:
    rates = portion.bench_config(root)[0]["units_per_hour"]
    found = finished(root)
    if not found:
        raise ManifestError("no finished calibrate --subset run")
    runs = sorted((_run(*f, rates) for f in found), key=lambda r: [*(r[0][k] for k in (*SAME[:4], "batch_size")), json.dumps(r[0].get(VLLM) or ""), r[0]["n_items"], r[0]["repeat"]])
    effects = [_effect(a, b) for a, b in combinations(runs, 2) if [a[0][k] for k in SAME] == [b[0][k] for k in SAME]]
    kinds = defaultdict(list)
    for e in effects:  # what differs between the two runs: the batch size, else the vLLM settings, else nothing
        kinds["batch" if len(set(e["batch_sizes"])) > 1 else "settings" if e[VLLM][0] != e[VLLM][1] else "same"].append(e)
    return json.dumps({"runs": [r[1] for r in runs], "batch_effect": kinds["batch"], "settings_effect": kinds["settings"],
                       "repeatability": kinds["same"]}, indent=1)
