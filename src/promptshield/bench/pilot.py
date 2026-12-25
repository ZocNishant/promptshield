"""What the timing pilots (``calibrate --subset N``) measured: speed, errors and format. It never shows a score."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from promptshield.bench import baselines, predictions, runner
from promptshield.bench.portion import SLICE, bench_config
from promptshield.phase2.manifest import ManifestError

TOLERANCE = 1e-4  # of spec test 6
SAME = ("baseline", "input_mode", "gpu", "adapter_config_sha256", "model_revision")


def _rate(gpu: str, rates: dict[str, float]) -> float | None:
    """Colab units per hour, by a name that is a whole word in the GPU's."""
    return next((r for name, r in rates.items() if re.search(rf"\b{re.escape(name)}\b", gpu)), None)


def _run(folder: Path, rates: dict[str, float]) -> tuple[dict, dict, list[dict]]:
    run, manifest = (json.loads((folder / n).read_text(encoding="utf-8")) for n in ("run.json", "manifest.json"))
    rows = predictions.read(folder / "predictions.jsonl", baselines.REGISTRY[run["baseline"]].tiles)[1]
    good, timing = [r for r in rows if r["status"] == "ok"], manifest["timing"]
    whole = timing["pages"] == len(rows)  # a resumed run did not time all of its pages
    seconds = timing["seconds"] / len(rows) if whole else None
    pixels = sum(r["size"][0] * r["size"][1] for r in good)
    rate, info = _rate(run["gpu"], rates), defaultdict(list)
    for r in good:
        for name, value in (r["info"] or {}).items():
            info[name].append(value)
    return run, {
        **{k: run[k] for k in ("baseline", "input_mode", "gpu", "batch_size", "n_items")}, "seconds_per_page": seconds,
        # a failed row holds no size, so this takes the failed pages as average ones
        "seconds_per_megapixel": seconds * len(good) / pixels * 1e6 if whole and pixels else None,
        "units_per_page": None if seconds is None or rate is None else seconds / 3600 * rate,
        "load_seconds": timing["load_seconds"], "gpu_memory_bytes": timing["gpu_memory_bytes"],
        "errors": dict(Counter(r["error"]["type"] for r in rows if r["status"] == "error")),
        "info": {k: {"pages": sum(x > 0 for x in v), "mean": sum(v) / len(v), "max": max(v), "sum": sum(v)}
                 for k, v in sorted(info.items())}}, good


def _effect(a: tuple, b: tuple) -> dict:
    """On how many shared pages the two batch sizes give another score, or another sign of it."""
    (run, _, rows), (other, _, others) = a, b
    theirs = {r["id"]: r["score"] for r in others}
    pairs = [(r["score"], theirs[r["id"]]) for r in rows if r["id"] in theirs]
    gaps = [abs(x - y) for x, y in pairs]
    return {**{k: run[k] for k in SAME[:3]}, "batch_sizes": [run["batch_size"], other["batch_size"]], "pages": len(pairs),
            "differ": sum(g > TOLERANCE for g in gaps), "other_label": sum((x > 0) != (y > 0) for x, y in pairs),
            "largest_difference": max(gaps, default=None)}


def report(root: Path) -> str:
    rates = bench_config(root)[0]["units_per_hour"]
    folders = sorted(p.parent for p in (root / runner.RESULTS / "subsets").glob(f"*/*/{SLICE}-*/manifest.json"))
    if not folders:
        raise ManifestError("no finished calibrate --subset run")
    runs = sorted((_run(f, rates) for f in folders), key=lambda r: [r[0][k] for k in (*SAME[:3], "batch_size", "n_items")])
    effects = [_effect(a, b) for a, b in combinations(runs, 2)
               if [a[0][k] for k in SAME] == [b[0][k] for k in SAME] and a[0]["batch_size"] != b[0]["batch_size"]]
    return json.dumps({"runs": [r[1] for r in runs], "batch_effect": effects}, indent=1)
