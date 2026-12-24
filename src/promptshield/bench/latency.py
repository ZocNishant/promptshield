"""Latency of one row: batch size 1, half real-clean dev pages and half held-out slice pages.

One timing boundary for every detector. The files are read, and the HTML decoded, before the timer starts; image decoding, preprocessing, the model
and output parsing are inside it (``runner.detect_one``). Warm-up calls use pages that are not in the sample. A session
cannot be resumed: nothing is written until every call is done.
"""

from __future__ import annotations

import os
import platform
import random
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from promptshield.bench import portion as pt
from promptshield.bench import predictions, runner
from promptshield.bench.baselines import Baseline
from promptshield.eval.publish import exclusive_lock
from promptshield.phase2.manifest import ManifestError


def draw(portions: list[pt.Portion], items: int, warmup: int, seed: int) -> tuple[list, list]:
    """(warm-up, sample) as (portion, entry) pairs: the sample is half from each portion, in a seeded order."""
    rng, spare, sample = random.Random(seed), [], []
    half, extra = items // 2, -(-warmup // 2)
    for portion in portions:
        if len(portion.entries) < half + extra:
            raise ManifestError(f"{portion.set_name} has too few pages for {items} items and {warmup} warm-up calls")
        picked = [(portion, e) for e in rng.sample(portion.entries, half + extra)]
        sample += picked[:half]
        spare += picked[half:]
    rng.shuffle(sample)
    return spare[:warmup], sample


def cpu_model() -> str:
    """The CPU's name, or "" if the system does not say. ``platform.processor()`` gives only "arm" on a Mac."""
    if platform.system() == "Darwin":
        done = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False)
        return done.stdout.strip()
    info = Path("/proc/cpuinfo")
    found = re.search(r"^model name\s*:\s*(.+)$", info.read_text(encoding="utf-8"), re.MULTILINE) if info.is_file() else None
    return found[1].strip() if found else ""


def measure(baseline: Baseline, mode: str, slice_data: Path, real_clean: Path, *, root: Path | None = None,
            device: str = "cpu", items: int | None = None, clock: Callable[[], float] = time.perf_counter) -> Path:
    root = runner.check_root(root)
    row, adapter = runner.row_identity(baseline, mode, root)
    env = runner.environment(root, device)
    config = pt.bench_config(root)[0]["latency"]
    items = config["items"] if items is None else items
    if items < 2 or items % 2:
        raise ManifestError(f"the number of items must be even and at least 2: {items}")
    portions = [pt.open_portion("evaluate", "real_clean", real_clean, root),
                pt.open_portion("calibrate", pt.SLICE, slice_data, root)]
    warmup, sample = draw(portions, items, config["warmup"], config["seed"])
    cpu = cpu_model()
    if env["gpu"] == "cpu" and not cpu:
        raise ManifestError("the CPU model is unknown, and a CPU latency run must record it")
    hardware = {"platform": platform.platform(), "cpu": cpu, "cpu_count": os.cpu_count(),
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}
    run = {"command": "latency", **row, "sets": {p.set_name: p.manifest_sha256 for p in portions}, "items": items,
           "hardware": hardware, **env}
    slug = re.sub(r"[^a-z0-9]+", "-", env["gpu"].lower()).strip("-")
    out = root / runner.RESULTS / baseline.name / mode / f"latency-{slug}"
    runner.check_folder(out, run)
    for portion in portions:
        portion.preflight([e for p, e in (*warmup, *sample) if p is portion])

    detector = baseline.load(device, adapter)
    limit = config["cpu_max_call_s"] if env["gpu"] == "cpu" else None
    for portion, entry in warmup:
        _time(detector, portion.read(entry), mode, clock)
    rows, stopped = [], False
    for portion, entry in sample:
        seconds, error = _time(detector, portion.read(entry), mode, clock)
        rows.append({"id": entry.id, "set": portion.set_name, "status": "error" if error else "ok",
                     "ms": None if error else seconds * 1000, "error": error})
        if limit is not None and seconds > limit:
            stopped = True
            break
    errors = sum(r["status"] == "error" for r in rows)
    with exclusive_lock(out):
        runner.check_folder(out, run)
        runner.write_atomic(out / "run.json", runner.json_bytes(run))
        runner.finish(out, "latency.jsonl", rows,
                      {"n_items": len(rows), "n_errors": errors, "stopped_early": stopped,
                       "valid": predictions.is_valid(errors, len(rows))})
    return out


def _time(detector, raw: pt.Raw, mode: str, clock: Callable[[], float]) -> tuple[float, str | None]:
    """Seconds for one call, and the exception's type if it failed."""
    try:
        given = pt.texts(raw, mode)
    except UnicodeDecodeError as exc:
        return 0.0, type(exc).__name__
    error = None
    start = clock()
    try:
        runner.detect_one(detector, raw, given)
    except Exception as exc:  # noqa: BLE001 - a failed call is recorded, not fatal
        error = type(exc).__name__
    return clock() - start, error
