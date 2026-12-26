"""Latency of one row: batch size 1, half real-clean dev pages and half held-out slice pages.

One timing boundary for every detector. The files are read, and the HTML decoded, before the timer starts; image decoding, preprocessing, the model
and output parsing are inside it (``runner.detect_one``). Warm-up calls use pages that are not in the sample. On a CPU, one
call over the limit stops the session, also in the warm-up; then that call is the only one recorded, with its number. A session
cannot be resumed: nothing is written until every call is done.
"""

from __future__ import annotations

import math
import os
import platform
import random
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from promptshield.bench import portion as pt
from promptshield.bench import predictions, runner
from promptshield.bench.baselines import Baseline
from promptshield.bench.tiles import Policy
from promptshield.eval.publish import exclusive_lock
from promptshield.phase2.manifest import ManifestError


def configured_items(config: dict, baseline: Baseline, gpu: str) -> int:
    """How many pages a session times. Any other number is a pilot."""
    return config["cpu_vlm_items" if baseline.vlm and gpu == "cpu" else "items"]


def folder_name(gpu: str) -> str:
    return f"latency-{runner.slug(gpu)}"


def draw(pages: Mapping[str, Sequence], items: int, warmup: int, seed: int) -> tuple[list, list]:
    """(warm-up, sample) as (set name, page) pairs: the sample is half from each set, in a seeded order. It depends
    only on the order of the pages (by id), so the ids alone give the same sample."""
    rng, spare, sample = random.Random(seed), [], []
    half, extra = items // 2, -(-warmup // 2)
    for name, entries in pages.items():
        if len(entries) < half + extra:
            raise ManifestError(f"{name} has too few pages for {items} items and {warmup} warm-up calls")
        picked = [(name, e) for e in rng.sample(entries, half + extra)]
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
    planned = configured_items(config, baseline, env["gpu"])
    items = planned if items is None else items
    if items < 2 or items % 2:
        raise ManifestError(f"the number of items must be even and at least 2: {items}")
    portions = [pt.open_portion("evaluate", "real_clean", real_clean, root),
                pt.open_portion("calibrate", pt.SLICE, slice_data, root)]
    by_name = {p.set_name: p for p in portions}
    drawn = draw({name: p.entries for name, p in by_name.items()}, items, config["warmup"], config["seed"])
    warmup, sample = ([(by_name[name], entry) for name, entry in pairs] for pairs in drawn)
    cpu = cpu_model()
    if env["gpu"] == "cpu" and not cpu:
        raise ManifestError("the CPU model is unknown, and a CPU latency run must record it")
    hardware = {"platform": platform.platform(), "cpu": cpu, "cpu_count": os.cpu_count(),
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}
    run = {"command": "latency", **row, "sets": {p.set_name: p.manifest_sha256 for p in portions}, "items": items,
           "hardware": hardware, **env}
    out = root / runner.RESULTS / baseline.name / mode / folder_name(env["gpu"])
    if items != planned:  # a pilot: never where the results table looks
        out = root / runner.RESULTS / "subsets" / baseline.name / mode / f"{out.name}-{items}"
    runner.check_folder(out, run)
    for portion in portions:
        portion.preflight([e for p, e in (*warmup, *sample) if p is portion])

    detector = baseline.load(device, adapter)
    limit = config["cpu_max_call_s"] if env["gpu"] == "cpu" else None

    def calls(pages: list) -> tuple[list[dict], bool]:
        rows = []
        for portion, entry in pages:
            seconds, error = _time(detector, portion.read(entry), mode, clock, baseline.tiles)
            rows.append({"id": entry.id, "set": portion.set_name, "status": "error" if error else "ok",
                         "ms": None if error else seconds * 1000, "error": error})
            if limit is not None and seconds > limit:
                return rows, True
        return rows, False

    rows, stopped = calls(warmup)
    in_warmup = len(rows) if stopped else None  # the slow call's number, from 1
    if stopped:
        rows = rows[-1:]
    else:
        rows, stopped = calls(sample)  # the warm-up calls are not counted
    errors = sum(r["status"] == "error" for r in rows)
    with exclusive_lock(out):
        runner.check_folder(out, run)
        runner.write_atomic(out / "run.json", runner.json_bytes(run))
        runner.finish(out, "latency.jsonl", rows,
                      {"n_items": len(rows), "n_errors": errors, "stopped_early": stopped, "stopped_in_warmup": in_warmup,
                       "valid": predictions.is_valid(errors, len(rows))})
    return out


def check_calls(calls: Sequence[dict], sample: Sequence[tuple[str, str]], stopped: bool, limit: float | None) -> None:
    """``ValueError`` unless ``measure`` could have written these calls for this sample of (set name, id): all of them
    in order, or, after a call over ``limit`` seconds, the part up to that call. ``limit``: ``None`` on a GPU. For a session
    that stopped in its warm-up, ``sample`` is the page of that one call."""
    if not isinstance(stopped, bool) or (stopped and limit is None):
        raise ValueError(f"stopped_early is {stopped!r}")
    if not calls or [(c["set"], c["id"]) for c in calls] != list(sample[:len(calls)]):
        raise ValueError("the calls are not the configured sample, in its order")
    if not stopped and len(calls) != len(sample):
        raise ValueError(f"{len(calls)} of {len(sample)} calls, and no early stop")
    for c in calls:
        timed = isinstance(c["ms"], float | int) and not isinstance(c["ms"], bool) and 0 <= c["ms"] < math.inf
        if not (timed if c["status"] == "ok" else c["status"] == "error" and c["ms"] is None):
            raise ValueError(f"an inconsistent call: {c['id']}")
    slow = [c["ms"] is not None and limit is not None and c["ms"] > limit * 1000 for c in calls]
    # a failed call has no time, so a stop on one cannot be checked
    if any(slow[:-1]) or slow[-1] and not stopped or stopped and not slow[-1] and calls[-1]["status"] == "ok":
        raise ValueError("the early stop does not fit the calls' times")


def _time(detector, raw: pt.Raw, mode: str, clock: Callable[[], float], policy: Policy | None) -> tuple[float, str | None]:
    """Seconds for one call, and the exception's type if it failed."""
    try:
        given = pt.texts(raw, mode)
    except UnicodeDecodeError as exc:
        return 0.0, type(exc).__name__
    error = None
    start = clock()
    try:
        runner.detect_one(detector, raw, given, policy)
    except Exception as exc:  # noqa: BLE001 - a failed call is recorded, not fatal
        error = type(exc).__name__
    return clock() - start, error
