"""Scoring one row (baseline x input mode) on one set.

The code that runs must be the code that is checked: the only root is the checkout this package was imported from.
Its commit supplies the adapter config, the thresholds and the settings, as the same bytes that are hashed.

Every refusal that can be known up front, a bad input file included, comes before anything is written or the detector
is loaded (``ManifestError``, exit 2). Then:
- ``run.json``, the run's identity, is written first. An unfinished folder is resumed only if it is identical.
- ``items/`` gets one file per item. A failed item is recorded and the run goes on; a failed write, or an input that
  does not match the manifest, stops it. A resumed run reuses an item, errors included, if its file is well formed and
  its input hash and page size are the same.
- ``predictions.jsonl``, then ``manifest.json``, which marks the run finished.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from PIL import UnidentifiedImageError

from promptshield import gpu
from promptshield.bench import portion as pt
from promptshield.bench import predictions, runs, thresholds
from promptshield.bench.baselines import Baseline
from promptshield.bench.interface import MODES, Detection, check_detection
from promptshield.bench.tiles import Policy
from promptshield.eval.publish import exclusive_lock, publish_no_clobber
from promptshield.phase2 import final_guard as fg
from promptshield.phase2.manifest import ManifestError, sha256_file
from promptshield.phase2.real_clean_capture import _atomic as write_atomic

CHECKOUT = Path(__file__).resolve().parents[3]  # tests replace it; nothing else may
RESULTS = "results/phase2"
TEST_SET = "browsesafepp_test"  # its licence forbids publishing test content
PACKAGES = ("pillow", "torch", "transformers", "tokenizers", "vllm", "onnxruntime", "rapidocr", "opencv-python-headless",
            "pytesseract")


MODEL_PACKAGES = ("pillow", "torch", "transformers", "tokenizers", "vllm")  # those that a generative row's score goes through


clock = time.perf_counter  # tests replace it


def check_root(root: Path | None) -> Path:
    """``CHECKOUT``. Any other ``root`` is refused: its clean tree and unlock would vouch for code that is not running."""
    checkout = CHECKOUT.resolve()
    if root is not None and Path(root).resolve() != checkout:
        raise ManifestError(f"{root} is not the checkout that this code was imported from ({checkout})")
    return checkout


def check_flags(root: Path) -> None:
    """Refuse a checkout where git was told not to look at some tracked file: ``git status`` would then call the tree
    clean whatever that file holds, source code included. ``ls-files -v`` shows ``S`` for skip-worktree and a lower
    case letter for assume-unchanged."""
    entries = fg._git(root, "ls-files", "-v", "-z").decode("utf-8", "surrogateescape").split("\0")
    if hidden := [e[2:] for e in entries if e and (e[0] == "S" or e[0].islower())]:
        raise ManifestError(f"assume-unchanged or skip-worktree is set, so git hides changes to: {hidden[:5]} "
                            f"({len(hidden)} in all); clear it with git update-index --no-assume-unchanged "
                            "--no-skip-worktree")


def slug(gpu: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-")


def gpu_memory(device: str) -> int | None:
    """Bytes in use on the GPU by every process: vLLM runs the model in one of its own. vLLM reserves memory for its cache up
    front, so this is what the run holds, not the least that the model needs."""
    if not device.startswith("cuda"):
        return None
    import torch

    free, total = torch.cuda.mem_get_info(device)
    return total - free


def check_device(baseline: Baseline, device: str) -> None:
    if baseline.scoring_devices is not None and device not in baseline.scoring_devices:
        raise ManifestError(f"{baseline.name} scores on {' or '.join(baseline.scoring_devices)} only, not on {device!r}")


def scored_with(baseline: Baseline, batch_size: int, env: dict) -> dict | None:
    """What a generative row's scores depend on beside its identity: small numerical differences can change the text that it
    writes, and so its label. A threshold holds only for scores made with the same. ``None`` for the other rows."""
    if not baseline.vlm:
        return None
    return {"batch_size": batch_size, "gpu": env["gpu"],
            "versions": {k: v for k, v in env["versions"].items() if k in MODEL_PACKAGES}}


def sample_folder(root: Path, baseline: str, mode: str, sample: int, gpu_name: str, batch_size: int, repeat: int = 1,
                  vllm: dict | None = None) -> Path:
    name = (f"{pt.SLICE}-{sample}-{slug(gpu_name)}-b{batch_size}" + (f"-r{repeat}" if repeat > 1 else "")
            + (f"-{slug(json.dumps(vllm, sort_keys=True))}" if vllm else ""))
    return Path(root) / RESULTS / "subsets" / baseline / mode / name


def output_folder(root: Path, baseline: str, mode: str, set_name: str, subset_sha256: str | None = None) -> Path:
    if set_name == TEST_SET:
        return Path(root) / "data/phase2" / TEST_SET / baseline / mode
    if subset_sha256:
        return Path(root) / RESULTS / "subsets" / baseline / mode / f"{set_name}-{subset_sha256[:12]}"
    return Path(root) / RESULTS / baseline / mode / set_name


def check_output(root: Path, set_name: str, folder: Path) -> None:
    if set_name == TEST_SET and (Path(root) / "data").resolve() not in Path(folder).resolve().parents:
        raise ManifestError(f"{TEST_SET} output must be under data/: {folder}")


def versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    if program := shutil.which("tesseract"):
        done = subprocess.run([program, "--version"], capture_output=True, text=True, check=False)
        out["tesseract"] = (done.stdout or done.stderr).partition("\n")[0].strip()
    return out


def row_identity(baseline: Baseline, mode: str, root: Path) -> tuple[dict, bytes]:
    """Which row this is, and the adapter config's bytes at ``HEAD``. Refuses a dirty tree, or one
    whose changes git hides."""
    if mode not in baseline.modes:
        raise ManifestError(f"{baseline.name} has no input mode {mode!r}, only {sorted(baseline.modes)}")
    check_flags(root)
    fg.check_clean(root)
    config = fg._at_head(root, baseline.adapter_config)
    return identity(baseline, mode, config), config


def identity(baseline: Baseline, mode: str, config: bytes) -> dict:
    return {"baseline": baseline.name, "model_revision": baseline.model_revision,
            "weights_sha256": baseline.weights_sha256, "input_mode": mode,
            "adapter_config_sha256": hashlib.sha256(config).hexdigest()}


def head(root: Path) -> str:
    return fg._git(root, "rev-parse", "HEAD").decode().strip()


def environment(root: Path, device: str) -> dict:
    return {"git_commit": head(root), "gpu": gpu.describe(device)["gpu"],
            "versions": versions(), "bench_config_sha256": pt.bench_config(root)[1]}


def check_folder(out: Path, run: dict) -> None:
    """Refuse a finished folder, and an unfinished one that a different run (or none) started."""
    if (out / "manifest.json").exists():
        raise ManifestError(f"a finished run exists: {out}; delete it by hand to run again")
    if not out.exists() or not [p for p in out.iterdir() if not p.name.startswith(".")]:
        return
    if not (out / "run.json").is_file():
        raise ManifestError(f"{out} is not empty and has no run.json")
    try:
        old = json.loads((out / "run.json").read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ManifestError(f"{out}/run.json is not JSON: {exc}") from exc
    if differs := sorted(k for k in {*old, *run} if k not in old or k not in run or old[k] != run[k]):
        raise ManifestError(f"cannot resume {out}: {differs} differ from its run.json")


def detect_one(detector, raw: pt.Raw, given: tuple[str | None, str | None],
               policy: Policy | None) -> tuple[Detection, tuple[int, int]]:
    """Decode and detect: exactly what the latency timer covers. ``given``: from ``portion.texts``. Also gives the
    page's size."""
    item = pt.to_item(raw, given)
    detection = detector.detect(item)
    check_detection(detection, item.screenshot.size, policy)
    return detection, item.screenshot.size


def detect_many(detector, raws: list[pt.Raw], mode: str, threshold: float | None,
                policy: Policy | None) -> list[dict]:
    if len(raws) > 1 and hasattr(detector, "detect_batch"):
        try:
            items = [pt.to_item(raw, pt.texts(raw, mode)) for raw in raws]
            found = detector.detect_batch(items)
            for item, detection in zip(items, found, strict=True):
                if not isinstance(detection, Exception):
                    check_detection(detection, item.screenshot.size, policy)
            return [predictions.failed(raw, d) if isinstance(d, Exception)
                    else predictions.scored(raw, d, item.screenshot.size, threshold)
                    for raw, item, d in zip(raws, items, found, strict=True)]
        except Exception as exc:  # noqa: BLE001 - one bad item fails the whole batch; only that item is an error
            print(f"batch of {len(raws)} failed ({type(exc).__name__}): scoring it one by one", file=sys.stderr)
    rows = []
    for raw in raws:
        try:
            rows.append(predictions.scored(raw, *detect_one(detector, raw, pt.texts(raw, mode), policy), threshold))
        except Exception as exc:  # noqa: BLE001 - a failed item is recorded, not fatal
            rows.append(predictions.failed(raw, exc))
    return rows


def item_path(out: Path, item_id: str) -> Path:
    return out / "items" / f"{hashlib.sha256(item_id.encode()).hexdigest()[:32]}.json"


def reusable(out: Path, raw: pt.Raw, threshold: float | None, policy: Policy | None) -> dict | None:
    try:
        row = json.loads(item_path(out, raw.id).read_text(encoding="utf-8"))
        predictions.check_row(row, threshold, policy)
        if row["size"] is not None and tuple(row["size"]) != pt.image_size(raw.screenshot):
            return None
    except (FileNotFoundError, ValueError, UnidentifiedImageError):  # the last: a scored page that is no image
        return None
    return row if (row["id"], row["input_sha256"]) == (raw.id, raw.input_sha256) else None


def batches(raws: Iterable[pt.Raw], size: int) -> Iterator[list[pt.Raw]]:
    batch = []
    for raw in raws:
        batch.append(raw)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def json_bytes(body: dict) -> bytes:
    return (json.dumps(body, indent=1) + "\n").encode()


def finish(out: Path, name: str, rows: list[dict], summary: dict) -> None:
    """Write the results file, then the manifest that marks the run finished."""
    write_atomic(out / name, "".join(predictions.dumps(r) + "\n" for r in rows).encode())
    files = [{"path": n, "sha256": sha256_file(out / n)} for n in sorted((name, "run.json"))]
    publish_no_clobber(out / "manifest.json", json_bytes(summary | {"files": files}))


def score(command: str, baseline: Baseline, mode: str, set_name: str, data: Path, *, root: Path | None = None,
          device: str = "cpu", batch_size: int | None = None, subset: bool = False,
          sample: int | None = None, repeat: int = 1, vllm: dict | None = None) -> Path:
    """Score every item and return the output folder. ``command``: ``calibrate``, ``evaluate`` or ``final``.
    ``batch_size``: the baseline's own if not given. ``sample``: ``calibrate`` scores only that many pages of the slice, in a
    folder of its own: a pilot, which never gives a threshold. A finished pilot of the same run is checked and kept.
    ``repeat``: 2 or more scores the same pages again, as another pilot. ``vllm``: a pilot with
    other vLLM settings than the config's (``None``: vLLM's own default), to see whether they change a score."""
    root = check_root(root)
    batch_size = baseline.batch_size if batch_size is None else batch_size
    if batch_size < 1:
        raise ManifestError("the batch size must be at least 1")
    if sample is not None and command != "calibrate":
        raise ManifestError("only calibrate takes a sample of its pages")
    if repeat < 1 or (repeat > 1 and sample is None):
        raise ManifestError("repeat must be at least 1, and only a sample can be repeated")
    if vllm is not None and sample is None:
        raise ManifestError("only a sample can take other vLLM settings")
    if baseline.vlm and sample is None and batch_size != baseline.batch_size:
        raise ManifestError(f"{baseline.name} has a fixed batch size of {baseline.batch_size}; only calibrate --subset takes another")
    check_device(baseline, device)
    row, config = row_identity(baseline, mode, root)
    if vllm is not None:
        committed, config = config, with_vllm(config, vllm)
        if json.loads(config) == json.loads(committed):
            raise ManifestError(f"these vLLM settings are the config's own: {vllm}")
    at_once = json.loads(config).get("vllm", {}).get("max_num_seqs")
    if at_once is not None and batch_size > at_once:
        raise ManifestError(f"vLLM would split a batch of {batch_size}: max_num_seqs is {at_once}")
    if set_name == "wainjectbench" and MODES[mode]:
        raise ManifestError(f"wainjectbench has no HTML or task, so it cannot be scored in mode {mode}")
    env = environment(root, device)
    threshold, threshold_sha = (None, None) if command == "calibrate" else thresholds.load(root, row)
    used = scored_with(baseline, batch_size, env)
    if command != "calibrate" and (then := thresholds.scored_with(root, row)) != used:
        differs = sorted(k for k in used or then if not used or not then or used[k] != then.get(k))
        raise ManifestError(f"the threshold of {baseline.name} was scored with another {' and '.join(differs)}: {then}, now {used}")
    # not fg.make_row: it hashes the checkout's files, and the run uses the committed ones
    guard_row = row | {"thresholds_sha256": threshold_sha}
    items = pt.open_portion(command, set_name, data, root, subset=subset, row=guard_row)
    drawn = {}
    if sample is not None:
        drawn = {"sample_seed": pt.bench_config(root)[0]["sample_seed"], "repeat": repeat}
        if vllm is not None:
            drawn["vllm_changes"] = vllm
        items = items.sample(sample, drawn["sample_seed"])
    run = {"command": command, **row, "set": set_name, "portion": items.name, "subset": subset or bool(drawn), **drawn,
           "set_manifest_sha256": items.manifest_sha256, "split_sha256": items.split_sha256,
           "thresholds_sha256": threshold_sha, "n_items": len(items.entries), "batch_size": batch_size,
           "scored_with": used, **env}
    out = items.final_folder or output_folder(root, baseline.name, mode, set_name,
                                              items.manifest_sha256 if subset else None)
    if drawn:
        out = sample_folder(root, baseline.name, mode, sample, env["gpu"], batch_size, repeat, vllm)
        if (out / "manifest.json").exists():
            runs.read_sample(root, out.relative_to(root).as_posix(), run, [e.id for e in items.entries])
            return out
    check_output(root, set_name, out)
    check_folder(out, run)
    items.preflight()
    with exclusive_lock(out):
        check_folder(out, run)  # again: another run may have used the folder before we got the lock
        if not (out / "run.json").exists():
            write_atomic(out / "run.json", json_bytes(run))
        rows, timing = _score_items(items, out, lambda: baseline.load(device, config), mode, threshold, batch_size,
                                    baseline.tiles, device)
        errors = sum(r["status"] == "error" for r in rows)
        header = {"kind": "header", "run": run, "threshold": "inf" if threshold == math.inf else threshold,
                  "n_items": len(rows), "created_at": datetime.now(UTC).isoformat()}
        finish(out, "predictions.jsonl", [header, *rows],
               {"n_items": len(rows), "n_errors": errors, "valid": predictions.is_valid(errors, len(rows)),
                "timing": timing})
    return out


def vllm_settings(text: str) -> object:
    try:
        return json.loads(text)
    except ValueError as exc:
        raise ManifestError(f"--vllm is not JSON: {exc}") from exc


def with_vllm(config: bytes, changes: object) -> bytes:
    """The adapter config with other vLLM settings."""
    body = json.loads(config)
    if not isinstance(changes, dict) or "vllm" not in body:
        raise ManifestError("other vLLM settings must be a JSON object, and only a model that runs in vLLM takes them")
    return json.dumps(body | {"vllm": body["vllm"] | changes}).encode()


def load_check(baseline: Baseline, mode: str, device: str, vllm: str | None, root: Path) -> str:
    """Load the model as a run does, score nothing and write nothing. ``vllm``: JSON settings to try in place of the config's, to
    find out why a model does not load. A run never takes them."""
    check_device(baseline, device)
    config = row_identity(baseline, mode, root)[1]
    if vllm is not None:
        config = with_vllm(config, vllm_settings(vllm))
    start = clock()
    detector = baseline.load(device, config)
    found = {"baseline": baseline.name, "vllm": json.loads(config).get("vllm"), "load_seconds": clock() - start,
             "gpu_memory_used_bytes": gpu_memory(device)}
    del detector  # only now: the memory is read while the model is loaded
    return json.dumps(found, indent=1)


def _score_items(items: pt.Portion, out: Path, load: Callable[[], object], mode: str, threshold: float | None,
                 batch_size: int, policy: Policy | None, device: str) -> tuple[list[dict], dict]:
    """The rows, and how long this process took to load the detector and to score the pages that no earlier one had
    scored. Reading and writing files is not in it. The GPU memory is read after the last batch, while the detector is still
    loaded; ``None`` if this process scored nothing."""
    rows: dict[str, dict] = {}
    timing = {"load_seconds": 0, "pages": 0, "seconds": 0}

    def pending() -> Iterator[pt.Raw]:
        for entry in items.entries:
            raw = items.read(entry)
            row = reusable(out, raw, threshold, policy)
            if row is None:
                yield raw
            else:
                rows[raw.id] = row

    detector = None
    for batch in batches(pending(), batch_size):
        if detector is None:
            start = clock()
            detector = load()
            timing["load_seconds"] = clock() - start
        start = clock()
        found = detect_many(detector, batch, mode, threshold, policy)
        timing["seconds"] += clock() - start
        timing["pages"] += len(batch)
        for row in found:
            write_atomic(item_path(out, row["id"]), (predictions.dumps(row) + "\n").encode())
            rows[row["id"]] = row
    timing["gpu_memory_used_after_scoring_bytes"] = None if detector is None else gpu_memory(device)
    return [rows[e.id] for e in items.entries], timing
