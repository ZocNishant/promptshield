"""Measure one spike configuration and write ``part-<config>.json`` (spec 4a).

    python -m promptshield.spike.run --config resnet50 --dataset data/sessions/<id>/v1 \\
        --session results/step-4/sessions/<id> --device cuda

Plain words, in order: build the model from the pinned weights; find the largest micro-batch whose
complete accumulated AdamW update fits (8, 4, 2, 1 pairs), on a disposable optimizer with the
weights restored after (``update.choose_micro_pairs``); time 20 updates after 5 warm-up updates on
synthetic tensors (with peak memory); time forward-only inference; time the loader on real v1 train
pairs from local disk; then time 50 end-to-end updates (loader and GPU together) after 5 warm-up
updates. Every update checks its loss and global gradient norm are finite before stepping.

The part belongs to a session (``promptshield.spike.session``) and is written into its folder: it
carries the session id and boot id, the workload (git commit, dataset manifest SHA-256, spike config
SHA-256), and the resolved device (``promptshield.gpu.describe``; on CUDA a supported GPU, else exit
2), which is used for every allocation, synchronisation and memory counter. ``mambavision_t`` first
requires the session's install record to show a successful install and a complete passing kernel
check, on this session, VM and device, for the extension installed now, and runs the check again in
this process (stage ``kernel_check``).

A configuration that fails (an import, a wrong map shape, OOM at 1 pair, a non-finite loss or
gradient norm, a kernel check) is a *result*: the part is written with ``status: "failed"``, the
stage, the exact error and the last 20 traceback lines, and the exit code is 0. Exit 2 (nothing
written): an unknown config, no successful ``data`` step in the session or a ``--dataset`` outside
its verified folder (``session.require_data``, Codex re-check P1), a missing dataset, a part that already exists, a session from another
VM or device, an unsupported GPU. Run each configuration in its own process.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

from promptshield import gpu as gpus
from promptshield.eval.publish import publish_no_clobber
from promptshield.spike import update
from promptshield.spike.configs import (
    CONFIG_FILE,
    CONFIGS,
    SpikeInputError,
    build_model,
    load_spike_config,
    resolve_workers,
)
from promptshield.spike.loader import loader_throughput, real_update_batches, train_pairs

SEED = 0
PAIRS_PER_UPDATE = 8


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment(dev: dict) -> dict:
    """The software and the resolved device (``promptshield.gpu.describe``) this part ran on."""
    import torch

    cuda = dev["device"].startswith("cuda")
    return {"gpu": dev["gpu"], "device": dev["device"], "gpu_arch": dev.get("arch"), "gpu_uuid": dev.get("uuid"),
            "gpu_capability": dev.get("capability"), "gpu_memory_bytes": dev.get("memory_bytes"),
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if cuda else None,
            "cudnn_benchmark": torch.backends.cudnn.benchmark, "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            **{name: _version(name) for name in ("torch", "torchvision", "timm", "transformers", "mamba_ssm",
                                                 "causal_conv1d", "einops")}}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def workload(dataset: Path, cfg, sess: dict) -> dict:
    """What was measured: the code (git commit, dirty flag), the dataset's manifest and the spike config."""
    from promptshield.spike import session as sessions

    spike_config = {k: v if not isinstance(v, tuple) else list(v) for k, v in vars(cfg).items()}
    return {"git": sessions.git_state(), "session_git": sess.get("git"),
            "dataset_manifest_sha256": _sha256_bytes((dataset / "manifest.jsonl").read_bytes()),
            "spike_config_sha256": _sha256_bytes(json.dumps(spike_config, sort_keys=True).encode())}


def read_install(folder: Path) -> dict | None:
    """The session's install record (``mamba_install.json``) with the log's last 30 lines; None if absent."""
    from promptshield.spike.mamba_install import LOG_FILE, RECORD_FILE

    path = folder / RECORD_FILE
    if not path.exists():
        return None
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"unreadable": f"{type(exc).__name__}: {exc}"}
    try:
        rec["log_tail"] = (folder / LOG_FILE).read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
    except OSError:
        rec["log_tail"] = []
    return rec


def _check_kernel_here(device: str) -> tuple[bool, list[str]]:
    """The kernel check, in this process, on the imported mamba-ssm and this device."""
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    from promptshield.models.mamba_reference import selective_scan_ref
    from promptshield.spike.mamba_check import compare

    return compare(selective_scan_fn, selective_scan_ref, device)


def require_kernel_check(install: dict | None, sess: dict, dev: dict) -> list[str]:
    """MambaVision-T runs only on a mamba-ssm whose install and kernel check passed in **this**
    session, VM and device, on the extension installed now (Codex P1): the install record must say
    exit 0 and a complete passing check, carry this session's id, boot id and device, and name the
    SHA-256 of the extension installed now; then the check runs again in this process on this
    device. Anything else is a BackboneFailure with the reason; returns the in-process check lines."""
    from promptshield.models.backbones import BackboneFailure
    from promptshield.spike import session as sessions
    from promptshield.spike.mamba_check import N_COMPARISONS
    from promptshield.spike.mamba_install import StepFailure, installed_extension

    if install is None:
        raise BackboneFailure("mamba-ssm kernel check: no install record (mamba_install.json) in this session")
    if "unreadable" in install:
        raise BackboneFailure(f"mamba-ssm kernel check: install record unreadable: {install['unreadable']}")
    if install.get("install_exit") != 0:
        raise BackboneFailure(f"mamba-ssm install did not succeed (exit {install.get('install_exit')!r}); "
                              f"kernel check: {install.get('kernel_check')!r}")
    if install.get("kernel_check") != "ok" or install.get("comparisons") != N_COMPARISONS or install.get("failing"):
        failing = "; ".join(install.get("failing") or [])
        raise BackboneFailure(f"mamba-ssm kernel check did not pass: {install.get('kernel_check')!r}, "
                              f"{install.get('comparisons')} of {N_COMPARISONS} comparisons"
                              + (f"; failing: {failing}" if failing else ""))
    if install.get("session_id") != sess["session_id"] or install.get("boot_id") != sess.get("boot_id"):
        raise BackboneFailure(f"the mamba-ssm kernel check belongs to session {install.get('session_id')!r}, "
                              f"not this one ({sess['session_id']!r})")
    if sessions.device_key(install.get("device") or {}) != sessions.device_key(dev):
        raise BackboneFailure(f"the mamba-ssm kernel check ran on {sessions.device_key(install.get('device') or {})}, "
                              f"this run is on {sessions.device_key(dev)}")
    try:
        _, now = installed_extension()
    except StepFailure as exc:
        raise BackboneFailure(f"mamba-ssm kernel check: {exc}") from None
    if now != (install.get("extension") or {}).get("sha256"):
        raise BackboneFailure(f"the installed mamba-ssm extension (SHA-256 {now}) is not the one checked "
                              f"({(install.get('extension') or {}).get('sha256')})")
    ok, lines = _check_kernel_here(dev["device"])
    if not ok or len(lines) != N_COMPARISONS:
        failing = [line.removeprefix("KERNEL_CHECK_DETAIL ") for line in lines if not line.endswith(" ok")]
        raise BackboneFailure(f"mamba-ssm kernel check in the run did not pass ({len(lines)} of {N_COMPARISONS} "
                              f"comparisons); failing: {'; '.join(failing)}")
    return lines


def _finite(timing: dict, what: str) -> dict:
    if not all(math.isfinite(x) for x in timing["losses"]):
        raise FloatingPointError(f"non-finite update loss during the {what} timing: {timing['losses']}")
    return timing


def measure(name: str, dataset: Path, dev: dict, cfg, part: dict, sess: dict) -> None:
    """Fill ``part`` stage by stage; an exception leaves the stages done so far in place."""
    import torch

    from promptshield.models.heads import param_groups

    device = dev["device"]
    pairs = train_pairs(dataset)
    if name == "mambavision_t":
        part["stage"] = "kernel_check"
        part["kernel_check_in_run"] = require_kernel_check(part["mamba_install"], sess, dev)
    part["stage"] = "build"
    model, info = build_model(name, pretrained=True, cfg=cfg)
    part.update(info)
    model = model.to(device)
    batch = update.synthetic_update_batch(pairs=PAIRS_PER_UPDATE, seed=SEED, device=device)

    part["stage"] = "micro_batch"
    micro = update.choose_micro_pairs(model, lambda m: torch.optim.AdamW(param_groups(m)), batch,
                                      cfg.micro_candidates, device)
    opt = torch.optim.AdamW(param_groups(model))
    part.update(micro_pairs=micro, accumulation_steps=len(update.split_pairs(PAIRS_PER_UPDATE, micro)))

    part["stage"] = "gpu_update"
    part["gpu_update"] = _finite(update.time_updates(model, opt, lambda i, b=batch: b, micro, cfg.warmup, cfg.timed,
                                                     device), "GPU update")

    part["stage"] = "inference"
    inference = update.time_inference(model, batch, cfg.warmup, cfg.timed, device)
    part.update(inference=inference, inference_images_per_s=inference["images_per_s"])
    del batch

    part["stage"] = "loader"
    workers = resolve_workers(cfg, os.cpu_count() or 1)
    part["loader"] = loader_throughput(pairs, workers, n_updates=cfg.timed, seed=SEED)

    part["stage"] = "e2e_update"
    batches = real_update_batches(pairs, workers, seed=SEED, device=device)
    part["e2e_update"] = _finite(update.time_updates(model, opt, lambda i: next(batches), micro, cfg.warmup,
                                                     cfg.e2e_timed, device), "end-to-end")
    part["e2e_update"]["num_workers"] = workers
    part["stage"] = "done"


def main(argv: list[str] | None = None) -> int:
    from promptshield.spike import session as sessions

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--session", type=Path, required=True, help="the session folder; the part is written there")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--spike-config", type=Path, default=CONFIG_FILE)
    args = ap.parse_args(argv)
    target = args.session / f"part-{args.config}.json"
    try:
        if args.config not in CONFIGS:
            raise SpikeInputError(f"unknown config {args.config!r}; expected one of {sorted(CONFIGS)}")
        cfg = load_spike_config(args.spike_config)
        sess = sessions.load(args.session)
        if target.exists() or target.is_symlink():
            raise SpikeInputError(f"{target} already exists; nothing is overwritten")
        sessions.require_data(args.session, args.dataset)
        train_pairs(args.dataset)
        dev = gpus.describe(args.device)
        sessions.verify_here(sess, dev)
    except (SpikeInputError, gpus.UnsupportedGPU) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    part: dict = {"config": args.config, "status": "running", "stage": "start", "error": None,
                  "traceback_tail": [], "started_at": _now(), "environment": environment(dev),
                  "session": sessions.provenance(sess), "workload": workload(args.dataset, cfg, sess),
                  "mamba_install": read_install(args.session) if args.config == "mambavision_t" else None,
                  "spike_config": {k: v if not isinstance(v, tuple) else list(v) for k, v in vars(cfg).items()}}
    try:
        measure(args.config, args.dataset, dev, cfg, part, sess)
        part["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - a failed configuration is a result, written with its exact error
        part["status"] = "failed"
        part["error"] = f"{type(exc).__name__}: {exc}"
        part["traceback_tail"] = traceback.format_exc().splitlines()[-20:]
    part["finished_at"] = _now()
    try:
        publish_no_clobber(target, (json.dumps(part, indent=1, sort_keys=True) + "\n").encode())
    except FileExistsError:
        print(f"error: {target} appeared during the run; not overwritten", file=sys.stderr)
        return 2
    print(f"{args.config}: {part['status']}" + (f" at {part['stage']}: {part['error']}" if part["error"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
