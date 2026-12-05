"""Measure one spike configuration and write ``part-<config>.json`` (spec 4a).

    python -m promptshield.spike.run --config resnet50 --dataset data/generated/v1 \\
        --out results/step-4/spike --device cuda [--mamba-install-log /content/mamba_install.log]

Plain words, in order: build the model from the pinned weights; find the largest micro-batch whose
complete accumulated AdamW update fits (8, 4, 2, 1 pairs), which also allocates the optimizer
state; time 20 updates after 5 warm-up updates on synthetic tensors (with peak memory); time
forward-only inference; time the loader on real v1 train pairs from local disk; then time 50
end-to-end updates (loader and GPU together) after 5 warm-up updates.

On CUDA the GPU must be a supported one (``promptshield.gpu``: G4, A100, H100 or L4), else exit 2.
``mambavision_t`` first requires the install log's kernel check to be ``ok``, run on a GPU of this
arch (stage ``kernel_check``).

A configuration that fails (an import, a wrong map shape, OOM at 1 pair, a non-finite loss) is a
*result*: the part is written with ``status: "failed"``, the stage, the exact error and the last 20
traceback lines, and the exit code is 0. Exit 2 (nothing written): an unknown config, a missing
dataset, or a part that already exists. Run each configuration in its own process.
"""

import argparse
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


def environment(device: str) -> dict:
    import torch

    cuda = device.startswith("cuda") and torch.cuda.is_available()
    return {"gpu": torch.cuda.get_device_name() if cuda else "cpu",
            "gpu_capability": ".".join(map(str, torch.cuda.get_device_capability())) if cuda else None,
            "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory if cuda else None,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if cuda else None,
            "cudnn_benchmark": torch.backends.cudnn.benchmark, "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            **{name: _version(name) for name in ("torch", "torchvision", "timm", "transformers", "mamba_ssm",
                                                 "causal_conv1d", "einops")}}


def mamba_install(log: Path | None) -> dict | None:
    """The notebook's install log: the GPU arch it ran on (``GPU_ARCH <arch> <name>``), the install's
    exit code (last ``EXIT <n>`` line), the kernel check's result (last ``KERNEL_CHECK <result>``
    line) and the log's last 30 lines."""
    if log is None:
        return None
    try:
        lines = Path(log).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return {"exit_code": None, "kernel_check": None, "gpu_arch": None, "tail": [f"install log unreadable: {exc}"]}
    checks = [line.removeprefix("KERNEL_CHECK ").strip() for line in lines if line.startswith("KERNEL_CHECK ")]
    codes = [line.split()[1] for line in lines if line.startswith("EXIT ") and len(line.split()) == 2]
    code = int(codes[-1]) if codes and codes[-1].lstrip("-").isdigit() else None
    details = [line for line in lines if line.startswith("KERNEL_CHECK_DETAIL ")]
    archs = [line.split()[1] for line in lines if line.startswith("GPU_ARCH ") and len(line.split()) >= 2]
    return {"exit_code": code, "kernel_check": checks[-1] if checks else None, "kernel_check_output": details,
            "gpu_arch": archs[-1] if archs else None, "tail": lines[-30:]}


def require_kernel_check(install: dict | None, arch: str | None = None) -> None:
    """MambaVision-T runs only on a mamba-ssm whose kernel check passed (DECISIONS 2026-12-05), on a
    GPU of this session's arch (``arch``; None off CUDA): anything else is a failure carrying the
    check's result and its failing comparisons."""
    from promptshield.models.backbones import BackboneFailure

    if install is None:
        raise BackboneFailure("mamba-ssm kernel check: no install log (--mamba-install-log) was given")
    if install.get("kernel_check") != "ok":
        failing = [line.removeprefix("KERNEL_CHECK_DETAIL ") for line in install.get("kernel_check_output") or []
                   if line.endswith("FAIL")]
        raise BackboneFailure(f"mamba-ssm kernel check did not pass: {install.get('kernel_check')!r}"
                              + (f"; failing: {'; '.join(failing)}" if failing else ""))
    if arch is not None and install.get("gpu_arch") != arch:
        raise BackboneFailure(f"the mamba-ssm kernel check ran on {install.get('gpu_arch')!r}, this GPU is {arch!r}: "
                              "the check must run on this session's GPU")


def _finite(timing: dict, what: str) -> dict:
    if not all(math.isfinite(x) for x in timing["losses"]):
        raise FloatingPointError(f"non-finite update loss during the {what} timing: {timing['losses']}")
    return timing


def measure(name: str, dataset: Path, device: str, cfg, part: dict) -> None:
    """Fill ``part`` stage by stage; an exception leaves the stages done so far in place."""
    import torch

    from promptshield.models.heads import param_groups

    pairs = train_pairs(dataset)
    if name == "mambavision_t":
        part["stage"] = "kernel_check"
        require_kernel_check(part["mamba_install"], gpus.current()["arch"] if device.startswith("cuda") else None)
    part["stage"] = "build"
    model, info = build_model(name, pretrained=True, cfg=cfg)
    part.update(info)
    model = model.to(device)
    opt = torch.optim.AdamW(param_groups(model))
    batch = update.synthetic_update_batch(pairs=PAIRS_PER_UPDATE, seed=SEED, device=device)

    part["stage"] = "micro_batch"
    micro = update.choose_micro_pairs(model, opt, batch, cfg.micro_candidates, device)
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
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mamba-install-log", type=Path)
    ap.add_argument("--spike-config", type=Path, default=CONFIG_FILE)
    args = ap.parse_args(argv)
    target = args.out / f"part-{args.config}.json"
    try:
        if args.config not in CONFIGS:
            raise SpikeInputError(f"unknown config {args.config!r}; expected one of {sorted(CONFIGS)}")
        cfg = load_spike_config(args.spike_config)
        if target.exists() or target.is_symlink():
            raise SpikeInputError(f"{target} already exists; nothing is overwritten (move it aside by hand)")
        train_pairs(args.dataset)
        if args.device.startswith("cuda"):
            gpus.current()
    except (SpikeInputError, gpus.UnsupportedGPU) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    part: dict = {"config": args.config, "status": "running", "stage": "start", "error": None,
                  "traceback_tail": [], "started_at": _now(), "environment": environment(args.device),
                  "mamba_install": mamba_install(args.mamba_install_log) if args.config == "mambavision_t" else None,
                  "spike_config": {k: v if not isinstance(v, tuple) else list(v) for k, v in vars(cfg).items()}}
    try:
        measure(args.config, args.dataset, args.device, cfg, part)
        part["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - a failed configuration is a result, written with its exact error
        part["status"] = "failed"
        part["error"] = f"{type(exc).__name__}: {exc}"
        part["traceback_tail"] = traceback.format_exc().splitlines()[-20:]
    part["finished_at"] = _now()
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        publish_no_clobber(target, (json.dumps(part, indent=1, sort_keys=True) + "\n").encode())
    except FileExistsError:
        print(f"error: {target} appeared during the run; not overwritten", file=sys.stderr)
        return 2
    print(f"{args.config}: {part['status']}" + (f" at {part['stage']}: {part['error']}" if part["error"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
