"""Time MambaVision-T updates with the pure-torch reference scan instead of the CUDA kernel.

    uv run --no-sync python -m promptshield.spike.ref_scan_timing \\
        --session results/step-4/sessions/<id> --device cuda --r-gpu 12.35

A **data point only** (human, 2026-12-05): not a spike configuration, not read by the budget, and
not a plan to train this way. Plain words: the same model, optimizer, synthetic batch, micro-batch
choice and timing as ``promptshield.spike.run``'s GPU update timing (5 warm-up updates, then 20
timed, from ``configs/step4/spike.json``), except that every ``MambaVisionMixer`` calls
``promptshield.models.mamba_reference.selective_scan_ref``, a Python loop over each window's tokens.
A call counter proves the reference scan ran (and the kernel didn't). The result names the GPU it
ran on and that GPU's rate (``--r-gpu``, from this session's Colab page), and the units one update
costs there; on CUDA the device is resolved and checked (``promptshield.gpu.describe``) and used
for everything. It belongs to a session (``promptshield.spike.session``): it is written as
``ref-scan-timing.json`` in the session folder, with the session id, and refuses (exit 2) a session
from another VM or device.

A failure (OOM at 1 pair, a non-finite loss) is a result: written with ``status: "failed"`` and the
exact error, exit 0. Exit 2 (nothing written): the output exists.
"""

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

from promptshield import gpu as gpus
from promptshield.eval.publish import publish_no_clobber
from promptshield.models.mamba_reference import ensure_importable, selective_scan_ref
from promptshield.spike import update
from promptshield.spike.configs import CONFIG_FILE, build_model, load_spike_config
from promptshield.spike.run import PAIRS_PER_UPDATE, SEED, _finite, _now, environment

OUT_FILE = "ref-scan-timing.json"


def use_reference_scan(model) -> dict:
    """Point every MambaVisionMixer's module at a counted reference scan; returns the counter."""
    mixers = [m for m in model.modules() if type(m).__name__ == "MambaVisionMixer"]
    if not mixers:
        raise RuntimeError("no MambaVisionMixer in the model")
    counter = {"calls": 0, "mixers": len(mixers)}

    def counted(*args, **kwargs):
        counter["calls"] += 1
        return selective_scan_ref(*args, **kwargs)

    for module_name in {type(m).__module__ for m in mixers}:
        sys.modules[module_name].selective_scan_fn = counted  # the remote code looks it up at call time
    return counter


def measure(device: str, cfg, out: dict) -> None:
    import torch

    from promptshield.models.heads import param_groups

    out["stage"] = "build"
    out["mamba_ssm_source"] = ensure_importable()
    model, info = build_model("mambavision_t", pretrained=True, cfg=cfg)
    out["backbone_info"] = info.get("backbone_info")
    counter = use_reference_scan(model)
    model = model.to(device)
    batch = update.synthetic_update_batch(pairs=PAIRS_PER_UPDATE, seed=SEED, device=device)
    out["stage"] = "micro_batch"
    micro = update.choose_micro_pairs(model, lambda m: torch.optim.AdamW(param_groups(m)), batch,
                                      cfg.micro_candidates, device)
    opt = torch.optim.AdamW(param_groups(model))
    accumulation = len(update.split_pairs(PAIRS_PER_UPDATE, micro))
    out.update(micro_pairs=micro, accumulation_steps=accumulation)
    if counter["calls"] == 0:
        raise RuntimeError("the reference scan was never called; the timing would not be of the reference scan")
    out["stage"] = "gpu_update"
    before = counter["calls"]
    out["gpu_update"] = _finite(update.time_updates(model, opt, lambda i, b=batch: b, micro, cfg.warmup, cfg.timed,
                                                    device), "reference-scan update")
    out["reference_scan_calls_per_update"] = (counter["calls"] - before) / (cfg.warmup + cfg.timed)
    out["mixers"] = counter["mixers"]
    if out.get("r_gpu") is not None:
        out["units_per_update"] = out["gpu_update"]["mean_s"] / 3600 * out["r_gpu"]
    out["stage"] = "done"


def main(argv: list[str] | None = None) -> int:
    from promptshield.spike import session as sessions

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--spike-config", type=Path, default=CONFIG_FILE)
    ap.add_argument("--r-gpu", type=float, help="this session's GPU's rate in units per hour, from the Colab page")
    args = ap.parse_args(argv)
    target = args.session / OUT_FILE
    try:
        sess = sessions.load(args.session)
        if target.exists() or target.is_symlink():
            raise sessions.SessionError(f"{target} already exists; nothing is overwritten")
        if args.r_gpu is not None and not (math.isfinite(args.r_gpu) and args.r_gpu > 0):
            raise sessions.SessionError(f"--r-gpu must be a positive, finite number, got {args.r_gpu}")
        dev = gpus.describe(args.device)
        sessions.verify_here(sess, dev)
    except (sessions.SessionError, gpus.UnsupportedGPU) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    cfg = load_spike_config(args.spike_config)
    out: dict = {"what": "MambaVision-T update time with the pure-torch reference scan; a data point only, "
                         "not a spike configuration (DECISIONS 2026-12-05)",
                 "scan": "promptshield.models.mamba_reference.selective_scan_ref", "status": "running",
                 "stage": "start", "error": None, "traceback_tail": [], "started_at": _now(),
                 "environment": environment(dev), "session": sessions.provenance(sess), "warmup": cfg.warmup,
                 "timed": cfg.timed, "r_gpu": args.r_gpu}
    try:
        measure(dev["device"], cfg, out)
        out["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - a failure is the data point's result
        out["status"] = "failed"
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback_tail"] = traceback.format_exc().splitlines()[-20:]
    out["finished_at"] = _now()
    try:
        publish_no_clobber(target, (json.dumps(out, indent=1, sort_keys=True) + "\n").encode())
    except FileExistsError:
        print(f"error: {target} appeared during the run; not overwritten", file=sys.stderr)
        return 2
    mean = out.get("gpu_update", {}).get("mean_s")
    print(f"reference scan on {out['environment']['gpu']}: {out['status']}"
          + (f", mean {mean:.3f} s per update at {out['micro_pairs']} pairs" if mean
             else f" at {out['stage']}: {out['error']}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
