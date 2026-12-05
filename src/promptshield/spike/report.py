"""Merge the five ``part-<config>.json`` files into ``spike.json`` (spec 4a).

    python -m promptshield.spike.report --parts results/step-4/spike --n-units 301.5 --r-gpu 1.96 \\
        --colab-text "<exact text from the Colab page>" --out results/step-4/spike/spike.json

Plain words: N (the human's remaining compute units) and R_gpu (this GPU's units per hour) are
typed from the Colab page before the spike; both must be positive, finite numbers, and the page's
exact text is kept. Spike hours are the VM's uptime when the report is merged (plan Decision 10), so
installs, unpacking and every measurement count. A re-run on a new VM adds the earlier sessions'
hours with ``--prior-spike-hours`` (DECISIONS 2026-12-05), so every session's spend is counted.
All five parts must be present, labelled with their
own config, from one GPU and one spike config. Exit 2 (nothing written) on any refusal.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

from promptshield.eval.publish import publish_no_clobber
from promptshield.spike.configs import CONFIGS, SpikeInputError

SCHEMA = "step4a-spike/1"
_TIMING_FIELDS = (("gpu_update", "mean_s"), ("loader", "images_per_s"), ("e2e_update", "mean_s"))


def l4_status(gpu: str) -> str:
    """"measured" only when the spike ran on an L4 (spec Compute: the L4 fallback)."""
    return "measured" if re.search(r"\bL4\b", gpu) else "unmeasured"


def _positive(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _number(text: str, name: str) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise SpikeInputError(f"{name} must be a number, got {text!r}") from None
    if not _positive(value):
        raise SpikeInputError(f"{name} must be a positive, finite number, got {text!r}")
    return value


def _hours(text: str) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise SpikeInputError(f"--prior-spike-hours must be a number, got {text!r}") from None
    if not math.isfinite(value) or value < 0:
        raise SpikeInputError(f"--prior-spike-hours must be a finite number >= 0, got {text!r}")
    return value


def validate_part(p: object, name: str) -> None:
    if not isinstance(p, dict) or p.get("config") != name:
        raise SpikeInputError(f"part for {name!r} is not labelled {name!r}")
    if p.get("status") not in ("ok", "failed"):
        raise SpikeInputError(f"part {name!r}: status must be 'ok' or 'failed', got {p.get('status')!r}")
    if not isinstance(p.get("environment"), dict) or not isinstance(p["environment"].get("gpu"), str):
        raise SpikeInputError(f"part {name!r}: no environment.gpu")
    if p["status"] == "ok":
        for outer, inner in _TIMING_FIELDS:
            if not isinstance(p.get(outer), dict) or not _positive(p[outer].get(inner)):
                raise SpikeInputError(f"part {name!r}: {outer}.{inner} must be a positive number")
        if not _positive(p.get("inference_images_per_s")):
            raise SpikeInputError(f"part {name!r}: inference_images_per_s must be a positive number")


def validate_report(rep: object) -> None:
    """Refuse (SpikeInputError) anything that isn't a complete step4a-spike/1 report."""
    if not isinstance(rep, dict) or rep.get("schema") != SCHEMA:
        raise SpikeInputError(f"not a {SCHEMA} report")
    for key in ("n_units", "r_gpu"):
        if not _positive(rep.get(key)):
            raise SpikeInputError(f"report {key} must be a positive, finite number, got {rep.get(key)!r}")
    hours = rep.get("spike_hours")
    if not isinstance(hours, int | float) or isinstance(hours, bool) or not math.isfinite(hours) or hours < 0:
        raise SpikeInputError(f"report spike_hours must be a finite number >= 0, got {hours!r}")
    cfg = rep.get("spike_config")
    if not isinstance(cfg, dict) or not _positive(cfg.get("updates")) or not _positive(cfg.get("images_per_run")):
        raise SpikeInputError("report spike_config needs positive updates and images_per_run")
    configs = rep.get("configs")
    if not isinstance(configs, dict) or set(configs) != set(CONFIGS):
        raise SpikeInputError(f"report configs must be exactly {sorted(CONFIGS)}")
    for name, p in configs.items():
        validate_part(p, name)
    for key in ("gpu", "colab_text"):
        if not isinstance(rep.get(key), str) or not rep[key].strip():
            raise SpikeInputError(f"report {key} must be a non-empty string")


def build_report(parts_dir: Path, n_units: float, r_gpu: float, colab_text: str, uptime_s: float,
                 prior_spike_hours: float = 0.0) -> dict:
    parts = {}
    for name in CONFIGS:
        path = parts_dir / f"part-{name}.json"
        try:
            parts[name] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SpikeInputError(f"{path}: missing or unreadable: {exc}") from None
        validate_part(parts[name], name)
    gpus = {p["environment"]["gpu"] for p in parts.values()}
    if len(gpus) != 1:
        raise SpikeInputError(f"parts come from different GPUs: {sorted(gpus)}")
    configs = {json.dumps(p.get("spike_config"), sort_keys=True) for p in parts.values()}
    if len(configs) != 1:
        raise SpikeInputError("parts were measured with different spike configs")
    gpu = gpus.pop()
    if not colab_text.strip():
        raise SpikeInputError("--colab-text is empty: paste the exact text from the Colab page")
    rep = {"schema": SCHEMA, "gpu": gpu, "l4": l4_status(gpu), "n_units": n_units, "r_gpu": r_gpu,
           "r_gpu_for": gpu, "colab_text": colab_text, "spike_hours": prior_spike_hours + uptime_s / 3600,
           "spike_hours_source": "VM uptime when spike.json was merged"
           + (f", plus {prior_spike_hours!r} h from earlier spike sessions" if prior_spike_hours else ""),
           "prior_spike_hours": prior_spike_hours,
           "spike_config": json.loads(configs.pop()), "configs": parts}
    validate_report(rep)
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", type=Path, required=True)
    ap.add_argument("--n-units", required=True)
    ap.add_argument("--r-gpu", required=True)
    ap.add_argument("--colab-text", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--uptime-file", type=Path, default=Path("/proc/uptime"))
    ap.add_argument("--prior-spike-hours", default="0",
                    help="hours of earlier spike sessions (a re-run on a new VM), added to this VM's uptime")
    args = ap.parse_args(argv)
    try:
        n_units = _number(args.n_units, "--n-units (N)")
        r_gpu = _number(args.r_gpu, "--r-gpu (R_gpu)")
        prior = _hours(args.prior_spike_hours)
        if args.out.exists() or args.out.is_symlink():
            raise SpikeInputError(f"{args.out} already exists; nothing is overwritten")
        try:
            uptime_s = float(args.uptime_file.read_text(encoding="utf-8").split()[0])
        except (OSError, ValueError, IndexError) as exc:
            raise SpikeInputError(f"{args.uptime_file}: cannot read the VM uptime: {exc}") from None
        rep = build_report(args.parts, n_units, r_gpu, args.colab_text, uptime_s, prior)
        publish_no_clobber(args.out, (json.dumps(rep, indent=1, sort_keys=True, allow_nan=False) + "\n").encode())
    except (SpikeInputError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {args.out}: GPU {rep['gpu']} (L4 {rep['l4']}), spike {rep['spike_hours']:.2f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
