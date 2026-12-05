"""Merge the five ``part-<config>.json`` files into ``spike.json`` (spec 4a).

    python -m promptshield.spike.report --parts results/step-4/spike --n-units 301.5 --r-gpu 1.96 \\
        --colab-text "<exact text from the Colab page>" --out results/step-4/spike/spike.json \\
        [--prior-report results/step-4/spike/spike.json]

Plain words: N (the human's remaining compute units) and R_gpu (this session's GPU's units per hour)
are typed from the Colab page; both must be positive, finite numbers, and the page's exact text is
kept. A **session** is one Colab VM: its GPU, its rate, its hours (the VM's uptime when the report is
merged, plan Decision 10, so installs, unpacking and every measurement count) and the configs it
measured. The parts measured in this session must come from one GPU, a supported one or not.

A re-run on a new VM (DECISIONS 2026-12-05) gives ``--prior-report``: a part identical to that
report's part for the same config is carried with its own session (GPU and rate); every other part
was measured in this session. All earlier sessions' hours stay counted, so the spike's actual units
are the sum over sessions of hours x that session's rate. **Parts from different GPU types merge**
(DECISIONS 2026-12-05, any supported Colab GPU): each config keeps its own GPU and rate.

All five parts must be present, labelled with their own config, from one spike config. Exit 2
(nothing written) on any refusal. ``normalize`` also reads the first spike's ``step4a-spike/1``
report (one session, one GPU).
"""

import argparse
import copy
import json
import math
import sys
from pathlib import Path

from promptshield.eval.publish import publish_no_clobber
from promptshield.spike.configs import CONFIGS, SpikeInputError

SCHEMA = "step4a-spike/2"
SCHEMA_V1 = "step4a-spike/1"
_TIMING_FIELDS = (("gpu_update", "mean_s"), ("loader", "images_per_s"), ("e2e_update", "mean_s"))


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


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _check_spike_config(cfg: object) -> None:
    if not isinstance(cfg, dict) or not _positive(cfg.get("updates")) or not _positive(cfg.get("images_per_run")):
        raise SpikeInputError("report spike_config needs positive updates and images_per_run")


def normalize(rep: object) -> dict:
    """A checked ``step4a-spike/2`` report; a ``step4a-spike/1`` report (one session) is converted.
    SpikeInputError on anything incomplete."""
    if isinstance(rep, dict) and rep.get("schema") == SCHEMA_V1:
        for key in ("n_units", "r_gpu"):
            if not _positive(rep.get(key)):
                raise SpikeInputError(f"report {key} must be a positive, finite number, got {rep.get(key)!r}")
        hours = rep.get("spike_hours")
        if not _positive(hours) and hours != 0:
            raise SpikeInputError(f"report spike_hours must be a finite number >= 0, got {hours!r}")
        if not _text(rep.get("gpu")) or not _text(rep.get("colab_text")):
            raise SpikeInputError("report gpu and colab_text must be non-empty strings")
        session = {"gpu": rep["gpu"], "r_gpu": rep["r_gpu"], "colab_text": rep["colab_text"], "hours": hours,
                   "configs": sorted(rep.get("configs") or {})}
        rep = {"schema": SCHEMA, "n_units": rep["n_units"], "sessions": [session],
               "spike_hours": hours, "spike_units": hours * rep["r_gpu"],
               "spike_config": rep.get("spike_config"), "configs": rep.get("configs"), "converted_from": SCHEMA_V1}
    validate_report(rep)
    return rep


def session_of(rep: dict) -> dict:
    """config name -> the session (GPU, rate) that measured it."""
    return {name: s for s in rep["sessions"] for name in s["configs"]}


def validate_report(rep: object) -> None:
    """Refuse (SpikeInputError) anything that isn't a complete step4a-spike/2 report."""
    if not isinstance(rep, dict) or rep.get("schema") != SCHEMA:
        raise SpikeInputError(f"not a {SCHEMA} report")
    if not _positive(rep.get("n_units")):
        raise SpikeInputError(f"report n_units must be a positive, finite number, got {rep.get('n_units')!r}")
    sessions = rep.get("sessions")
    if not isinstance(sessions, list) or not sessions:
        raise SpikeInputError("report sessions must be a non-empty list")
    for i, s in enumerate(sessions):
        if not isinstance(s, dict) or not _text(s.get("gpu")) or not _text(s.get("colab_text")):
            raise SpikeInputError(f"report session {i}: gpu and colab_text must be non-empty strings")
        if not _positive(s.get("r_gpu")):
            raise SpikeInputError(f"report session {i}: r_gpu must be a positive, finite number")
        if not (_positive(s.get("hours")) or s.get("hours") == 0):
            raise SpikeInputError(f"report session {i}: hours must be a finite number >= 0")
        if not isinstance(s.get("configs"), list):
            raise SpikeInputError(f"report session {i}: configs must be a list")
    named = [name for s in sessions for name in s["configs"]]
    if sorted(named) != sorted(CONFIGS):
        raise SpikeInputError(f"report sessions must name each of {sorted(CONFIGS)} exactly once, got {sorted(named)}")
    hours = sum(s["hours"] for s in sessions)
    units = sum(s["hours"] * s["r_gpu"] for s in sessions)
    for key, want in (("spike_hours", hours), ("spike_units", units)):
        got = rep.get(key)
        if not (_positive(got) or got == 0) or not math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-12):
            raise SpikeInputError(f"report {key} must be the sessions' sum {want!r}, got {got!r}")
    _check_spike_config(rep.get("spike_config"))
    configs = rep.get("configs")
    if not isinstance(configs, dict) or set(configs) != set(CONFIGS):
        raise SpikeInputError(f"report configs must be exactly {sorted(CONFIGS)}")
    by_name = session_of(rep)
    for name, p in configs.items():
        validate_part(p, name)
        if p["environment"]["gpu"] != by_name[name]["gpu"]:
            raise SpikeInputError(f"part {name!r} ran on {p['environment']['gpu']!r}, its session's GPU is "
                                  f"{by_name[name]['gpu']!r}")


def build_report(parts_dir: Path, n_units: float, r_gpu: float, colab_text: str, uptime_s: float,
                 prior: dict | None = None) -> dict:
    parts = {}
    for name in CONFIGS:
        path = parts_dir / f"part-{name}.json"
        try:
            parts[name] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SpikeInputError(f"{path}: missing or unreadable: {exc}") from None
        validate_part(parts[name], name)
    configs = {json.dumps(p.get("spike_config"), sort_keys=True) for p in parts.values()}
    if len(configs) != 1:
        raise SpikeInputError("parts were measured with different spike configs")
    spike_config = json.loads(configs.pop())
    if not colab_text.strip():
        raise SpikeInputError("--colab-text is empty: paste the exact text from the Colab page")
    sessions: list[dict] = []
    carried: set[str] = set()
    if prior is not None:
        prior = normalize(prior)
        if prior["n_units"] != n_units:
            raise SpikeInputError(f"--n-units {n_units} differs from the prior report's N {prior['n_units']}")
        if prior["spike_config"] != spike_config:
            raise SpikeInputError("the parts were measured with a different spike config from the prior report's")
        carried = {name for name in CONFIGS if parts[name] == prior["configs"][name]}
        sessions = copy.deepcopy(prior["sessions"])
        for s in sessions:
            s["configs"] = [name for name in s["configs"] if name in carried]
    new = [name for name in CONFIGS if name not in carried]
    if not new:
        raise SpikeInputError("every part is the prior report's: nothing was measured in this session")
    gpus = {parts[name]["environment"]["gpu"] for name in new}
    if len(gpus) != 1:
        raise SpikeInputError(f"the parts measured in this session come from different GPUs: {sorted(gpus)}"
                              + ("" if prior is not None else "; parts of earlier sessions need --prior-report"))
    sessions.append({"gpu": gpus.pop(), "r_gpu": r_gpu, "colab_text": colab_text, "hours": uptime_s / 3600,
                     "configs": new})
    rep = {"schema": SCHEMA, "n_units": n_units, "sessions": sessions,
           "spike_hours": sum(s["hours"] for s in sessions),
           "spike_units": sum(s["hours"] * s["r_gpu"] for s in sessions),
           "spike_hours_source": "each session's VM uptime when its report was merged",
           "spike_config": spike_config, "configs": parts}
    validate_report(rep)
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", type=Path, required=True)
    ap.add_argument("--n-units", required=True)
    ap.add_argument("--r-gpu", required=True, help="this session's GPU's rate in units per hour")
    ap.add_argument("--colab-text", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--uptime-file", type=Path, default=Path("/proc/uptime"))
    ap.add_argument("--prior-report", type=Path,
                    help="an earlier spike.json (a re-run on a new VM): its parts keep their sessions")
    args = ap.parse_args(argv)
    try:
        n_units = _number(args.n_units, "--n-units (N)")
        r_gpu = _number(args.r_gpu, "--r-gpu (R_gpu)")
        prior = None
        if args.prior_report is not None:
            try:
                prior = json.loads(args.prior_report.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise SpikeInputError(f"{args.prior_report}: unreadable: {exc}") from None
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
    gpus = ", ".join(f"{s['gpu']} at {s['r_gpu']}/h" for s in rep["sessions"])
    print(f"wrote {args.out}: sessions {gpus}; spike {rep['spike_hours']:.2f} h, {rep['spike_units']:.2f} units")
    return 0


if __name__ == "__main__":
    sys.exit(main())
