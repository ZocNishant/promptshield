"""Merge a session's parts (and a prior report's) into ``spike.json`` (spec 4a).

    python -m promptshield.spike.report --session results/step-4/sessions/<id> --n-units 283.25 \\
        --r-gpu 2.73 --colab-text "<exact text from the Colab page>" \\
        [--prior-report results/step-4/spike-rerun/spike.json]

Plain words: N (the human's remaining compute units) and R_gpu (this session's GPU's units per hour)
are typed from the Colab page; both must be positive, finite numbers, and the page's exact text is
kept. A **session** is one Colab VM (``promptshield.spike.session``): its id, its GPU, its rate, its
hours (the VM's uptime when the report is merged, plan Decision 10, so installs, unpacking and every
measurement count) and the configs it measured. The report is written as ``spike.json`` in the
session folder; it refuses (exit 2) a session from another VM.

**Fresh parts** are the ``part-<config>.json`` files in the session folder. Each must carry this
session's id and boot id, ran on the session's GPU, and all share one workload (git commit, dataset
manifest, spike config) whose commit is the one the session started at (Codex P2, 2026-12-05).

**Carried parts** come only from ``--prior-report``, an explicit earlier ``spike.json``: every config
without a fresh part takes the prior report's part and keeps that part's session (GPU and rate). This
is the one exception for parts without a session id (the 2026-12-05 G4 and L4 runs predate session
ids); the prior report's SHA-256 is recorded. All earlier sessions' hours stay counted, so the
spike's actual units are the sum over sessions of hours x that session's rate. **Parts from different
GPU types merge** (DECISIONS 2026-12-05, any supported Colab GPU): each config keeps its own GPU and
rate. All five configs must be present, from one spike config. Exit 2 (nothing written) on any
refusal. ``normalize`` also reads the first spike's ``step4a-spike/1`` report (one session, one GPU).
"""

import argparse
import copy
import hashlib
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
        sid = by_name[name].get("session_id")
        if sid is not None and (p.get("session") or {}).get("session_id") != sid:
            raise SpikeInputError(f"part {name!r} doesn't carry its session's id {sid!r}")
        if p["environment"]["gpu"] != by_name[name]["gpu"]:
            raise SpikeInputError(f"part {name!r} ran on {p['environment']['gpu']!r}, its session's GPU is "
                                  f"{by_name[name]['gpu']!r}")


def _fresh_parts(folder: Path, sess: dict) -> dict:
    """The session folder's parts, each checked to belong to this session and one workload."""
    parts = {}
    for name in CONFIGS:
        path = folder / f"part-{name}.json"
        if not path.exists():
            continue
        try:
            parts[name] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SpikeInputError(f"{path}: unreadable: {exc}") from None
        validate_part(parts[name], name)
        got = parts[name].get("session") or {}
        if got.get("session_id") != sess["session_id"] or got.get("boot_id") != sess.get("boot_id"):
            raise SpikeInputError(f"{path.name} is not from session {sess['session_id']} (it carries {got!r}); "
                                  "earlier parts come only through --prior-report")
        if parts[name]["environment"]["gpu"] != sess["device"].get("gpu"):
            raise SpikeInputError(f"{path.name} ran on {parts[name]['environment']['gpu']!r}, the session's GPU is "
                                  f"{sess['device'].get('gpu')!r}")
    work = {json.dumps({k: v for k, v in (p.get("workload") or {}).items() if k != "session_git"}, sort_keys=True)
            for p in parts.values()}
    if len(work) > 1:
        raise SpikeInputError("the session's parts were measured with different workloads (code, data or config)")
    for name, p in parts.items():
        commit = ((p.get("workload") or {}).get("git") or {}).get("commit")
        if commit is None or commit != (sess.get("git") or {}).get("commit"):
            raise SpikeInputError(f"part {name!r} ran at commit {commit!r}, the session started at "
                                  f"{(sess.get('git') or {}).get('commit')!r}")
    return parts


def build_report(folder: Path, sess: dict, n_units: float, r_gpu: float, colab_text: str, uptime_s: float,
                 prior: dict | None = None, prior_sha256: str | None = None) -> dict:
    if not colab_text.strip():
        raise SpikeInputError("--colab-text is empty: paste the exact text from the Colab page")
    fresh = _fresh_parts(folder, sess)
    if not fresh:
        raise SpikeInputError(f"no part of this session in {folder}: nothing was measured")
    sessions: list[dict] = []
    parts = dict(fresh)
    if prior is not None:
        prior = normalize(prior)
        if prior["n_units"] != n_units:
            raise SpikeInputError(f"--n-units {n_units} differs from the prior report's N {prior['n_units']}")
        carried = [name for name in CONFIGS if name not in fresh]
        parts.update({name: copy.deepcopy(prior["configs"][name]) for name in carried})
        sessions = copy.deepcopy(prior["sessions"])
        for s in sessions:
            s["configs"] = [name for name in s["configs"] if name in carried]
    missing = [name for name in CONFIGS if name not in parts]
    if missing:
        raise SpikeInputError(f"missing parts {missing}: measure them in this session or give --prior-report")
    configs = {json.dumps(p.get("spike_config"), sort_keys=True) for p in parts.values()}
    if len(configs) != 1:
        raise SpikeInputError("parts were measured with different spike configs")
    sessions.append({"session_id": sess["session_id"], "boot_id": sess.get("boot_id"),
                     "started_at": sess.get("started_at"), "gpu": sess["device"]["gpu"], "r_gpu": r_gpu,
                     "colab_text": colab_text, "hours": uptime_s / 3600, "configs": sorted(fresh, key=list(CONFIGS).index)})
    rep = {"schema": SCHEMA, "n_units": n_units, "sessions": sessions,
           "spike_hours": sum(s["hours"] for s in sessions),
           "spike_units": sum(s["hours"] * s["r_gpu"] for s in sessions),
           "spike_hours_source": "each session's VM uptime when its report was merged",
           "prior_report_sha256": prior_sha256 if prior is not None else None,
           "spike_config": json.loads(configs.pop()), "configs": parts}
    validate_report(rep)
    return rep


def main(argv: list[str] | None = None) -> int:
    from promptshield.spike import session as sessions

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--n-units", required=True)
    ap.add_argument("--r-gpu", required=True, help="this session's GPU's rate in units per hour")
    ap.add_argument("--colab-text", required=True)
    ap.add_argument("--uptime-file", type=Path, default=Path("/proc/uptime"))
    ap.add_argument("--prior-report", type=Path,
                    help="an earlier spike.json: configs not measured in this session are carried from it")
    args = ap.parse_args(argv)
    out = args.session / "spike.json"
    try:
        n_units = _number(args.n_units, "--n-units (N)")
        r_gpu = _number(args.r_gpu, "--r-gpu (R_gpu)")
        sess = sessions.load(args.session)
        sessions.verify_here(sess)
        prior = prior_sha = None
        if args.prior_report is not None:
            try:
                raw = args.prior_report.read_bytes()
                prior = json.loads(raw)
            except (OSError, ValueError) as exc:
                raise SpikeInputError(f"{args.prior_report}: unreadable: {exc}") from None
            prior_sha = hashlib.sha256(raw).hexdigest()
        if out.exists() or out.is_symlink():
            raise SpikeInputError(f"{out} already exists; nothing is overwritten")
        try:
            uptime_s = float(args.uptime_file.read_text(encoding="utf-8").split()[0])
        except (OSError, ValueError, IndexError) as exc:
            raise SpikeInputError(f"{args.uptime_file}: cannot read the VM uptime: {exc}") from None
        rep = build_report(args.session, sess, n_units, r_gpu, args.colab_text, uptime_s, prior, prior_sha)
        publish_no_clobber(out, (json.dumps(rep, indent=1, sort_keys=True, allow_nan=False) + "\n").encode())
    except (SpikeInputError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    gpus = ", ".join(f"{s['gpu']} at {s['r_gpu']}/h" for s in rep["sessions"])
    print(f"wrote {out}: sessions {gpus}; spike {rep['spike_hours']:.2f} h, {rep['spike_units']:.2f} units")
    return 0


if __name__ == "__main__":
    sys.exit(main())
