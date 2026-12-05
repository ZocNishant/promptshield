"""The spec's budget formulas and go/reopen decisions, from ``spike.json`` (spec "Compute", 4a).

    python -m promptshield.spike.budget --report results/step-4/spike/spike.json --out results/step-4/spike \\
        [--updates U] [--step5-runs 15]

Plain words, per configuration that ran:
- t_upd = max(GPU mean update time, 16 images / loader images per second, end-to-end mean update time);
  the report names the term that won (DECISIONS 2026-12-04, 4a). The max update time is shown, not used;
- train_h = U * t_upd / 3600, and infer_h = images per run / forward-only images per second / 3600;
- each configuration is costed at the rate of the GPU it was measured on (its session's R_gpu):
  parts from different GPU types are allowed (DECISIONS 2026-12-05, any supported Colab GPU).

Then:
- spike units = the actual units spent: sum over sessions of hours * that session's R_gpu;
- Step 4 cap = floor(N / 2); planned = spike units + 6 * R_gpu(ResNet-50) * (train_h + infer_h) of ResNet-50.
  It must be <= 2/3 of the cap, otherwise the aux epochs are cut once, before Lock 1. The largest
  epoch count that fits (U = 797 * E) is suggested; the human decides;
- Step 5 budget = N - floor(N / 2); projection = sum over runs of R_gpu(config) * (train_h + infer_h), with
  3 seeds each of ResNet-50, DeiT-S, MambaVision-T and the KAN head (12 runs) plus the MLP partner
  (15 runs). Go/reopen uses 15 runs; both are shown (human, 2026-12-04, Q-B);
- reopen the input decision if any configuration failed; reopen no-resume if one ResNet-50 run is
  over 2 h; reopen Step 5's scope if its projection doesn't fit.

Writes ``budget.json`` and ``spike.md`` (or ``budget-U<U>.json`` and ``spike-U<U>.md`` with
``--updates``), never overwriting. Exit 2 on a malformed report, bad arguments or existing outputs.
"""

import argparse
import json
import math
import sys
from pathlib import Path

from promptshield.eval.publish import publish_no_clobber
from promptshield.spike.configs import CONFIGS, SpikeInputError
from promptshield.spike.report import normalize, session_of, validate_report

__all__ = ["compute_budget", "config_hours", "fits_two_thirds", "over_two_hours", "render_md", "validate_report"]

IMAGES_PER_UPDATE = 16
UPDATES_PER_EPOCH = 797
CANONICAL_EPOCHS = 12
STEP4_RUNS = 6
SEEDS = 3
STEP5_12 = ("resnet50", "deit_s16", "mambavision_t", "resnet50_kan")
STEP5_15 = (*STEP5_12, "resnet50_mlp")


def config_hours(part: dict, updates: int, images_per_run: int) -> dict:
    """Per configuration: the three update-time terms, t_upd and its term, and the hours per run."""
    terms = {"gpu_mean": part["gpu_update"]["mean_s"],
             "loader_bound": IMAGES_PER_UPDATE / part["loader"]["images_per_s"],
             "e2e_mean": part["e2e_update"]["mean_s"]}
    term = max(terms, key=lambda k: terms[k])
    train_h = updates * terms[term] / 3600
    infer_h = images_per_run / part["inference_images_per_s"] / 3600
    return {"gpu_mean_s": terms["gpu_mean"], "gpu_max_s": part["gpu_update"].get("max_s"),
            "loader_bound_s": terms["loader_bound"], "e2e_mean_s": terms["e2e_mean"], "t_upd_s": terms[term],
            "t_upd_term": term, "train_h": train_h, "infer_h": infer_h, "run_h": train_h + infer_h}


def fits_two_thirds(planned: float, cap: int) -> bool:
    return 3 * planned <= 2 * cap


def over_two_hours(train_h: float) -> bool:
    return train_h > 2


def _step4_planned(spike_units: float, r: float, run_h: float) -> float:
    return spike_units + STEP4_RUNS * r * run_h


def compute_budget(rep: dict, updates: int | None = None, step5_runs: int = 15) -> dict:
    rep = normalize(rep)
    if step5_runs not in (12, 15):
        raise SpikeInputError("step5_runs must be 12 or 15")
    u = updates if updates is not None else rep["spike_config"]["updates"]
    if not isinstance(u, int) or u < 1:
        raise SpikeInputError(f"updates must be an integer >= 1, got {u!r}")
    n, spike_h, spike_units = rep["n_units"], rep["spike_hours"], rep["spike_units"]
    by_name = session_of(rep)
    per = {}
    for name, p in rep["configs"].items():
        if p["status"] == "ok":
            row = config_hours(p, u, rep["spike_config"]["images_per_run"])
            r = by_name[name]["r_gpu"]
            per[name] = {**row, "gpu": by_name[name]["gpu"], "r_gpu": r, "units_per_run": r * row["run_h"]}
    failed = sorted(name for name, p in rep["configs"].items() if p["status"] != "ok")
    cap4 = math.floor(n / 2)
    budget5 = n - cap4

    step4: dict = {"cap": cap4, "two_thirds_cap": 2 * cap4 / 3, "planned": None, "fits": None}
    decisions: dict = {"reopen_input": bool(failed), "failed_configs": failed, "reopen_no_resume": None,
                       "epoch_cut_needed": None, "suggested_epochs": None, "suggested_updates": None,
                       "suggested_epochs_reason": None}
    if "resnet50" in per:
        run_h, r = per["resnet50"]["run_h"], per["resnet50"]["r_gpu"]
        step4["planned"] = _step4_planned(spike_units, r, run_h)
        step4["fits"] = fits_two_thirds(step4["planned"], cap4)
        decisions["reopen_no_resume"] = over_two_hours(per["resnet50"]["train_h"])
        decisions["epoch_cut_needed"] = not step4["fits"]
        t, infer_h = per["resnet50"]["t_upd_s"], per["resnet50"]["infer_h"]
        for epochs in range(CANONICAL_EPOCHS, 0, -1):
            cut_u = UPDATES_PER_EPOCH * epochs
            if fits_two_thirds(_step4_planned(spike_units, r, cut_u * t / 3600 + infer_h), cap4):
                decisions.update(suggested_epochs=epochs, suggested_updates=cut_u)
                break
        else:
            decisions["suggested_epochs_reason"] = "no epoch count from 1 to 12 fits 2/3 of the Step 4 cap"
    else:
        decisions["suggested_epochs_reason"] = "resnet50 failed: Step 4 spend can't be computed"

    def projection(names: tuple[str, ...]) -> float | None:
        if any(name not in per for name in names):
            return None
        return SEEDS * sum(per[name]["units_per_run"] for name in names)

    p12, p15 = projection(STEP5_12), projection(STEP5_15)
    used = p15 if step5_runs == 15 else p12
    step5 = {"budget": budget5, "projection_12": p12, "projection_15": p15, "runs_used": step5_runs,
             "projection": used, "fits": None if used is None else used <= budget5}
    missing = [n for n in (STEP5_15 if step5_runs == 15 else STEP5_12) if n not in per]
    decisions["reopen_step5_scope"] = None if used is None else not step5["fits"]
    decisions["reopen_step5_scope_reason"] = (f"Step 5 configs failed: {missing}" if missing else None)
    sessions = [{"gpu": s["gpu"], "r_gpu": s["r_gpu"], "hours": s["hours"], "units": s["hours"] * s["r_gpu"],
                 "configs": s["configs"]} for s in rep["sessions"]]
    return {"inputs": {"n_units": n, "sessions": sessions, "spike_hours": spike_h, "spike_units": spike_units,
                       "updates": u, "images_per_run": rep["spike_config"]["images_per_run"],
                       "step5_runs": step5_runs},
            "per_config": per, "step4": step4, "step5": step5, "decisions": decisions}


def _f(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _gib(value) -> str:
    return "n/a" if value is None else f"{value / 2**30:.1f}"


def render_md(rep: dict, out: dict) -> str:
    rep = normalize(rep)
    i, s4, s5, d = out["inputs"], out["step4"], out["step5"], out["decisions"]
    by_name = session_of(rep)
    lines = [f"# Step 4a feasibility spike (U = {i['updates']})", "",
             f"- **N** = {i['n_units']} units",
             (f"- **Spike:** {_f(i['spike_hours'])} h, {_f(i['spike_units'])} units actually spent "
              "(each session's VM hours x its GPU's rate)"),
             f"- **Images per run (inference):** {i['images_per_run']}", "", "## Sessions", ""]
    for k, s in enumerate(rep["sessions"], 1):
        lines.append(f"- **Session {k}:** {s['gpu']}, R_gpu = {s['r_gpu']} units/h, {_f(s['hours'])} h = "
                     f"{_f(s['hours'] * s['r_gpu'])} units; configs in this report: "
                     f"{', '.join(s['configs']) or 'none'}. Colab page text: {s['colab_text']}")
    lines += ["", "## Configurations", "",
              "Each configuration is costed at the rate of the GPU it ran on.", "",
              ("| config | GPU | R_gpu | status | micro (pairs) | peak alloc / reserved GiB | GPU mean / max s "
               "| loader-bound s | e2e mean s | t_upd s (term) | infer img/s | train h | infer h | units/run "
               "| head params |"),
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name in CONFIGS:
        p, s = rep["configs"][name], by_name[name]
        if p["status"] != "ok":
            lines.append(f"| {name} | {s['gpu']} | {s['r_gpu']} | **failed** at {p.get('stage')}: "
                         f"`{p.get('error')}` |" + " |" * 11)
            continue
        c, g = out["per_config"][name], p["gpu_update"]
        lines.append(f"| {name} | {s['gpu']} | {s['r_gpu']} | ok | {p['micro_pairs']} | {_gib(g.get('peak_alloc_bytes'))} / "
                     f"{_gib(g.get('peak_reserved_bytes'))} | {_f(c['gpu_mean_s'])} / {_f(c['gpu_max_s'])} | "
                     f"{_f(c['loader_bound_s'])} | {_f(c['e2e_mean_s'])} | {_f(c['t_upd_s'])} ({c['t_upd_term']}) | "
                     f"{_f(p['inference_images_per_s'], 1)} | {_f(c['train_h'])} | {_f(c['infer_h'])} | "
                     f"{_f(c['units_per_run'])} | {p.get('params_image_head')} |")
    mamba = rep["configs"]["mambavision_t"]
    lines += ["", "## Notes", ""]
    if mamba.get("mamba_install") is not None:
        lines.append(f"- **mamba-ssm install:** exit {mamba['mamba_install'].get('exit_code')}")
    pads = (mamba.get("backbone_info") or {}).get("internal_window_padding")
    if pads:
        text = "; ".join(f"stage {p['stage']} {p['hw'][0]}x{p['hw'][1]} window {p['window']}: "
                         f"+{p['pad_bottom']} rows, +{p['pad_right']} cols" for p in pads)
        lines.append(f"- **MambaVision's own window padding (recorded, not ours):** {text}")
    lines += ["", "## Step 4", "",
              f"- cap = floor(N/2) = {s4['cap']}; 2/3 of cap = {_f(s4['two_thirds_cap'])}",
              (f"- planned = spike units + 6 x R_gpu x (train h + infer h) of resnet50, on the GPU it ran on "
               f"= {_f(s4['planned'])}"),
              f"- fits 2/3 of cap: {_f(s4['fits'])}", "", "## Step 5", "",
              f"- budget = N - floor(N/2) = {_f(s5['budget'])}",
              (f"- 12-run projection (3 seeds x resnet50, deit_s16, mambavision_t, resnet50_kan) = "
              f"{_f(s5['projection_12'])}"),
              f"- 15-run projection (adds 3 x resnet50_mlp) = {_f(s5['projection_15'])}",
              f"- decided on {s5['runs_used']} runs: fits = {_f(s5['fits'])}", "", "## Decisions", ""]
    for key in ("reopen_input", "reopen_no_resume", "reopen_step5_scope", "epoch_cut_needed"):
        lines.append(f"- **{key}:** {_f(d[key])}")
    if d["failed_configs"]:
        lines.append(f"- failed configs: {', '.join(d['failed_configs'])}")
    if d["reopen_step5_scope_reason"]:
        lines.append(f"- reopen_step5_scope: {d['reopen_step5_scope_reason']}")
    lines.append(f"- suggested epochs if cut: {_f(d['suggested_epochs'])} (U = {_f(d['suggested_updates'])})"
                 + (f"; {d['suggested_epochs_reason']}" if d["suggested_epochs_reason"] else "")
                 + ". A suggestion only: the human decides once, before Lock 1, in DECISIONS.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--updates")
    ap.add_argument("--step5-runs", type=int, choices=(12, 15), default=15)
    args = ap.parse_args(argv)
    try:
        updates = None
        if args.updates is not None:
            if not args.updates.isdigit() or int(args.updates) < 1:
                raise SpikeInputError(f"--updates must be an integer >= 1, got {args.updates!r}")
            updates = int(args.updates)
        suffix = f"-U{updates}" if updates is not None else ""
        targets = [args.out / f"budget{suffix}.json", args.out / f"spike{suffix}.md"]
        for t in targets:
            if t.exists() or t.is_symlink():
                raise SpikeInputError(f"{t} already exists; nothing is overwritten")
        try:
            rep = json.loads(args.report.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SpikeInputError(f"{args.report}: unreadable: {exc}") from None
        out = compute_budget(rep, updates=updates, step5_runs=args.step5_runs)
        data = (json.dumps(out, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()
        md = render_md(rep, out).encode()
        args.out.mkdir(parents=True, exist_ok=True)
        publish_no_clobber(targets[0], data)
        publish_no_clobber(targets[1], md)
    except (SpikeInputError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(md.decode())
    return 0


if __name__ == "__main__":
    sys.exit(main())
