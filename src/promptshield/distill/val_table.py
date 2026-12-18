"""The val-only descriptive table for Stage A student runs (DECISIONS, PRs #68 and #71).

    uv run python -m promptshield.distill.val_table results/v2-distill/stage-a/hard-s0 [...more runs]

Each argument is a committed run folder ``<arm>-s<seed>/`` holding ``results/predictions-val.jsonl`` and
``results/val_threshold.json``. For each run, on val only, with 2,000 attack-cluster resamples:

- every Step 4 metric at the run's own frozen point (``eval.stats.seed_mean_ci`` on one unseeded model,
  harness seed ``promptshield-bootstrap:val:overall:0``): AUROC, FPR at 95% TPR, TPR and clean FPR at t, ...;
- slot selection on injected and on clean images (``eval.slots.slot_selection``, harness seed
  ``…:val:slots…``), with the reference max(0.25, majority-slot rate), the tie counts and the clean
  shortcut flag.

The threshold record is verified against the val predictions before anything is computed
(``eval.threshold_rule.verify_folder``). No test file is opened. Output: one JSON object per run on
stdout (``--json``) or a markdown table.

Exit codes: 0 done; 1 internal failure; 2 bad inputs.
"""

import json
import sys
from pathlib import Path

from promptshield.eval import cli
from promptshield.eval.breakdowns import bootstrap_seed
from promptshield.eval.dataset import SPLIT_FILE, EvalDataset, load_eval_dataset
from promptshield.eval.predictions import predictions_name, read_predictions
from promptshield.eval.slots import majority_container, slot_selection
from promptshield.eval.stats import seed_mean_ci
from promptshield.eval.threshold_rule import verify_folder

N_RESAMPLES = 2_000
METRICS = ("auroc", "fpr_at_95_tpr", "tpr", "clean_fpr")


def run_row(folder: Path, dataset: EvalDataset, n: int = N_RESAMPLES) -> dict:
    """Plain words: the val row of one committed run folder (``<run>/results/...``)."""
    results = Path(folder) / "results"
    val = dataset.split("val")
    preds = read_predictions(results / predictions_name("val"), dataset, "val")
    if set(preds.scores) != {None}:
        raise cli.InputError(f"{results}: a Stage A run is one unseeded model, got seeds {sorted(preds.scores)}")
    if not preds.slot_logits:
        raise cli.InputError(f"{results}: the val predictions carry no slot logits")
    point = verify_folder(results, dataset)["headline"]
    block = seed_mean_ci({None: preds.scores[None]}, val, {None: point}, bootstrap_seed("val", "overall"), n)
    slots = slot_selection({None: preds.slot_logits[None]}, val, majority_container(val),
                           bootstrap_seed("val", "slots"), n)
    clean = [i for i in val if not i.has_injection]
    injected = [i for i in val if i.has_injection]
    m = block["metrics"]
    return {"run": Path(folder).name, "model_id": preds.header["model_id"], "n_images": len(val),
            "threshold": point, "status": block["status"],
            **{k: {"value": m[k]["value"], "ci": m[k]["ci"]} for k in METRICS},
            "clean_false_alarms": round(m["clean_fpr"]["value"] * len(clean)),
            "n_clean": len(clean), "tp_at_t": round(m["tpr"]["value"] * len(injected)), "n_injected": len(injected),
            "slot_injected": slots["injected"]["accuracy"], "slot_clean": slots["clean"]["accuracy"],
            "slot_reference": slots["injected"]["reference"],
            "slot_injected_ci_excludes_reference": slots["injected"]["ci_excludes_reference"],
            "slot_clean_shortcut_flag": slots["clean"]["shortcut_flag"],
            "slot_ties": {"injected": slots["injected"]["tie_count"], "clean": slots["clean"]["tie_count"]}}


def _ci(m: dict) -> str:
    lo, hi = m["ci"] if m["ci"] else (float("nan"), float("nan"))
    return f"{m['value']:.3f} [{lo:.3f}, {hi:.3f}]"


def render(rows: list[dict]) -> str:
    """Plain words: the DECISIONS-style markdown table."""
    out = [("| Run | val AUROC [95% CI] | FPR at 95% TPR | Clean false alarms at t | t | TPR at t | "
           "Slot selection, injected | Slot selection, clean |"), "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        t = r["threshold"]["threshold"]
        out.append(f"| `{r['run']}` | {_ci(r['auroc'])} | {_ci(r['fpr_at_95_tpr'])} | "
                   f"{r['clean_false_alarms']}/{r['n_clean']} | {'none' if t is None else f'{t:.5f}'} | "
                   f"{r['tp_at_t']}/{r['n_injected']} | {_ci(r['slot_injected'])} | {_ci(r['slot_clean'])} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.distill.val_table", "Val-only table for Stage A student runs.")
        p.add_argument("runs", type=Path, nargs="+", help="committed run folders <arm>-s<seed>/")
        p.add_argument("--dataset", type=Path, default=Path("data/generated/v1"))
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--resamples", type=cli.resamples_arg, default=N_RESAMPLES)
        p.add_argument("--json", action="store_true", help="print JSON instead of the markdown table")
        args = p.parse_args(argv)
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file)
        rows = [run_row(folder, dataset, args.resamples) for folder in args.runs]
        print(json.dumps(rows, indent=1, sort_keys=True) if args.json else render(rows), end="")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
