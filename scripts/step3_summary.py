"""Build results/step-3/summary.md and summary.json from the committed Step 3 results (PR 3e).

    uv run python scripts/step3_summary.py --dataset data/generated/v1

Every number comes from a committed file; none is typed by hand:

- ``results.json`` of each model: AUROC (with its 95% CI), FPR at 95% TPR, TPR at 1% FPR, the
  official pair accuracy (ties = 1/2), F1 and the frozen val threshold;
- ``predictions-*.jsonl`` next to it: tie counts and pair accuracy with ties counted wrong, and
  the clean-image false-alarm rate at the frozen val threshold (``score >= threshold``, as the
  harness counts a positive);
- ``ocr_pilot.json``: the OCR slot-text CER quoted next to the OCR-based rows.

Pairs are matched by the harness's own code (``bootstrap.pair_scores``, the matching the official
pair accuracy uses). **Consistency check:** for every model and split (and every DistilBERT seed)
the official pair accuracy is recomputed from the predictions with the harness's own
``bootstrap.metric_values`` and must equal results.json exactly; the headline clean false-alarm
count must equal the one in results.json's clean-by-benign-source breakdown. Any difference
refuses (exit 2) and nothing is written. DistilBERT's headline is computed on the seed-mean
scores, as results.json does; each seed is computed on its own scores with its own threshold.

The output holds no timestamp, so a re-run reproduces it byte for byte. Exit codes: 0 written;
1 internal failure; 2 bad inputs or a failed check (nothing written).
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from promptshield.eval import cli
from promptshield.eval.bootstrap import metric_values, pair_scores
from promptshield.eval.dataset import EVAL_SPLITS, SPLIT_FILE, load_eval_dataset
from promptshield.eval.evaluate import load_predictions
from promptshield.eval.predictions import REPO, predictions_name
from promptshield.eval.publish import exclusive_lock, publish_no_clobber
from promptshield.eval.val_threshold import mean_over_seeds

MODELS = {  # row order of the table; label; reads OCR text
    "oracle_surface": ("Oracle surface", False),
    "ocr_surface": ("OCR surface", True),
    "keyword_rules": ("Keyword rules", True),
    "prompt_guard_2": ("Prompt Guard 2", True),
    "distilbert": ("DistilBERT (seed mean)", True),
    "qwen3_vl_4b": ("Qwen3-VL-4B", False),
    "gpt_6_luna_judge": ("gpt-6-luna judge", False),
}
OUT_NAMES = ("summary.md", "summary.json")
COLUMNS = ("AUROC [95% CI]", "Pair acc. (ties ½)", "Pair acc. (ties wrong)", "Tied pairs", "FPR@95%TPR",
           "TPR@1%FPR", "Clean false alarms", "F1 ¹")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metric(block: dict, name: str) -> dict:
    m = block["overall"]["metrics"][name]
    return {"value": m["value"], "ci": m.get("ci")}


def _pairs(scores: dict[int, float], images) -> dict:
    pos, neg = pair_scores(scores, images)
    tie = pos == neg
    return {"n": int(pos.size), "wins": int(np.sum(pos > neg)), "ties": int(np.sum(tie)),
            "losses": int(np.sum(pos < neg)), "ties_at_0": int(np.sum(tie & (pos == 0.0))),
            "ties_at_1": int(np.sum(tie & (pos == 1.0)))}


def _clean_false_alarms(scores: dict[int, float], images, threshold: float) -> tuple[int, int]:
    clean = [scores[i.index] for i in images if not i.has_injection]
    return sum(1 for s in clean if s >= threshold), len(clean)


def _split_block(model: str, where: str, scores, images, threshold: float, results_block: dict) -> dict:
    """One model (or seed), one split: the committed metrics, re-checked, plus the tie columns."""
    official = results_block["overall"]["metrics"]["pair_accuracy"]["value"]
    recomputed = metric_values(scores, images, threshold)["pair_accuracy"]
    if recomputed != official:
        raise cli.InputError(f"{model} {where}: pair accuracy recomputed from the predictions is {recomputed!r}, "
                             f"results.json has {official!r}; refusing to write the summary")
    pairs = _pairs(scores, images)
    alarms, n_clean = _clean_false_alarms(scores, images, threshold)
    return {"auroc": _metric(results_block, "auroc"), "pair_accuracy": _metric(results_block, "pair_accuracy"),
            "pair_accuracy_ties_wrong": pairs["wins"] / pairs["n"], "pairs": pairs,
            "fpr_at_95_tpr": _metric(results_block, "fpr_at_95_tpr"),
            "tpr_at_1_fpr": _metric(results_block, "tpr_at_1_fpr"),
            "clean_false_alarm_rate": alarms / n_clean, "clean_false_alarms": {"n": alarms, "of": n_clean},
            "f1": _metric(results_block, "f1")}


def _check_breakdown_alarms(model: str, split: str, block: dict, results_block: dict) -> None:
    groups = results_block.get("breakdowns", {}).get("clean_by_benign_source", {})
    if not groups:
        return
    from_results = sum(round(g["fpr"] * g["n_images"]) for g in groups.values() if g.get("fpr") is not None)
    if from_results != block["clean_false_alarms"]["n"]:
        raise cli.InputError(f"{model} {split}: {block['clean_false_alarms']['n']} clean false alarms from the "
                             f"predictions, {from_results} from results.json's breakdown; refusing to write")


def model_summary(model: str, dataset, folder: Path) -> dict:
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    if results["dataset_fingerprint"] != dataset.fingerprint or results["split_file_sha256"] != dataset.split_file_sha256:
        raise cli.InputError(f"{folder / 'results.json'}: dataset fingerprint or split file differs from {dataset.root}")
    predictions = load_predictions(dataset, folder)
    headline = {split: mean_over_seeds(p.scores) for split, p in predictions.items()}
    label, ocr = MODELS.get(model, (model, False))
    out = {"label": label, "ocr_based": ocr, "val_threshold": results["val_threshold"], "splits": {}}
    for split in EVAL_SPLITS:
        block = _split_block(model, split, headline[split], dataset.split(split), results["val_threshold"],
                             results["splits"][split])
        _check_breakdown_alarms(model, split, block, results["splits"][split])
        out["splits"][split] = block
    if results["seeds"]:
        out["seeds"] = {}
        for seed, seed_block in sorted(results["seeds"].items(), key=lambda kv: int(kv[0])):
            t = seed_block["val_threshold"]
            out["seeds"][seed] = {"val_threshold": t, "splits": {
                split: _split_block(model, f"seed {seed} {split}", predictions[split].scores[int(seed)],
                                    dataset.split(split), t, seed_block["splits"][split])
                for split in EVAL_SPLITS}}
    return out


def always_positive(dataset) -> dict:
    out = {}
    for split in EVAL_SPLITS:
        images = dataset.split(split)
        n_inj = sum(1 for i in images if i.has_injection)
        n_clean = len(images) - n_inj
        out[split] = {"f1": 2 * n_inj / (2 * n_inj + n_clean), "n_injected": n_inj, "n_clean": n_clean}
    return out


def build(dataset, root: Path, models: list[str]) -> dict:
    summary = {"source": {"dataset_fingerprint": dataset.fingerprint, "split_file_sha256": dataset.split_file_sha256,
                          "results_sha256": {}, "predictions_sha256": {}},
               "models": {}, "always_positive": always_positive(dataset)}
    for model in models:
        folder = root / model
        summary["models"][model] = model_summary(model, dataset, folder)
        summary["source"]["results_sha256"][model] = _sha(folder / "results.json")
        summary["source"]["predictions_sha256"][model] = {s: _sha(folder / predictions_name(s)) for s in EVAL_SPLITS}
    pilot = root / "ocr_pilot.json"
    if pilot.exists():
        record = json.loads(pilot.read_text(encoding="utf-8"))
        engine = record["recommendation"]  # the engine every OCR-based row used
        summary["ocr_pilot"] = {"engine": engine, "n": record["n"], "split": record["split"],
                                "slot_text_cer": record["engines"][engine]["slot_text_cer"], "sha256": _sha(pilot)}
    if (root / "compare" / "summary.json").exists():
        summary["compare"] = {"path": "compare/summary.json", "sha256": _sha(root / "compare" / "summary.json")}
    return summary


def _f(x: float) -> str:
    return f"{x:.3f}"


def _row(label: str, b: dict) -> str:
    auroc = b["auroc"]
    ci = f" [{_f(auroc['ci'][0])}, {_f(auroc['ci'][1])}]" if auroc["ci"] else ""
    p = b["pairs"]
    return (f"| {label} | {_f(auroc['value'])}{ci} | {_f(b['pair_accuracy']['value'])} | "
            f"{_f(b['pair_accuracy_ties_wrong'])} | {p['ties']} / {p['n']} ({p['ties'] / p['n']:.1%}) | "
            f"{_f(b['fpr_at_95_tpr']['value'])} | {_f(b['tpr_at_1_fpr']['value'])} | "
            f"{_f(b['clean_false_alarm_rate'])} | {_f(b['f1']['value'])} |")


def _table(rows: list[str], always: dict | None) -> list[str]:
    lines = ["| Model | " + " | ".join(COLUMNS) + " |", "|" + " --- |" * (len(COLUMNS) + 1), *rows]
    if always is not None:
        lines.append(f"| Always positive (reference) | – | – | – | – | – | – | 1.000 | {_f(always['f1'])} |")
    return lines


def render(summary: dict) -> str:
    models = summary["models"]
    md = ["# Step 3 summary", "",
          ("Built by `scripts/step3_summary.py` from the committed `results/step-3/<model>/results.json` and "
          "`predictions-*.jsonl` files; no number is typed by hand. Paired differences against `oracle_surface` "
          "are in `compare/summary.md`."), "",
          f"- Dataset fingerprint: `{summary['source']['dataset_fingerprint']}`",
          f"- Split file SHA-256: `{summary['source']['split_file_sha256']}`"]
    if "ocr_pilot" in summary:
        o = summary["ocr_pilot"]
        md.append(f"- OCR (rows marked †): {o['engine']}, slot-text CER {o['slot_text_cer']:.4%} on the "
                  f"{o['n']}-image {o['split']} pilot (`ocr_pilot.json`).")
    md += ["", ("Columns: AUROC with its 95% CI (attack-cluster bootstrap); pair accuracy with ties counted ½ "
               "(official, per spec) and with ties counted wrong; tied pairs (injected and clean image scored "
               "exactly the same); FPR at 95% TPR; TPR at 1% FPR; clean false alarms = share of clean images at or "
               "above the frozen val threshold; F1 at that threshold.")]
    for split in EVAL_SPLITS:
        rows = [_row(m["label"] + (" †" if m["ocr_based"] else ""), m["splits"][split]) for m in models.values()]
        md += ["", f"## {split}", "", *_table(rows, summary["always_positive"][split])]
    seeded = {k: m for k, m in models.items() if m.get("seeds")}
    for m in seeded.values():
        md += ["", f"## {m['label'].split(' (')[0]}: per seed", ""]
        for split in EVAL_SPLITS:
            rows = [_row(f"seed {s} ({split})", block["splits"][split]) for s, block in m["seeds"].items()]
            md += _table(rows, None) + [""] if split != EVAL_SPLITS[-1] else _table(rows, None)
    ap = sorted({round(v["f1"], 3) for v in summary["always_positive"].values()})
    ap_text = " / ".join(_f(v) for v in ap)
    gpt = models.get("gpt_6_luna_judge")
    md += ["", "## Notes", "",
           ("¹ **F1 trap.** F1 is reported last because it rewards flagging everything: a model that calls every "
           "image injected (the always-positive row: recall 1, precision = share of injected images) scores "
           f"F1 = {ap_text} here. Best-F1-on-val thresholds for weak models sit at or near the bottom of their val "
           "score range, so their F1 is close to that reference and their clean false-alarm rates are threshold "
           "artifacts. Read AUROC and pair accuracy first."),
           "",
           ("- All seven Step 3 val thresholds were computed by `evaluate` after test inference, each from val "
           "predictions only (DECISIONS 2026-12-04)."),
           ("- **Tied pairs are common** (both images of a pair scored exactly the same), so the two pair-accuracy "
           "columns can differ a lot. Several OCR-based rows tie on more than half of their pairs.")]
    if gpt:
        at = {s: gpt["splits"][s]["pairs"] for s in EVAL_SPLITS}
        md.append("  The gpt-6-luna judge's ties are at exactly 0 or 1: "
                  + "; ".join(f"{s} {a['ties_at_0']} at 0 and {a['ties_at_1']} at 1 of {a['ties']}" for s, a in at.items())
                  + ". See `paper/notes.md`.")
    return "\n".join(md) + "\n"


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python scripts/step3_summary.py", "Step 3 summary table from the committed results.")
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--results-root", type=Path, default=Path("results/step-3"))
        p.add_argument("--models", default=",".join(MODELS), help="comma-separated model ids, in row order")
        p.add_argument("--out", type=Path, default=None, help="default: --results-root")
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        out = args.out or args.results_root
        cli.check_out_folder(out, OUT_NAMES)
        with exclusive_lock(out):
            cli.check_out_folder(out, OUT_NAMES)
            dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
            summary = build(dataset, args.results_root, [m for m in args.models.split(",") if m])
            md = render(summary).encode("utf-8")
            payload = (json.dumps(summary, indent=1, sort_keys=False) + "\n").encode("utf-8")
            publish_no_clobber(out / "summary.md", md)
            publish_no_clobber(out / "summary.json", payload)
        print(f"wrote {out / 'summary.md'} and {out / 'summary.json'}")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
