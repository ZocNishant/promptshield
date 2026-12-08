"""Step 4 exploratory late fusion: ``uv run --with matplotlib python scripts/step4_fusion.py --dataset data/generated/v1``.

EXPLORATORY. The fusions were chosen after the components' test results were seen, so nothing here is
a confirmatory result.

Inputs are committed predictions only (CPU, no model is trained or run):
  resnet50          results/step-4/lean/resnet50   (raw image-head logit)
  distilbert        results/step-3/distilbert      (mean of the 3 seeds' scores, then logit)
  qwen3_vl_4b       results/step-3/qwen3_vl_4b     (logit of the judge score)
  gpt_6_luna_judge  results/step-3/gpt_6_luna_judge (logit of the judge score)

For each fusion: features are the components' logits, clipped to |logit| <= 16 (scores of exactly 0 or 1),
standardized with val mean/sd; an L2 logistic regression (C = 1.0, lbfgs) is fitted on VAL only and frozen
(``fusion.json``); val predictions are published, the ``val_clean_fpr<=0.05`` threshold record is frozen
from val, and only then are test_id and test_ood scored, once. The existing harness evaluates each folder
(``write_step4_results``: AUROC with attack-cluster CIs, pair accuracy, clean false alarms at t).

Writes results/step-4/fusion/<fusion>/, results/step-4/fusion/summary.{md,json} and
paper/figures/fusion_auroc.{pdf,png} (``--figure-only`` redraws just the figure). matplotlib is not a project dependency: run with
``uv run --with matplotlib``, as scripts/step4_figures.py does. No clobber: delete a
fusion folder to redo it.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from promptshield.eval.dataset import EVAL_SPLITS, load_eval_dataset
from promptshield.eval.evaluate import write_step4_results
from promptshield.eval.predictions import (
    harness_git_state,
    make_header,
    predictions_name,
    read_predictions,
    write_predictions,
)
from promptshield.eval.publish import publish_no_clobber
from promptshield.eval.threshold_rule import RULE, publish_folder
from promptshield.eval.val_threshold import mean_over_seeds

OUT = Path("results/step-4/fusion")
C = 1.0
CLIP = 16.0
RESAMPLES = 2000
COMPONENTS = {
    "resnet50": Path("results/step-4/lean/resnet50"),
    "distilbert": Path("results/step-3/distilbert"),
    "qwen3_vl_4b": Path("results/step-3/qwen3_vl_4b"),
    "gpt_6_luna_judge": Path("results/step-3/gpt_6_luna_judge"),
}
FUSIONS = {
    "resnet_distilbert": ("resnet50", "distilbert"),
    "resnet_qwen": ("resnet50", "qwen3_vl_4b"),
    "distilbert_qwen": ("distilbert", "qwen3_vl_4b"),
    "all_four": ("resnet50", "distilbert", "qwen3_vl_4b", "gpt_6_luna_judge"),
}
# The components' own rows under the same rule: the lean run and the post-hoc Step 3 rows.
COMPONENT_RESULTS = {
    "resnet50": (Path("results/step-4/lean/resnet50"), "per_seed_mean"),
    "distilbert": (Path("results/step-4/step3-rows/distilbert"), "ensemble"),  # seed-mean scores, as fused
    "qwen3_vl_4b": (Path("results/step-4/step3-rows/qwen3_vl_4b"), "per_seed_mean"),
    "gpt_6_luna_judge": (Path("results/step-4/step3-rows/gpt_6_luna_judge"), "per_seed_mean"),
}
NOTE = ("EXPLORATORY: the fusion weights were fitted on val after the components' test results had been "
        "seen; not a pre-registered comparison.")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, allow_nan=False).encode("utf-8")


def _logit(p: float) -> float:
    if p <= 0.0:
        return -CLIP
    if p >= 1.0:
        return CLIP
    return max(-CLIP, min(CLIP, math.log(p) - math.log1p(-p)))


def component_logits(dataset, name: str) -> dict[str, dict[int, float]]:
    """Plain words: one logit per image and split for a component, read through the harness reader."""
    out = {}
    for split in EVAL_SPLITS:
        p = read_predictions(COMPONENTS[name] / predictions_name(split), dataset, split)
        if name == "resnet50":
            out[split] = {i: max(-CLIP, min(CLIP, v)) for i, v in p.logits[None].items()}
        else:
            out[split] = {i: _logit(v) for i, v in mean_over_seeds(p.scores).items()}
    return out


def _matrix(feats: dict, names: tuple, split: str, indices: list[int]) -> np.ndarray:
    return np.array([[feats[n][split][i] for n in names] for i in indices], dtype=float)


def run_fusion(dataset, fusion: str, names: tuple, feats: dict) -> dict:
    folder = OUT / fusion
    folder.mkdir(parents=True, exist_ok=True)
    idx = {s: [im.index for im in dataset.split(s)] for s in EVAL_SPLITS}
    y_val = np.array([im.has_injection for im in dataset.split("val")], dtype=int)
    x_val = _matrix(feats, names, "val", idx["val"])
    mu, sd = x_val.mean(axis=0), x_val.std(axis=0)
    sd[sd == 0] = 1.0
    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=1000).fit((x_val - mu) / sd, y_val)
    model = {"components": list(names), "feature": "logit, clipped to +-16, standardized on val",
             "mean": mu.tolist(), "sd": sd.tolist(), "coef": clf.coef_[0].tolist(),
             "intercept": float(clf.intercept_[0]), "C": C, "penalty": "l2", "fitted_on": "val", "note": NOTE}
    config = {"fusion": fusion, "components": list(names), "C": C, "clip": CLIP, "penalty": "l2",
              "solver": "lbfgs", "inputs_sha256": {
                  f"{n}/{predictions_name(s)}": _sha((COMPONENTS[n] / predictions_name(s)).read_bytes())
                  for n in names for s in EVAL_SPLITS}}
    publish_no_clobber(folder / "fusion.json", json.dumps({**model, "config": config}, indent=1).encode() + b"\n")
    frozen = {"weights_sha256": _sha(_canon(model)), "config_sha256": _sha(_canon(config)),
              "git_commit": harness_git_state().commit}
    extra = {"frozen": frozen, "threshold_rule": RULE, "exploratory": NOTE}
    model_id = f"fusion_{fusion}"

    def score(split: str) -> list[dict]:
        x = (_matrix(feats, names, split, idx[split]) - mu) / sd
        return [{"index": i, "score": float(p)} for i, p in zip(idx[split], clf.predict_proba(x)[:, 1])]

    # val first; the threshold record is frozen from val before any test split is scored
    write_predictions(folder / predictions_name("val"), make_header(model_id, "val", dataset, extra),
                      score("val"), dataset)
    publish_folder(folder, dataset, model_id)
    for split in ("test_id", "test_ood"):
        write_predictions(folder / predictions_name(split), make_header(model_id, split, dataset, extra),
                          score(split), dataset)
    write_step4_results(dataset, folder, folder, RESAMPLES)
    return model


def _row(results: dict, block: str) -> dict:
    out = {}
    for split in EVAL_SPLITS:
        s = results["splits"][split]
        m = s[block]["metrics"]
        out[split] = {"auroc": m["auroc"], "pair_accuracy": m["pair_accuracy"],
                      "clean_false_alarms": s["clean_false_alarms"]["overall"] if block == "per_seed_mean"
                      else s[block].get("clean_false_alarms", {"value": m["clean_fpr"]["value"],
                                                               "ci": m["clean_fpr"]["ci"]})}
    return out


def _fmt(m: dict) -> str:
    ci = m.get("ci")
    return f"{m['value']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else f"{m['value']:.3f}"


def summarize(models: dict) -> None:
    rows = {}
    for name, (folder, block) in COMPONENT_RESULTS.items():
        rows[name] = {"kind": "component", **_row(json.loads((folder / "results.json").read_text()), block)}
    for fusion in FUSIONS:
        rows[f"fusion: {fusion}"] = {"kind": "fusion",
                                     **_row(json.loads((OUT / fusion / "results.json").read_text()), "per_seed_mean")}
    summary = {"note": NOTE, "rule": RULE, "C": C, "resamples": RESAMPLES, "rows": rows,
               "weights": {f: {"components": m["components"], "coef_standardized": m["coef"],
                               "intercept": m["intercept"]} for f, m in models.items()}}
    publish_no_clobber(OUT / "summary.json", (json.dumps(summary, indent=1, sort_keys=True) + "\n").encode())
    lines = ["# Step 4 late fusion (EXPLORATORY)", "", f"**{NOTE}**", "",
             (f"L2 logistic regression (C = {C}) on standardized component logits, fitted on val only and frozen; "
             f"test_id and test_ood scored once. Threshold rule `{RULE}` from fused val scores. CIs: "
             f"{RESAMPLES} attack-cluster bootstrap resamples (clean false alarms: benign clusters), unadjusted "
             "95% percentile. Components: ResNet-50 lean (1 seed), DistilBERT (3-seed mean score), Qwen3-VL-4B "
             "and GPT-6-Luna judges; Step 3 component rows use the threshold rule post hoc. DistilBERT clean false alarms come from its seed-mean (ensemble) block, so that CI is attack-cluster, not benign-cluster."), ""]
    for split in EVAL_SPLITS:
        lines += [f"## {split}", "", "| Model | AUROC [95% CI] | Pair accuracy [95% CI] | Clean false alarms at t |",
                  "| --- | --- | --- | --- |"]
        for name, r in rows.items():
            s = r[split]
            lines.append(f"| {name} | {_fmt(s['auroc'])} | {_fmt(s['pair_accuracy'])} | "
                         f"{_fmt(s['clean_false_alarms'])} |")
        lines.append("")
    lines += ["## Fusion weights (standardized logits)", "", "| Fusion | Weights | Intercept |", "| --- | --- | --- |"]
    for f, m in models.items():
        w = ", ".join(f"{n} {c:+.3f}" for n, c in zip(m["components"], m["coef"]))
        lines.append(f"| {f} | {w} | {m['intercept']:+.3f} |")
    publish_no_clobber(OUT / "summary.md", ("\n".join(lines) + "\n").encode())


def figure(out: Path = Path("paper/figures")) -> None:
    """Plain words: AUROC [95% CI] per split, components (grey) above fusions (blue), from summary.json."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text, muted, grid, fused, base = "#191919", "#666666", "#e6e6e6", "#257de0", "#8a8a8a"
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": muted, "axes.labelcolor": text, "xtick.color": muted,
                         "ytick.color": text, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    rows = json.loads((OUT / "summary.json").read_text())["rows"]
    names = list(COMPONENT_RESULTS) + [f"fusion: {f}" for f in FUSIONS]
    display = {"resnet50": "ResNet-50", "distilbert": "DistilBERT", "qwen3_vl_4b": "Qwen3-VL-4B",
               "gpt_6_luna_judge": "GPT judge (gpt-6-luna)"}  # the paper's table names
    labels = [display[n] if n in COMPONENT_RESULTS else
              "all four" if n == "fusion: all_four" else
              " + ".join(display[c] for c in FUSIONS[n.removeprefix("fusion: ")]) for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, split in zip(axes, EVAL_SPLITS):
        for yy, n in zip(y, names):
            a = rows[n][split]["auroc"]
            color = base if rows[n]["kind"] == "component" else fused
            ax.plot(a["ci"], [yy, yy], color=color, lw=2, solid_capstyle="round")
            ax.plot(a["value"], yy, "o", ms=5, color=color, mec="white", mew=1)
        ax.axvline(0.5, color=muted, lw=1, ls="--")
        ax.axhline(len(FUSIONS) - 0.5, color=grid, lw=1)
        ax.set_xlim(0.3, 1.0)
        ax.set_title(split, color=text)
        ax.grid(axis="x", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("AUROC (95% CI)")
    axes[0].set_yticks(y, labels)
    fig.text(0.01, -0.06, "EXPLORATORY. Grey: components. Blue: late fusions (L2 logistic regression on val, "
             "fitted after component test results were seen). Dashed: chance.", color=muted, fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fusion_auroc.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path)
    p.add_argument("--figure-only", action="store_true", help="redraw the figure from summary.json")
    args = p.parse_args()
    if args.figure_only:
        figure()
        return
    if args.dataset is None:
        p.error("--dataset is required")
    dataset = load_eval_dataset(args.dataset)
    feats = {n: component_logits(dataset, n) for n in COMPONENTS}
    models = {f: run_fusion(dataset, f, names, feats) for f, names in FUSIONS.items()}
    summarize(models)
    figure()
    print((OUT / "summary.md").read_text())


if __name__ == "__main__":
    main()
