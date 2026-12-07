"""Step 4 exploratory data-scaling figure: ``uv run --with matplotlib python scripts/step4_scaling_figure.py``.

Writes paper/figures/scaling.{pdf,png} (two stacked panels): ResNet-50 (seed 0, lean) AUROC [95% CI] and slot selection on
injected images [95% CI] vs the fraction F of train attack phrases kept (0.25, 0.5, 1.0), for test_id
and test_ood. Reads committed results only:
  F = 0.25  results/step-4/lean/resnet50-frac0.25/results.json
  F = 0.5   results/step-4/lean/resnet50-frac0.5/results.json
  F = 1.0   results/step-4/lean/resnet50/results.json
Exploratory, single seed (DECISIONS.md, 2026-12-06 data-scaling ablation).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEAN = Path("results/step-4/lean")
RUNS = ((0.25, "resnet50-frac0.25"), (0.5, "resnet50-frac0.5"), (1.0, "resnet50"))
SPLITS = (("test_id", "#257de0", -0.012), ("test_ood", "#e07a25", 0.012))
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                     "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


def _metric(res: dict, split: str, panel: str) -> dict:
    s = res["splits"][split]
    if panel == "auroc":
        return s["per_seed_mean"]["metrics"]["auroc"]
    return s["slot_selection"]["injected"]["accuracy"]


def main(out: Path = Path("paper/figures")) -> None:
    results = [(f, json.loads((LEAN / d / "results.json").read_text())) for f, d in RUNS]
    fig, axes = plt.subplots(2, 1, figsize=(3.6, 2.7), sharex=True)
    panels = (("auroc", "AUROC (95% CI)", 0.5), ("slot", "Slot selection,\ninjected (95% CI)", 0.25))
    for ax, (panel, label, chance) in zip(axes, panels):
        for split, color, dx in SPLITS:
            xs = [f for f, _ in results]
            ms = [_metric(r, split, panel) for _, r in results]
            vals = [m["value"] for m in ms]
            for x, m in zip(xs, ms):
                ax.plot([x + dx, x + dx], m["ci"], color=color, lw=1.6, solid_capstyle="round")
            ax.plot([x + dx for x in xs], vals, "-o", color=color, ms=5, mec="white", mew=1, lw=1,
                    label=split)
        ax.axhline(chance, color=MUTED, lw=1, ls="--")
        ax.set_xticks([f for f, _ in RUNS], [f"{f:g}" for f, _ in RUNS])
        ax.set_xlim(0.15, 1.1)
        ax.set_ylabel(label)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[1].set_xlabel("Fraction of train attack phrases kept (F)")
    axes[0].set_ylim(0.4, 0.72)
    axes[1].set_ylim(0.1, 0.62)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"scaling.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
