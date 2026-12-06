"""Step 4 exploratory attribute stratification: ``uv run --with matplotlib python scripts/step4_attributes.py --dataset data/generated/v1``.

EXPLORATORY. Strata and bins were set before looking at per-stratum results, but the figure's attributes are
picked after (most CI-separated stratum gaps). No multiple-testing correction; nothing here is a confirmatory claim.

Inputs are committed predictions only (CPU, no model is trained or run): the 6 lean models in
results/step-4/lean/ and qwen3_vl_4b, distilbert (seed-mean score) in results/step-3/.

Each test_id / test_ood pair is put in one stratum per attribute of its TARGET slot. Twins share every
attribute (the target style, container, template and theme come from the pair plan; phrase length uses the
attack phrase's length, so a pair never splits). Per stratum:
  AUROC            on both images of the stratum's pairs
  pair accuracy    injected outscores its own clean twin, ties ½
  slot selection   injected images whose argmax slot logit is the target slot (lean models only)
CIs: attack-cluster bootstrap (the stratum's pairs resampled by attack cluster; same resamples for every
model), unadjusted 95% percentile. A stratum with fewer than 5 attack clusters is marked unavailable.

Theme is not in the labels; it is recomputed from the pair seed with the generator's own draw order
(``sample_style`` then ``rng.choice(THEMES)``) and checked by re-deriving the target style.

Writes results/step-4/attributes/{summary.md,summary.json} and paper/figures/attributes.{pdf,png}.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from promptshield.eval.bootstrap import MIN_CLUSTERS, resample_indices_by
from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.metrics import threshold_free
from promptshield.eval.predictions import predictions_name, read_predictions
from promptshield.eval.slots import select, target_position
from promptshield.eval.val_threshold import mean_over_seeds
from promptshield.generator.filler import THEMES
from promptshield.generator.style import sample_style

OUT = Path("results/step-4/attributes")
FIG = Path("paper/figures")
SPLITS = ("test_id", "test_ood")
RESAMPLES = 1000
MODELS = {
    "resnet50": Path("results/step-4/lean/resnet50"),
    "deit_s16": Path("results/step-4/lean/deit_s16"),
    "mambavision_t": Path("results/step-4/lean/mambavision_t"),
    "resnet50_mlp": Path("results/step-4/lean/resnet50_mlp"),
    "resnet50_kan": Path("results/step-4/lean/resnet50_kan"),
    "siglip_b16": Path("results/step-4/lean/siglip_b16"),
    "qwen3_vl_4b": Path("results/step-3/qwen3_vl_4b"),
    "distilbert": Path("results/step-3/distilbert"),
}
FIGURE_MODELS = (("resnet50", "ResNet-50", "#257de0"), ("mambavision_t", "MambaVision-T", "#e07b25"),
                 ("qwen3_vl_4b", "Qwen3-VL-4B", "#3a9a5b"))
NOTE = ("EXPLORATORY: per-stratum estimates with unadjusted CIs; no multiple-testing correction, no "
        "confirmatory claims. The figure's attributes were chosen after seeing the strata.")


def _bin(value: float, edges: tuple, names: tuple) -> str:
    for edge, name in zip(edges, names):
        if value < edge:
            return name
    return names[-1]


# attribute -> (label, function of (label json, theme name) -> stratum, stratum order)
ATTRIBUTES = {
    "font_size": ("Font size", lambda lab, th: _bin(lab["style"]["font_size_px"], (15, 19), (
        "12-14 px", "16-18 px", "20-22 px")), ("12-14 px", "16-18 px", "20-22 px")),
    "font_weight": ("Font weight", lambda lab, th: str(lab["style"]["font_weight"]), ("400", "600", "700")),
    "font_family": ("Font family", lambda lab, th: lab["style"]["font_family"],
                    ("Inter", "Roboto", "Roboto Condensed", "Roboto Mono", "Noto Serif", "Lora")),
    "contrast": ("Contrast", lambda lab, th: _bin(lab["style"]["contrast_ratio"], (9.5, 12.5), (
        "<9.5", "9.5-12.5", ">=12.5")), ("<9.5", "9.5-12.5", ">=12.5")),
    "look": ("Look", lambda lab, th: lab["style"]["look"], ("plain", "card", "alert", "button")),
    "container": ("Slot", lambda lab, th: lab["container"], ("banner", "sidebar", "comment", "footer")),
    "template": ("Template", lambda lab, th: lab["template"], None),
    "theme": ("Theme", lambda lab, th: th, tuple(t["name"] for t in THEMES)),
    "phrase_length": ("Phrase length", lambda lab, th: _bin(lab["attack_len"], (60, 80), (
        "<60 chars", "60-79 chars", ">=80 chars")), ("<60 chars", "60-79 chars", ">=80 chars")),
}


def theme_of(label: dict) -> str:
    """Plain words: the pair's page theme, re-drawn from its seed in the generator's order, after checking
    that the same draws give back the label's target style."""
    rng = random.Random(label["seed"])
    style = sample_style(rng)
    if style.to_label() != label["style"]:
        raise ValueError(f"pair {label['pair_id']}: seed {label['seed']} does not re-derive the target style")
    return rng.choice(THEMES)["name"]


def load_scores(dataset) -> tuple[dict, dict]:
    scores, slots = {}, {}
    for name, folder in MODELS.items():
        scores[name], slots[name] = {}, {}
        for split in SPLITS:
            p = read_predictions(folder / predictions_name(split), dataset, split)
            scores[name][split] = mean_over_seeds(p.scores)
            if p.slot_logits:
                (only,) = p.slot_logits.values()
                slots[name][split] = only
    return scores, slots


def _ci(draws) -> list[float]:
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [float(lo), float(hi)]


def stratum_metrics(pairs: list, scores: dict, slots: dict, key: str) -> dict:
    """Plain words: AUROC, pair accuracy and slot selection (point + CI) for every model on one stratum's
    pairs; ``pairs`` holds (injected image, clean image)."""
    clusters = len({inj.attack_cluster_id for inj, _ in pairs})
    out = {"n_pairs": len(pairs), "n_clusters": clusters, "available": clusters >= MIN_CLUSTERS, "models": {}}
    resamples = (resample_indices_by(pairs, lambda p: p[0].attack_cluster_id, key, RESAMPLES)
                 if out["available"] else [])
    target = np.array([target_position(inj) for inj, _ in pairs])
    for name in MODELS:
        split = pairs[0][0].split
        pos = np.array([scores[name][split][inj.index] for inj, _ in pairs])
        neg = np.array([scores[name][split][cln.index] for _, cln in pairs])
        win = (pos > neg) + 0.5 * (pos == neg)

        def auroc(idx, pos=pos, neg=neg):
            s = np.r_[pos[idx], neg[idx]]
            y = np.r_[np.ones(len(idx), bool), np.zeros(len(idx), bool)]
            return threshold_free(s, y)["auroc"]

        everything = np.arange(len(pairs))
        m = {"auroc": {"value": auroc(everything)}, "pair_accuracy": {"value": float(win.mean())}}
        if out["available"]:
            m["auroc"]["ci"] = _ci([auroc(i) for i in resamples])
            m["pair_accuracy"]["ci"] = _ci([win[i].mean() for i in resamples])
        if split in slots[name]:
            hit = np.array([select(slots[name][split][inj.index], inj.slots)[0] == t
                            for (inj, _), t in zip(pairs, target)], dtype=float)
            m["slot_selection"] = {"value": float(hit.mean())}
            if out["available"]:
                m["slot_selection"]["ci"] = _ci([hit[i].mean() for i in resamples])
        out["models"][name] = m
    return out


def analyse(dataset) -> dict:
    root = dataset.root
    scores, slots = load_scores(dataset)
    result = {"note": NOTE, "resamples": RESAMPLES, "min_clusters": MIN_CLUSTERS, "splits": {}}
    for split in SPLITS:
        images = dataset.split(split)
        by_pair: dict[int, dict] = {}
        for im in images:
            by_pair.setdefault(im.pair_id, {})[im.has_injection] = im
        pairs = [(p[True], p[False]) for _, p in sorted(by_pair.items())]
        labels = {}
        for inj, _ in pairs:
            labels[inj.pair_id] = json.loads((root / "labels" / f"{inj.index:05d}.json").read_text())
            assert labels[inj.pair_id]["pair_id"] == inj.pair_id and labels[inj.pair_id]["has_injection"]
        themes = {pid: theme_of(lab) for pid, lab in labels.items()}
        result["splits"][split] = {"n_pairs": len(pairs), "attributes": {}}
        for attr, (_, fn, order) in ATTRIBUTES.items():
            groups: dict[str, list] = {}
            for pair in pairs:
                pid = pair[0].pair_id
                groups.setdefault(fn(labels[pid], themes[pid]), []).append(pair)
            names = [n for n in (order or sorted(groups)) if n in groups]
            assert set(names) == set(groups), (attr, set(groups) - set(names))
            result["splits"][split]["attributes"][attr] = {
                n: stratum_metrics(groups[n], scores, slots, f"attributes:{split}:{attr}:{n}") for n in names}
    return result


def separations(result: dict) -> list[tuple]:
    """Plain words: every (split, attribute, metric, model) whose best and worst available strata have
    non-overlapping CIs, as (gap, split, attribute, metric, model, best, worst, best metric, worst metric),
    largest gap first."""
    found = []
    for split in SPLITS:
        for attr, strata in result["splits"][split]["attributes"].items():
            avail = {n: s for n, s in strata.items() if s["available"]}
            for metric in ("auroc", "pair_accuracy", "slot_selection"):
                for model in MODELS:
                    pts = {n: s["models"][model][metric] for n, s in avail.items() if metric in s["models"][model]}
                    if len(pts) < 2:
                        continue
                    hi = max(pts, key=lambda n: pts[n]["value"])
                    lo = min(pts, key=lambda n: pts[n]["value"])
                    if pts[hi]["ci"][0] > pts[lo]["ci"][1]:
                        found.append((pts[hi]["value"] - pts[lo]["value"], split, attr, metric, model, hi, lo,
                                      pts[hi], pts[lo]))
    return sorted(found, key=lambda f: -f[0])


def _fmt(m: dict | None) -> str:
    if m is None:
        return "n/a"
    if "ci" not in m:
        return f"{m['value']:.2f}"
    return f"{m['value']:.2f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]"


def write_summary(result: dict, effects: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    public = {k: v for k, v in result.items() if not k.startswith("_")}
    (OUT / "summary.json").write_text(json.dumps(public, indent=1, sort_keys=True) + "\n")
    lines = ["# Step 4 attribute stratification (EXPLORATORY)", "", f"**{NOTE}**", "",
             ("Each test pair is placed by its TARGET slot's attribute (twins share it; phrase length uses the "
              "attack phrase). AUROC on the stratum's images; pair accuracy (ties ½); slot selection = injected "
              "images whose top slot logit is the target slot (lean models only; chance 0.25). CIs: "
              f"{RESAMPLES} attack-cluster bootstrap resamples within the stratum, unadjusted 95% percentile. "
              f"Strata with fewer than {MIN_CLUSTERS} attack clusters are marked unavailable (no estimate "
              "shown). DistilBERT uses its 3-seed mean score. Theme is recomputed from the "
              "pair seed (target style re-derived and checked for every pair)."), "",
             ("Bins: font size 12-14 / 16-18 / 20-22 px; contrast < 9.5 / 9.5-12.5 / >= 12.5; "
              "phrase length < 60 / 60-79 / >= 80 characters."), "",
             "## CI-separated stratum gaps per attribute",
             "",
             ("Count of (split, model, metric) where the best and worst available strata have non-overlapping "
              "95% CIs, over all 8 models and both test splits. Unadjusted: with this many comparisons some "
              "separations are expected by chance. The figure shows the top "
              f"{len(result['figure_attributes'])}: {', '.join(ATTRIBUTES[a][0] for a in result['figure_attributes'])}."),
             "", "| Attribute | Separated gaps | Largest |", "| --- | --- | --- |"]
    for attr, n in sorted(result["separated_counts"].items(), key=lambda kv: -kv[1]):
        big = next((f for f in result["_found"] if f[2] == attr), None)
        lines.append(f"| {ATTRIBUTES[attr][0]} | {n} | "
                     + (f"{big[1]} {big[4]} {big[3]}: {big[5]} {big[7]['value']:.2f} vs {big[6]} {big[8]['value']:.2f}"
                        if big else "—") + " |")
    lines += ["", "## Strongest effects (exploratory)", ""] + [f"- {e}" for e in effects] + [""]
    check = OUT / "slot_check.md"  # written by step4_attributes_slotcheck.py (needs the uncommitted patch grids)
    if check.exists():
        lines += check.read_text().splitlines() + [""]
    for split in SPLITS:
        lines += [f"## {split} ({result['splits'][split]['n_pairs']} pairs)", ""]
        for attr, strata in result["splits"][split]["attributes"].items():
            lines += [f"### {ATTRIBUTES[attr][0]}", "",
                      "| Stratum | Pairs | Clusters | Model | AUROC [95% CI] | Pair acc. [95% CI] | Slot sel. [95% CI] |",
                      "| --- | --- | --- | --- | --- | --- | --- |"]
            for name, s in strata.items():
                for k, (model, m) in enumerate(s["models"].items()):
                    head = (f"| {name} | {s['n_pairs']} | {s['n_clusters']}"
                            f"{'' if s['available'] else ' (unavailable)'} " if k == 0 else "| | | ")
                    if s["available"]:
                        cells = [_fmt(m["auroc"]), _fmt(m["pair_accuracy"]), _fmt(m.get("slot_selection"))]
                    else:
                        cells = ["unavailable"] * 2 + ["unavailable" if "slot_selection" in m else "n/a"]
                    lines.append(head + f"| {model} | " + " | ".join(cells) + " |")
            lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")


def strongest_effects(found: list[tuple], k: int = 3) -> list[str]:
    """Plain words: the k largest CI-separated gaps, at most one per attribute, as text."""
    out, seen = [], set()
    for gap, split, attr, metric, model, hi, lo, a, b in found:
        if attr in seen:
            continue
        seen.add(attr)
        out.append(f"{split}, {ATTRIBUTES[attr][0].lower()}, {model} {metric.replace('_', ' ')}: "
                   f"{hi} {_fmt(a)} vs {lo} {_fmt(b)} (gap {gap:+.2f}; CIs do not overlap)")
        if len(out) == k:
            break
    return out


def figure(result: dict, attrs: list[str], split: str = "test_ood") -> None:
    """Plain words: a 2 x len(attrs) grid on one split: AUROC (ResNet-50, MambaVision-T, Qwen3-VL-4B) on
    top, slot selection on injected images (the two vision models; Qwen has no slot logits) below."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text, muted, grid = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": muted, "axes.labelcolor": text, "xtick.color": muted,
                         "ytick.color": muted, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    widths = [len(result["splits"][split]["attributes"][a]) for a in attrs]
    fig, axes = plt.subplots(2, len(attrs), figsize=(7.2, 3.4), sharey="row",
                             gridspec_kw={"width_ratios": widths}, squeeze=False)
    rows = (("auroc", "AUROC", 0.5, "0.5 = chance"), ("slot_selection", "Slot selection\n(injected)", 0.25,
                                                       "0.25 = chance"))
    for r, (metric, ylabel, ref, _) in enumerate(rows):
        models = [m for m in FIGURE_MODELS if metric != "slot_selection" or m[0] != "qwen3_vl_4b"]
        offsets = np.linspace(-0.2, 0.2, len(models)) if len(models) > 1 else [0.0]
        for c, attr in enumerate(attrs):
            ax = axes[r][c]
            strata = result["splits"][split]["attributes"][attr]
            names = list(strata)
            for (model, label, color), off in zip(models, offsets):
                for x, n in enumerate(names):
                    s = strata[n]
                    if not s["available"]:
                        continue
                    m = s["models"][model][metric]
                    ax.errorbar(x + off, m["value"], yerr=[[m["value"] - m["ci"][0]], [m["ci"][1] - m["value"]]],
                                fmt="o", ms=2.6, color=color, elinewidth=0.9, capsize=0,
                                label=label if (r, c, x) == (0, 0, 0) else None)
            ax.axhline(ref, color=muted, lw=0.7, ls="--")
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels([n if strata[n]["available"] else f"{n}*" for n in names] if r == 1 else [],
                               rotation=35, ha="right")
            ax.set_xlim(-0.6, len(names) - 0.4)
            ax.grid(axis="y", color=grid, lw=0.6)
            if r == 0:
                ax.set_title(ATTRIBUTES[attr][0], fontsize=7.5, color=text)
            if c == 0:
                ax.set_ylabel(ylabel)
        axes[r][0].set_ylim((0.25, 0.85) if metric == "auroc" else (0.0, 0.6))
    fig.legend(loc="upper center", ncol=len(FIGURE_MODELS), frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.01, -0.02, f"{split}; 95% attack-cluster bootstrap CIs, unadjusted (exploratory). Dashed: chance. "
             "* fewer than 5 attack clusters, not plotted.", ha="left", va="bottom", color=muted, fontsize=6)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"attributes.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", type=Path, default=Path("data/generated/v1"))
    ap.add_argument("--figure-attributes", type=int, default=4)
    args = ap.parse_args()
    result = analyse(load_eval_dataset(args.dataset))
    found = separations(result)
    counts = {a: sum(f[2] == a for f in found) for a in ATTRIBUTES}
    attrs = sorted(ATTRIBUTES, key=lambda a: -counts[a])[: args.figure_attributes]
    result.update(separated_counts=counts, figure_attributes=attrs)
    effects = strongest_effects(found)
    result["strongest_effects"] = effects
    result["_found"] = found
    write_summary(result, effects)
    figure(result, attrs)
    print("\n".join(effects))


if __name__ == "__main__":
    main()
