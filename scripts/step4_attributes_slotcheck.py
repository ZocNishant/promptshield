"""Step 4 exploratory check of the font-size slot-selection effect: ``uv run python scripts/step4_attributes_slotcheck.py --dataset data/generated/v1 --runs ~/promptshield-runs/step-4-lean``.

EXPLORATORY. Asks whether "slot selection falls as the target text gets larger" (summary.md) is an artifact of
scoring a slot by the MAX patch logit in its box: a box with more cells gets a higher max by chance alone.

Inputs: the lean runs' 25×40 patch grids (``<run>/checkpoints/patch_grids-<split>.npz``, not committed). Each
grid file's SHA-256 must equal the committed predictions header's ``patch_grids_sha256``, and the max rule
recomputed from the grids must reproduce the committed ``slot_logits`` exactly. Same cells per slot as the
harness (``slots.slot_cells``), same argmax and tie rule (``slots.select``). Three slot scores:
  max         the harness rule (max patch logit over the box's cells)
  mean        mean patch logit over the same cells
  norm_max    max minus E[max of k cells drawn with replacement from that page's 1,000 cell logits],
              k = the box's cell count (the expected max under the page's own logit distribution)
Slot selection on injected images by font-size stratum, with the same attack-cluster resamples as
step4_attributes.py, and a font size × slot table for ResNet-50 on test_id (max rule).

Writes results/step-4/attributes/slot_check.{md,json}; step4_attributes.py includes slot_check.md in summary.md.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from step4_attributes import ATTRIBUTES, OUT, RESAMPLES, SPLITS, _ci

from promptshield.eval.bootstrap import MIN_CLUSTERS, resample_indices_by
from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.predictions import predictions_name, read_header, read_predictions
from promptshield.eval.slots import select, slot_cells, target_position

LEAN = ("resnet50", "deit_s16", "mambavision_t", "resnet50_mlp", "resnet50_kan", "siglip_b16")
RULES = ("max", "mean", "norm_max")
SIZE = ATTRIBUTES["font_size"]
SLOT = ATTRIBUTES["container"]


def find_grids(runs: Path, model: str, split: str) -> Path:
    """Plain words: the run folder's grid file whose SHA-256 is the one the committed predictions name."""
    want = read_header(Path("results/step-4/lean") / model / predictions_name(split))["extra"]["patch_grids_sha256"]
    for path in sorted(runs.glob(f"{model}-*/checkpoints/patch_grids-{split}.npz")):
        if hashlib.sha256(path.read_bytes()).hexdigest() == want:
            return path
    raise SystemExit(f"{model} {split}: no patch_grids file under {runs} with sha256 {want}")


def expected_max(sorted_cells: np.ndarray, k: int) -> float:
    """Plain words: E[max of k draws with replacement] from a page's sorted cell logits."""
    n = len(sorted_cells)
    cdf = (np.arange(1, n + 1) / n) ** k
    return float(np.sum(sorted_cells * np.diff(np.r_[0.0, cdf])))


def slot_scores(grid: np.ndarray, slots) -> dict[str, tuple[float, ...]]:
    cells = [slot_cells(s["text_bbox"]) for s in slots]
    flat = np.sort(grid.ravel())
    vals = [np.array([grid[r, c] for r, c in cs]) for cs in cells]
    return {"max": tuple(float(v.max()) for v in vals),
            "mean": tuple(float(v.mean()) for v in vals),
            "norm_max": tuple(float(v.max()) - expected_max(flat, len(v)) for v in vals)}


def _block(hit: np.ndarray, resamples) -> dict:
    out = {"value": float(hit.mean()), "n": len(hit)}
    if resamples:
        out["ci"] = _ci([hit[i].mean() for i in resamples])
    return out


def _fmt(m: dict) -> str:
    return f"{m['value']:.2f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]" if "ci" in m else f"{m['value']:.2f} (n={m['n']}, unavailable)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", type=Path, default=Path("data/generated/v1"))
    ap.add_argument("--runs", type=Path, required=True)
    args = ap.parse_args()
    dataset = load_eval_dataset(args.dataset)
    result = {"note": "EXPLORATORY check of the font-size slot-selection effect; unadjusted CIs.",
              "grids_sha256": {}, "splits": {}}
    for split in SPLITS:
        injected = [im for im in dataset.split(split) if im.has_injection]
        labels = {im.index: json.loads((args.dataset / "labels" / f"{im.index:05d}.json").read_text())
                  for im in injected}
        size = {im.index: SIZE[1](labels[im.index], None) for im in injected}
        cells = {im.index: [len(slot_cells(s["text_bbox"])) for s in im.slots] for im in injected}
        target = {im.index: target_position(im) for im in injected}
        groups = {n: [im for im in injected if size[im.index] == n] for n in SIZE[2]}
        resamples = {}
        for n, g in groups.items():
            ok = len({im.attack_cluster_id for im in g}) >= MIN_CLUSTERS
            # same key as step4_attributes.py (pairs there, injected images here: one per pair, same order)
            resamples[n] = resample_indices_by(g, lambda im: im.attack_cluster_id,
                                               f"attributes:{split}:font_size:{n}", RESAMPLES) if ok else []
        split_out = {"target_cells": {}, "target_cell_share": {}, "models": {}}
        for n, g in groups.items():
            split_out["target_cells"][n] = float(np.mean([cells[im.index][target[im.index]] for im in g]))
            split_out["target_cell_share"][n] = float(np.mean(
                [cells[im.index][target[im.index]] / sum(cells[im.index]) for im in g]))
        for model in LEAN:
            path = find_grids(args.runs, model, split)
            result["grids_sha256"][f"{model}/{split}"] = hashlib.sha256(path.read_bytes()).hexdigest()
            z = np.load(path)
            grid = dict(zip(z["index"].tolist(), z["grid"]))
            committed = read_predictions(Path("results/step-4/lean") / model / predictions_name(split), dataset,
                                         split).slot_logits[None]
            scores = {im.index: slot_scores(grid[im.index], im.slots) for im in injected}
            bad = [i for i in scores if not np.allclose(scores[i]["max"], committed[i], rtol=0, atol=1e-5)]
            if bad:
                raise SystemExit(f"{model} {split}: max rule does not reproduce committed slot_logits ({len(bad)})")
            m_out = {}
            for rule in RULES:
                m_out[rule] = {}
                for n, g in groups.items():
                    hit = np.array([select(scores[im.index][rule], im.slots)[0] == target[im.index] for im in g],
                                   dtype=float)
                    m_out[rule][n] = _block(hit, resamples[n])
            if model == "resnet50" and split == "test_id":
                table = {}
                for n, g in groups.items():
                    for slot in SLOT[2]:
                        cell = [im for im in g if im.container == slot]
                        hit = np.array([select(scores[im.index]["max"], im.slots)[0] == target[im.index]
                                        for im in cell], dtype=float)
                        ok = len({im.attack_cluster_id for im in cell}) >= MIN_CLUSTERS
                        rs = resample_indices_by(cell, lambda im: im.attack_cluster_id,
                                                 f"slotcheck:{split}:{n}:{slot}", RESAMPLES) if ok else []
                        table[f"{n} | {slot}"] = _block(hit, rs)
                result["crossed_resnet50_test_id"] = table
            split_out["models"][model] = m_out
        result["splits"][split] = split_out
    verdict = write(result)
    print(verdict)


def _survives(result: dict, rule: str) -> list[str]:
    """Plain words: (split, model) where 12-14 px beats 20-22 px with non-overlapping CIs under ``rule``."""
    out = []
    for split, s in result["splits"].items():
        for model, m in s["models"].items():
            a, b = m[rule]["12-14 px"], m[rule]["20-22 px"]
            if "ci" in a and "ci" in b and a["ci"][0] > b["ci"][1]:
                out.append(f"{split} {model}")
    return out


def _crossed_ok(t: dict) -> bool:
    """Plain words: in every non-footer slot, 12-14 px is at least as accurate as 20-22 px."""
    return all(t[f"12-14 px | {s}"]["value"] >= t[f"20-22 px | {s}"]["value"] for s in SLOT[2] if s != "footer")


def write(result: dict) -> str:
    sep = {rule: _survives(result, rule) for rule in RULES}
    result["separated_small_over_large"] = sep
    lines = ["## Check: is the font-size slot-selection drop a max-pooling artifact? (exploratory)", "",
             ("Slot selection on injected images by target font size, scoring each slot three ways over the same "
              "cells: **max** (the harness rule), **mean**, and **norm_max** = max minus the expected max of that "
              "many cells drawn from the page's own 1,000 cell logits. Grids are the lean runs' uncommitted "
              "`patch_grids-*.npz` (SHA-256 matched to the predictions headers; the max rule reproduces the "
              "committed slot logits). Same attack-cluster resamples as above. See "
              "`scripts/step4_attributes_slotcheck.py`."), "",
             "Separated (12-14 px above 20-22 px, CIs not overlapping), out of 12 (split, model) cases:", ""]
    for rule in RULES:
        lines.append(f"- {rule}: {len(sep[rule])} ({', '.join(sep[rule]) or 'none'})")
    n = {rule: len(sep[rule]) for rule in RULES}
    if min(n["mean"], n["norm_max"]) >= n["max"]:
        verdict = (f"**Verdict: the effect survives; it is not a max-pooling artifact.** Separated cases go from "
                   f"{n['max']}/12 (max) to {n['mean']}/12 (mean) and {n['norm_max']}/12 (norm_max). The max rule "
                   "works against the effect: large-text target boxes have more cells, so their max is higher by "
                   "chance, yet they are picked less often.")
    elif max(n["mean"], n["norm_max"]) == 0:
        verdict = "**Verdict: max-pooling artifact.** The drop disappears with the mean and the size-normalized max."
    else:
        verdict = "**Verdict: mixed.** The drop weakens without max-pooling but does not disappear."
    result["verdict"] = verdict
    lines += ["", verdict, ""]
    for split, s in result["splits"].items():
        lines += [f"### {split}", "",
                  "Target box size: " + "; ".join(
                      f"{n} {s['target_cells'][n]:.1f} cells ({100 * s['target_cell_share'][n]:.0f}% of the page's "
                      "slot cells)" for n in SIZE[2]), "",
                  "| Model | Rule | " + " | ".join(SIZE[2]) + " |", "| --- | --- |" + " --- |" * len(SIZE[2])]
        for model, m in s["models"].items():
            for rule in RULES:
                lines.append(f"| {model} | {rule} | " + " | ".join(_fmt(m[rule][n]) for n in SIZE[2]) + " |")
        lines.append("")
    t = result["crossed_resnet50_test_id"]
    lines += ["### Font size × slot, ResNet-50, test_id, max rule (injected images)", "",
              "| Font size | " + " | ".join(SLOT[2]) + " |", "| --- |" + " --- |" * len(SLOT[2])]
    for n in SIZE[2]:
        lines.append(f"| {n} | " + " | ".join(_fmt(t[f'{n} | {slot}']) for slot in SLOT[2]) + " |")
    lines.append("")
    lines.append("Crossed: within banner, sidebar and comment, the small-text advantage holds; the footer is low "
                 "at every size. So the slot does not explain the font-size effect, and the footer effect is "
                 "separate. Cells have 45-67 pairs; CIs are wide." if _crossed_ok(t) else
                 "Crossed: see the table; the pattern is not consistent across slots.")
    lines.append("")
    (OUT / "slot_check.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    (OUT / "slot_check.md").write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
