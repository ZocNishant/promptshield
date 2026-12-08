"""Step 4 lean figures: ``uv run python scripts/step4_figures.py [--grids <resnet50 run>/checkpoints]``.

Writes to paper/figures/ (PDF + PNG):
  step4_auroc.*      AUROC [95% CI] per split, 6 lean models + the 7 post-hoc Step 3 baselines
  step4_slot.*       slot-selection accuracy on injected images [95% CI] vs 0.25 chance
  step4_heatmaps.*   ResNet-50 patch-logit overlays for 4 test images

Reads committed results (results/step-4/lean, results/step-4/step3-rows) and, for the heatmaps
only, the ResNet run's patch_grids-*.npz (not committed) and data/generated/v1 images; without ``--grids`` the
heatmaps are redrawn from the committed app/examples/.
``--export-examples app/examples`` copies the four heatmap images, their grids and scores into the repo;
``draw_heatmaps(*load_examples())`` then redraws the figure from those alone (the reproduce notebook does).

Heatmap image choice (fixed rule, no hand-picking): within each candidate set, the image whose
score is the median of that set (lower median on even counts).
  ID hit:   test_id injected, score >= val threshold and the top slot is the target slot
  ID miss:  test_id injected, score < val threshold
  OOD:      test_ood injected (any outcome)
  clean:    test_id clean
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from PIL import Image

from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.slots import select, target_position

LEAN = ("resnet50", "deit_s16", "mambavision_t", "resnet50_mlp", "resnet50_kan", "siglip_b16")
BASELINES = ("oracle_surface", "ocr_surface", "keyword_rules", "distilbert", "prompt_guard_2",
             "qwen3_vl_4b", "gpt_6_luna_judge")
SPLITS = ("val", "test_id", "test_ood")
# figure labels: the paper's table names; † marks the baselines that read OCR text, as in Table 2
DISPLAY = {"resnet50": "ResNet-50", "deit_s16": "DeiT-S", "mambavision_t": "MambaVision-T",
           "resnet50_mlp": "ResNet-50 + MLP", "resnet50_kan": "ResNet-50 + KAN", "siglip_b16": "SigLIP ViT-B/16",
           "oracle_surface": "Oracle surface", "ocr_surface": "OCR surface †", "keyword_rules": "Keyword rules †",
           "distilbert": "DistilBERT †", "prompt_guard_2": "Prompt Guard 2 †", "qwen3_vl_4b": "Qwen3-VL-4B",
           "gpt_6_luna_judge": "GPT judge (gpt-6-luna)"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LEARNED, BASE = "#257de0", "#8a8a8a"

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                     "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


def _results(folder: Path) -> dict:
    return json.loads((folder / "results.json").read_text())


def _save(fig, out: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def auroc_figure(out: Path) -> None:
    rows = [(DISPLAY[m], _results(Path("results/step-4/lean") / m), LEARNED) for m in LEAN]
    rows += [(DISPLAY[b], _results(Path("results/step-4/step3-rows") / b), BASE) for b in BASELINES]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, split in zip(axes, SPLITS):
        for yy, (_, res, color) in zip(y, rows):
            s = res["splits"][split]
            # a seeded baseline (DistilBERT) uses its 3-seed mean score ("ensemble"), as Table 2 does
            a = s["ensemble" if "ensemble" in s else "per_seed_mean"]["metrics"]["auroc"]
            ax.plot(a["ci"], [yy, yy], color=color, lw=2, solid_capstyle="round")
            ax.plot(a["value"], yy, "o", ms=5, color=color, mec="white", mew=1)
        ax.axvline(0.5, color=MUTED, lw=1, ls="--")
        ax.set_xlim(0.2, 1.0)
        ax.set_title(split, color=TEXT)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("AUROC (95% CI)")
    axes[0].set_yticks(y, [r[0] for r in rows])
    axes[0].axhline(len(BASELINES) - 0.5, color=GRID, lw=1)
    fig.text(0.01, -0.04, "Blue: vision models (1 seed). Grey: baselines (DistilBERT: 3-seed mean score). "
             "†: reads OCR text. Dashed: chance.", color=MUTED, fontsize=7)
    _save(fig, out, "step4_auroc")


def slot_figure(out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.15), sharey=True)
    y = np.arange(len(LEAN))[::-1]
    for ax, split in zip(axes, SPLITS):
        for yy, m in zip(y, LEAN):
            acc = _results(Path("results/step-4/lean") / m)["splits"][split]["slot_selection"]["injected"]["accuracy"]
            ax.plot(acc["ci"], [yy, yy], color=LEARNED, lw=2, solid_capstyle="round")
            ax.plot(acc["value"], yy, "o", ms=5, color=LEARNED, mec="white", mew=1)
        ax.axvline(0.25, color=MUTED, lw=1, ls="--")
        ax.text(0.262, y[0] + 0.45, "chance 0.25", color=MUTED, fontsize=7)
        ax.set_xlim(0.1, 0.65)
        ax.set_ylim(-0.6, len(LEAN) - 0.1)
        ax.set_title(split, color=TEXT)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("slot accuracy, injected (95% CI)")
    axes[0].set_yticks(y, [DISPLAY[m] for m in LEAN])
    _save(fig, out, "step4_slot")


def _median_pick(cands: list) -> tuple:
    cands = sorted(cands, key=lambda c: (c[1], c[0].index))
    return cands[(len(cands) - 1) // 2]


def heatmap_picks(grids_dir: Path, dataset_root: Path) -> tuple[list[dict], float]:
    """Plain words: the four figure images by the fixed median rule, each with its score and patch grid."""
    dataset = load_eval_dataset(dataset_root)
    lean = Path("results/step-4/lean/resnet50")
    thr = json.loads((lean / "val_threshold.json").read_text())["headline"]["threshold"]
    data = {}
    for split in ("test_id", "test_ood"):
        z = np.load(grids_dir / f"patch_grids-{split}.npz", allow_pickle=False)
        grids = dict(zip(z["index"].tolist(), z["grid"]))
        lines = (lean / f"predictions-{split}.jsonl").read_text().splitlines()[1:]
        preds = {p["index"]: p for p in map(json.loads, lines)}
        data[split] = [(im, preds[im.index]["score"], grids[im.index]) for im in dataset.split(split)]

    def slot_ok(im, grid_pred):
        return select(grid_pred, im.slots)[0] == target_position(im)

    preds_id = {json.loads(x)["index"]: json.loads(x)
                for x in (lean / "predictions-test_id.jsonl").read_text().splitlines()[1:]}
    tid = data["test_id"]
    picks = [
        ("ID injected, detected + correct slot",
         _median_pick([c for c in tid if c[0].has_injection and c[1] >= thr
                       and slot_ok(c[0], preds_id[c[0].index]["slot_logits"])])),
        ("ID injected, missed", _median_pick([c for c in tid if c[0].has_injection and c[1] < thr])),
        ("OOD injected", _median_pick([c for c in data["test_ood"] if c[0].has_injection])),
        ("ID clean", _median_pick([c for c in tid if not c[0].has_injection])),
    ]
    return [{"panel": title, "index": im.index, "split": im.split, "has_injection": im.has_injection,
             "container": im.container, "target_text_bbox": list(im.target_text_bbox), "score": score,
             "image_path": str(im.image_path), "grid": np.asarray(grid, dtype=np.float32)}
            for title, (im, score, grid) in picks], thr


def draw_heatmaps(picks: list[dict], thr: float, out: Path) -> None:
    """Plain words: the 2x2 overlay figure from four picks (see ``heatmap_picks``); needs only their
    images, grids, scores and target boxes, so it also runs from the committed app/examples/."""
    # one shared scale; cells below -5 (far from firing) are fully transparent so the page stays readable
    vmin, vmax = -5.0, max(float(p["grid"].max()) for p in picks)
    cmap = LinearSegmentedColormap.from_list("heat", [(0.93, 0.27, 0.28, 0.0), (0.93, 0.27, 0.28, 0.85)])
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), layout="constrained")
    for ax, p in zip(axes.ravel(), picks):
        img = Image.open(p["image_path"]).convert("L")
        ax.imshow(img, cmap="gray", extent=(0, 1280, 800, 0))
        hm = ax.imshow(p["grid"], cmap=cmap, vmin=vmin, vmax=vmax, extent=(0, 1280, 800, 0),
                       interpolation="nearest")
        x, yb, w, h = p["target_text_bbox"]
        ax.add_patch(Rectangle((x, yb), w, h, fill=False, ec="#00b894", lw=1.6,
                               ls="-" if p["has_injection"] else ":"))
        flag = "≥" if p["score"] >= thr else "<"
        ax.set_title(f"{p['panel']}\n#{p['index']} · score {p['score']:.3f} {flag} thr {thr:.3f}", fontsize=7.5,
                     color=TEXT)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(hm, ax=axes, shrink=0.6, extend="min")
    cb.set_label("patch logit (25×40 grid)", color=TEXT)
    fig.get_layout_engine().set(h_pad=0.08)
    fig.supxlabel("ResNet-50. Red: patch logit (cells below -5 transparent). Green box: target slot "
                  "(solid = injection;\ndotted = the clean twin's benign text). Images: median score within each "
                  "case.", color=MUTED, fontsize=7)
    _save(fig, out, "step4_heatmaps")


EXAMPLE_NAMES = ("01_id_injected_detected", "02_id_injected_missed", "03_ood_injected", "04_id_clean")


def export_examples(picks: list[dict], thr: float, dest: Path) -> None:
    """Plain words: copy the four figure images to ``dest`` (app/examples/) with examples.json (panel, index,
    split, score, threshold, target box) and patch_grids.npz, so the figure and the demo examples need
    neither the dataset nor the checkpoint."""
    import shutil

    dest.mkdir(parents=True, exist_ok=True)
    meta = []
    for name, p in zip(EXAMPLE_NAMES, picks):
        shutil.copyfile(p["image_path"], dest / f"{name}.png")
        meta.append({k: v for k, v in p.items() if k not in ("grid", "image_path")} | {"file": f"{name}.png"})
    np.savez_compressed(dest / "patch_grids.npz", index=np.array([p["index"] for p in picks]),
                        grid=np.stack([p["grid"] for p in picks]))
    record = {"threshold": thr, "source": "scripts/step4_figures.py --export-examples (fixed median rule)",
              "examples": meta}
    (dest / "examples.json").write_text(json.dumps(record, indent=1) + "\n")


def load_examples(dest: Path = Path("app/examples")) -> tuple[list[dict], float]:
    """Plain words: the picks back from app/examples/, ready for ``draw_heatmaps``."""
    record = json.loads((dest / "examples.json").read_text())
    z = np.load(dest / "patch_grids.npz", allow_pickle=False)
    grids = dict(zip(z["index"].tolist(), z["grid"]))
    picks = [e | {"image_path": str(dest / e["file"]), "grid": grids[e["index"]]} for e in record["examples"]]
    return picks, record["threshold"]


def heatmap_figure(out: Path, grids_dir: Path, dataset_root: Path) -> list[dict]:
    picks, thr = heatmap_picks(grids_dir, dataset_root)
    draw_heatmaps(picks, thr, out)
    return [{"panel": p["panel"], "index": p["index"], "score": p["score"], "threshold": thr,
             "container": p["container"]} for p in picks]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--grids", type=Path, help="ResNet run checkpoints/ folder with patch_grids npz "
                   "(omit to redraw the heatmaps from app/examples/)")
    p.add_argument("--dataset", type=Path, default=Path("data/generated/v1"))
    p.add_argument("--out", type=Path, default=Path("paper/figures"))
    p.add_argument("--export-examples", type=Path, help="also write the four heatmap images to this folder")
    a = p.parse_args()
    if a.export_examples:
        if a.grids is None:
            p.error("--export-examples needs --grids")
        export_examples(*heatmap_picks(a.grids, a.dataset), a.export_examples)
    a.out.mkdir(parents=True, exist_ok=True)
    auroc_figure(a.out)
    slot_figure(a.out)
    if a.grids is None:
        draw_heatmaps(*load_examples(), a.out)
    else:
        print(json.dumps(heatmap_figure(a.out, a.grids, a.dataset), indent=1))


if __name__ == "__main__":
    main()
