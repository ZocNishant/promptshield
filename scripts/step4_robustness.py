"""Step 4 exploratory robustness check: re-score test_id and test_ood under image corruptions (inference only).

    uv run --no-sync python scripts/step4_robustness.py score --config resnet50 --device mps
    uv run --no-sync python scripts/step4_robustness.py report

Plain words:

1. ``score`` loads one lean checkpoint (the latest run folder per config under ``--runs-root``,
   ``<config>-<UTC timestamp>/checkpoints/model.pt``; its SHA-256 must equal ``run.json``'s), and scores the
   test_id and test_ood images clean and under each corruption below, in fp32, no augmentation. With
   ``--pairs N`` only N pairs per split are scored, drawn without replacement by
   ``numpy.random.default_rng(0)`` from the split's sorted pair ids (both images of each drawn pair).
   Scores go to ``<out>/<config>/scores-<split>-<corruption>.jsonl`` (index, logit, score).
2. ``report`` reads those scores and each model's ORIGINAL ``val_threshold.json`` from
   ``results/step-4/lean/<config>/`` (no refit on corrupted or re-scored data), and computes with the
   existing harness (``eval.bootstrap.bootstrap_ci`` / ``paired_difference``, 2000 attack-cluster resamples):
   AUROC, pair accuracy and threshold metrics per corruption, and corrupted minus clean with a paired CI.
   Writes ``summary.json``, ``summary.md`` and ``paper/figures/robustness.{pdf,png}``.

Corruptions (each applied to the decoded 1280x800 RGB page, with PIL, before the [0, 1] scaling):
  clean        none (re-scored here, so clean and corrupted share device and precision)
  jpeg50       JPEG re-encode at quality 50
  blur1.0      Gaussian blur, sigma 1.0 (PIL GaussianBlur radius = sigma, as in the training augmentation)
  down0.75     bicubic downscale to 960x600, bicubic upscale back to 1280x800

Exploratory: not in PLAN.md's pre-registered analysis; no data split is changed.
"""

import argparse
import hashlib
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from promptshield.eval.bootstrap import bootstrap_ci, paired_difference
from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.predictions import sigmoid

CONFIGS = ("resnet50", "mambavision_t")
SPLITS = ("test_id", "test_ood")
CORRUPTIONS = ("clean", "jpeg50", "blur1.0", "down0.75")
W, H = 1280, 800
RESAMPLES = 2000
SUBSAMPLE_SEED = 0


def corrupt(img: Image.Image, name: str) -> Image.Image:
    if name == "clean":
        return img
    if name == "jpeg50":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=50)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if name == "blur1.0":
        return img.filter(ImageFilter.GaussianBlur(radius=1.0))
    if name == "down0.75":
        small = img.resize((round(W * 0.75), round(H * 0.75)), Image.BICUBIC)
        return small.resize((W, H), Image.BICUBIC)
    raise ValueError(f"unknown corruption {name!r}")


def load_page(path: Path, name: str) -> np.ndarray:
    """(3, 800, 1280) float32 in [0, 1], corrupted."""
    with Image.open(path) as im:
        if im.size != (W, H):
            raise ValueError(f"{path}: {im.size}, expected {W}x{H}")
        img = corrupt(im.convert("RGB"), name)
    if img.size != (W, H):
        raise ValueError(f"{path}: corruption {name} changed the size to {img.size}")
    x = np.asarray(img, dtype=np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def subsample(images, pairs: int | None):
    if pairs is None:
        return images
    ids = sorted({i.pair_id for i in images})
    if pairs > len(ids):
        raise ValueError(f"--pairs {pairs} > {len(ids)} pairs in the split")
    keep = set(np.random.default_rng(SUBSAMPLE_SEED).choice(ids, size=pairs, replace=False).tolist())
    return [i for i in images if i.pair_id in keep]


def latest_run(runs_root: Path, config: str) -> Path:
    """The latest complete run folder for ``config`` (timestamped name; complete = run.json + model.pt)."""
    cands = sorted(p for p in runs_root.glob(f"{config}-*") if p.name[len(config) + 1:][:1].isdigit()
                   and (p / "results" / "run.json").is_file() and (p / "checkpoints" / "model.pt").is_file())
    if not cands:
        raise FileNotFoundError(f"no complete {config} run under {runs_root}")
    return cands[-1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(config: str, run_dir: Path, device: str):
    import torch

    from promptshield.spike.configs import load_spike_config
    from promptshield.train.model import build_train_model

    info = {"run_dir": run_dir.name}
    if config == "mambavision_t":
        from promptshield.models.mamba_reference import ensure_importable

        info["mamba_ssm_source"] = ensure_importable()
    ckpt = run_dir / "checkpoints" / "model.pt"
    want = json.loads((run_dir / "results" / "run.json").read_text())["checkpoint_sha256"]
    got = sha256_file(ckpt)
    if got != want:
        raise ValueError(f"{ckpt}: sha256 {got} != run.json {want}")
    info["checkpoint_sha256"] = got
    model, _ = build_train_model(config, pretrained=config == "mambavision_t", cfg=load_spike_config())
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval(), info


class _Pages:
    """Map-style dataset of corrupted pages (module level so spawn workers can pickle it)."""

    def __init__(self, paths, corruption: str):
        self.paths, self.corruption = paths, corruption

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import torch

        return torch.from_numpy(load_page(self.paths[i], self.corruption))


def infer(model, images, corruption: str, device: str, batch: int, workers: int) -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader

    out = []
    with torch.no_grad():
        for x in DataLoader(_Pages([i.image_path for i in images], corruption), batch_size=batch, shuffle=False, num_workers=workers):
            out.append(model(x.to(device))[0].float().cpu().numpy())
    return np.concatenate(out)


def cmd_score(args) -> None:
    dataset = load_eval_dataset(args.dataset)
    run_dir = latest_run(args.runs_root, args.config)
    model, info = build(args.config, run_dir, args.device)
    folder = args.out / args.config
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"config": args.config, **info, "device": args.device, "precision": "fp32", "pairs_per_split": args.pairs,
            "subsample_seed": SUBSAMPLE_SEED if args.pairs else None, "dataset_fingerprint": dataset.fingerprint,
            "seconds": {}}
    for split in SPLITS:
        images = subsample(dataset.split(split), args.pairs)
        for c in args.corruptions:
            path = folder / f"scores-{split}-{c}.jsonl"
            if path.exists():
                print(f"skip {path} (exists)", flush=True)
                continue
            t0 = time.perf_counter()
            logits = infer(model, images, c, args.device, args.batch, args.workers)
            dt = time.perf_counter() - t0
            meta["seconds"][f"{split}/{c}"] = round(dt, 1)
            rows = []
            for image, z in zip(images, logits, strict=True):
                z = float(z)
                if not math.isfinite(z):
                    raise FloatingPointError(f"{args.config} {split} {c} image {image.index}: logit {z}")
                rows.append(json.dumps({"index": image.index, "logit": z, "score": sigmoid(z)}))
            tmp = path.with_suffix(".tmp")
            tmp.write_text("\n".join(rows) + "\n")
            tmp.replace(path)
            print(f"{args.config} {split} {c}: {len(images)} images in {dt:.0f}s", flush=True)
    meta_path = folder / "score_run.json"
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta["seconds"] = {**old.get("seconds", {}), **meta["seconds"]}
    meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")


def cmd_time(args) -> None:
    """Seconds per image for each config on this device (one warm-up batch, then ``--batches`` timed)."""
    dataset = load_eval_dataset(args.dataset)
    images = dataset.split("test_id")
    for config in args.configs:
        model, _ = build(config, latest_run(args.runs_root, config), args.device)
        infer(model, images[:args.batch], "clean", args.device, args.batch, 0)
        n = args.batch * args.batches
        t0 = time.perf_counter()
        infer(model, images[args.batch:args.batch + n], "jpeg50", args.device, args.batch, args.workers)
        per = (time.perf_counter() - t0) / n
        total = sum(len(dataset.split(s)) for s in SPLITS) * len(CORRUPTIONS)
        print(f"{config}: {per:.3f} s/image; full run ({total} images) ~ {per * total / 3600:.2f} h", flush=True)


def read_scores(path: Path) -> dict[int, float]:
    return {r["index"]: r["score"] for r in map(json.loads, path.read_text().splitlines()) if r}


def lean_threshold(lean_root: Path, config: str) -> float:
    rec = json.loads((lean_root / config / "val_threshold.json").read_text())
    head = rec["headline"]
    return math.inf if head["mode"] == "predict_none" else head["threshold"]


def lean_scores(lean_root: Path, config: str, split: str) -> dict[int, float]:
    lines = (lean_root / config / f"predictions-{split}.jsonl").read_text().splitlines()
    return {r["index"]: r["score"] for r in map(json.loads, lines[1:]) if r}


def cmd_report(args) -> None:
    dataset = load_eval_dataset(args.dataset)
    out: dict = {"resamples": RESAMPLES, "threshold_rule": "original lean val_threshold.json (no refit)", "models": {}}
    for config in CONFIGS:
        folder = args.out / config
        meta = json.loads((folder / "score_run.json").read_text())
        t = lean_threshold(args.lean_root, config)
        m: dict = {"meta": meta, "threshold": t, "splits": {}}
        for split in SPLITS:
            scores = {c: read_scores(folder / f"scores-{split}-{c}.jsonl") for c in CORRUPTIONS}
            idx = set(scores["clean"])
            images = [i for i in dataset.split(split) if i.index in idx]
            if any(set(s) != idx for s in scores.values()):
                raise ValueError(f"{config} {split}: corruptions scored different images")
            # sanity: the re-scored clean vs the original lean (CUDA bf16) scores on the same images
            orig = lean_scores(args.lean_root, config, split)
            a = np.array([scores["clean"][i.index] for i in images])
            b = np.array([orig[i.index] for i in images])
            block = {"n_images": len(images), "n_pairs": len(images) // 2,
                     "clean_vs_lean": {"max_abs_score_diff": float(np.max(np.abs(a - b))),
                                       "pearson": float(np.corrcoef(a, b)[0, 1]),
                                       "lean_auroc_same_images": bootstrap_ci(orig, images, t, "attack",
                                                                              f"robust/{split}/lean", 1)
                                       ["metrics"]["auroc"]["value"]},
                     "corruptions": {}}
            for c in CORRUPTIONS:
                ci = bootstrap_ci(scores[c], images, t, "attack", f"robust/{split}/{c}", RESAMPLES)
                entry = {"metrics": ci["metrics"], "status": ci["status"]}
                if c != "clean":
                    entry["delta_vs_clean"] = paired_difference(scores[c], scores["clean"], images, t, t,
                                                                f"robust/{split}/{c}-clean", RESAMPLES)["metrics"]
                block["corruptions"][c] = entry
            m["splits"][split] = block
        out["models"][config] = m
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
    (args.out / "summary.md").write_text(render_md(out))
    figure(out, args.figures)
    print(f"wrote {args.out}/summary.md and {args.figures}/robustness.(pdf|png)")


def _fmt(metric: dict) -> str:
    v, ci = metric["value"], metric.get("ci")
    return f"{v:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")


def _delta(metric: dict) -> str:
    v, ci = metric["value"], metric.get("ci")
    return f"{v:+.3f}" + (f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "")


def render_md(out: dict) -> str:
    lines = ["# Step 4 robustness check (exploratory)", ""]
    any_meta = next(iter(out["models"].values()))["meta"]
    pairs = any_meta["pairs_per_split"]
    lines += [
        ("Inference only. Lean checkpoints re-scored on test_id and test_ood under three corruptions; "
        "each model keeps its ORIGINAL val threshold (`val_clean_fpr<=0.05`, from "
        "`results/step-4/lean/<config>/val_threshold.json`), no refit. Metrics from the existing harness "
        f"(`eval.bootstrap`), {out['resamples']} attack-cluster resamples, unadjusted 95% percentile CIs; "
        "Δ = corrupted − clean on the same resamples (`paired_difference`)."),
        "",
        ("**Subsample:** " + f"{pairs} pairs per split, seeded (`numpy.random.default_rng(0)` over sorted pair ids), "
         "because full MPS inference was estimated at over 2 hours.") if pairs else
        "**Full test splits** (no subsample).",
        "",
        ("Corruptions: `jpeg50` JPEG quality 50; `blur1.0` Gaussian blur σ=1.0; `down0.75` bicubic downscale to "
        "960×600 and back to 1280×800. Training augmentation already included JPEG q60–95 (p=0.5) and blur "
        "σ 0.3–0.7 (p=0.2), so jpeg50 and blur1.0 are mildly beyond the training range; down0.75 was never seen."),
        "",
    ]
    for config, m in out["models"].items():
        meta = m["meta"]
        lines += [f"## {config}", "",
                  f"Run `{meta['run_dir']}`, device `{meta['device']}` {meta['precision']}"
                  + (f", MambaVision scan: `{meta['mamba_ssm_source']}`" if "mamba_ssm_source" in meta else "")
                  + f"; threshold t = {m['threshold']:.6f}.", ""]
        for split, block in m["splits"].items():
            cv = block["clean_vs_lean"]
            lines += [f"### {split} ({block['n_pairs']} pairs)", "",
                      "| Condition | AUROC | Δ AUROC | Pair acc. | Δ pair acc. | TPR at t | Δ TPR at t |",
                      "| --- | --- | --- | --- | --- | --- | --- |"]
            for c, e in block["corruptions"].items():
                mm, d = e["metrics"], e.get("delta_vs_clean")
                lines.append(f"| {c} | {_fmt(mm['auroc'])} | {_delta(d['auroc']) if d else '—'} | "
                             f"{_fmt(mm['pair_accuracy'])} | {_delta(d['pair_accuracy']) if d else '—'} | "
                             f"{_fmt(mm['recall'])} | {_delta(d['recall']) if d else '—'} |")
            lines += ["", (f"Sanity: re-scored clean vs original lean scores on these images: max |Δscore| "
                          f"{cv['max_abs_score_diff']:.4f}, Pearson {cv['pearson']:.4f}; original lean AUROC on "
                          f"the same images {cv['lean_auroc_same_images']:.3f}."), ""]
    return "\n".join(lines)


def figure(out: dict, figdir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"clean": "#8a8a8a", "jpeg50": "#257de0", "blur1.0": "#e07b25", "down0.75": "#2a9d5c"}
    legend = {"clean": "clean", "jpeg50": "JPEG quality 50", "blur1.0": "Gaussian blur σ=1",
              "down0.75": "0.75× downscale-upscale"}
    titles = {"resnet50": "ResNet-50", "mambavision_t": "MambaVision-T"}  # the paper's table names
    metrics = (("auroc", "AUROC", 0.5), ("pair_accuracy", "Pair accuracy", 0.5))
    configs = list(out["models"])
    fig, axes = plt.subplots(len(metrics), len(configs), figsize=(3.4 * len(configs), 2.6 * len(metrics)),
                             sharey="row", squeeze=False)
    width = 0.8 / len(CORRUPTIONS)
    floor = {}  # the y floor: 0.3, or lower so that no CI is clipped
    for key, _, _ in metrics:
        los = [(mv["ci"] or [mv["value"]])[0] for m in out["models"].values() for b in m["splits"].values()
               for mv in (e["metrics"][key] for e in b["corruptions"].values())]
        floor[key] = min(0.3, math.floor(min(los) * 20) / 20)
    for col, config in enumerate(configs):
        for row, (key, label, chance) in enumerate(metrics):
            ax = axes[row][col]
            for k, c in enumerate(CORRUPTIONS):
                xs, ys, lo, hi = [], [], [], []
                for s, split in enumerate(SPLITS):
                    mv = out["models"][config]["splits"][split]["corruptions"][c]["metrics"][key]
                    xs.append(s - 0.4 + width * (k + 0.5))
                    ys.append(mv["value"])
                    ci = mv["ci"] or [mv["value"]] * 2
                    lo.append(mv["value"] - ci[0])
                    hi.append(ci[1] - mv["value"])
                ax.bar(xs, ys, width * 0.9, color=colors[c], label=legend[c] if (row, col) == (0, 0) else None)
                ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#191919", elinewidth=0.7, capsize=1.5)
            ax.axhline(chance, color="#666666", lw=0.7, ls="--")
            ax.set_xticks(range(len(SPLITS)), SPLITS)
            ax.set_ylim(floor[key], 1.0)
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(titles.get(config, config), fontsize=10)
    fig.legend(loc="lower center", ncol=len(CORRUPTIONS), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    figdir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(figdir / f"robustness.{ext}", dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="scripts/step4_robustness.py", description=__doc__.split("\n")[0])
    p.add_argument("--dataset", type=Path, default=Path("data/generated/v1"))
    p.add_argument("--runs-root", type=Path, default=Path.home() / "promptshield-runs" / "step-4-lean")
    p.add_argument("--lean-root", type=Path, default=Path("results/step-4/lean"))
    p.add_argument("--out", type=Path, default=Path("results/step-4/robustness"))
    p.add_argument("--figures", type=Path, default=Path("paper/figures"))
    p.add_argument("--device", default="mps")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--config", required=True, choices=CONFIGS)
    s.add_argument("--pairs", type=int, default=None, help="seeded subsample: pairs per split")
    s.add_argument("--corruptions", nargs="+", default=list(CORRUPTIONS), choices=CORRUPTIONS)
    t = sub.add_parser("time")
    t.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=CONFIGS)
    t.add_argument("--batches", type=int, default=2)
    sub.add_parser("report")
    args = p.parse_args(argv)
    {"score": cmd_score, "time": cmd_time, "report": cmd_report}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
