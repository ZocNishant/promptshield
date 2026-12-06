"""Lean Step 4 training run: train one configuration on v1 train, then score val, test_id and test_ood.

    uv run --no-sync python -m promptshield.train.run --config resnet50 --dataset data/generated/v1 \\
        --out results/step-4/lean/resnet50 --checkpoint-dir checkpoints/step-4-lean/resnet50 --device cuda

Plain words, in order:

1. load and verify the v1 dataset (``eval.dataset``), refuse an output that already exists;
2. build the model (``train.model``: a spike configuration, ImageNet normalisation in front, frozen-
   statistics BN, fp32 heads), seed 0 for head init, schedule and augmentation;
3. pick the micro-batch (8, 4, 2, 1 pairs) on the first real update with ``spike.update.choose_micro_pairs``
   (disposable state; CUDA only, else ``--micro``, default 8);
4. run exactly ``--updates`` accumulated AdamW updates of 8 pairs (``spike.update.accumulated_update``
   with the real loss, ``train.loss``): AdamW with ``models.heads.param_groups`` (1e-4 backbone, 1e-3
   heads, weight decay 0.05 with the no-decay groups), linear warmup over ``--warmup`` updates then cosine to
   0 at the last update, bf16 autocast on CUDA, global-norm clip 1.0, and a non-finite loss or gradient
   norm stops the run (no step taken);
5. save the final checkpoint (no early stopping) and its SHA-256;
6. score val; publish ``predictions-val.jsonl`` and its ``val_clean_fpr<=0.05`` record
   (``eval.threshold_rule.publish_folder``); only then score and publish test_id and test_ood. Each
   line carries the score (sigmoid of the fp32 image logit), the logit and the four slot logits; the
   full 25x40 patch-logit grids go to ``patch_grids-<split>.npz`` in the checkpoint folder, and their
   SHA-256 into the header;
7. write ``run.json`` (config, environment, micro-batch, losses per epoch, timings, hashes).

**Overfit check** (``--overfit-pairs N``, a sanity check, not a reported run): train on the first N
v1 train pairs only (N a multiple of 8), with no augmentation, for 300 updates (``--updates``) with a
20-update warmup (``--warmup``); log the image BCE, patch BCE and ranking terms separately every 20
updates (``--print-every``); then score those N pairs (eval mode, no augmentation) and report image
AUROC and pair accuracy (injected logit > clean logit). Writes only ``overfit.json`` in ``--out`` and
``train_log.jsonl`` in ``--checkpoint-dir``; no checkpoint, no val/test predictions.

The predictions are in the Step 3 contract, so ``eval.evaluate --threshold-rule val_clean_fpr<=0.05``
and ``eval.compare`` read them unchanged; the folder is a single native Step 4 model.

Exit codes: 0 done; 1 internal failure (a non-finite update included); 2 bad inputs (nothing written).
"""

import hashlib
import json
import math
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from promptshield import gpu as gpus
from promptshield.eval import cli
from promptshield.eval.dataset import EVAL_SPLITS, SPLIT_FILE, EvalDataset, load_eval_dataset
from promptshield.eval.predictions import (
    LOGIT_FIELD,
    REPO,
    SLOT_LOGITS_RULE,
    harness_git_state,
    make_header,
    predictions_name,
    sigmoid,
    write_predictions,
)
from promptshield.eval.publish import exclusive_lock
from promptshield.eval.slots import slot_logits
from promptshield.eval.threshold_rule import RULE, publish_folder
from promptshield.eval.val_threshold import THRESHOLD_FILE
from promptshield.train.data import PAIRS_PER_UPDATE, load_train_pairs, schedule, update_batches
from promptshield.train.model import TRAIN_CONFIGS

DEFAULT_UPDATES = 6750  # 10 epochs of v1 train (675 full updates each)
DEFAULT_WARMUP = 500
DEFAULT_PRINT_EVERY = 100
OVERFIT_UPDATES = 300
OVERFIT_WARMUP = 20
OVERFIT_PRINT_EVERY = 20
OVERFIT_FILE = "overfit.json"
MICRO_CANDIDATES = (8, 4, 2, 1)
CHECKPOINT = "model.pt"
RUN_FILE = "run.json"
LOG_FILE = "train_log.jsonl"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lr_factor(update: int, total: int, warmup: int) -> float:
    """The multiplier for update ``update`` (0-based): linear warmup to 1, then cosine to 0 at the last."""
    if update < warmup:
        return (update + 1) / warmup
    span = max(1, total - 1 - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (update - warmup) / span)))


def _decode_eval(path: Path) -> np.ndarray:
    from promptshield.spike.loader import decode

    return np.ascontiguousarray(decode(path).transpose(2, 0, 1), dtype=np.float32) / 255.0


def infer(model, images, device: str, amp: bool, num_workers: int, batch_size: int = 16):
    """(image logits (N,), patch grids (N, 25, 40)), float32, in ``images`` order. No augmentation."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    class Pages(Dataset):
        def __len__(self):
            return len(images)

        def __getitem__(self, i):
            return torch.from_numpy(_decode_eval(images[i].image_path))

    loader = DataLoader(Pages(), batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=torch.device(device).type == "cuda")
    logits, grids = [], []
    model.eval()
    with torch.no_grad(), torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
        for x in loader:
            img, patch = model(x.to(device, non_blocking=True))
            logits.append(img.float().cpu().numpy())
            grids.append(patch.float().cpu().numpy())
    return np.concatenate(logits), np.concatenate(grids)


def score_rows(images, logits: np.ndarray, grids: np.ndarray) -> list[dict]:
    rows = []
    for image, logit, grid in zip(images, logits, grids, strict=True):
        z = float(logit)
        if not math.isfinite(z):
            raise FloatingPointError(f"image {image.index}: non-finite image logit {z}")
        rows.append({"index": image.index, "score": sigmoid(z), "logit": z,
                     "slot_logits": list(slot_logits(grid, image.slots))})
    return rows


def write_split(dataset: EvalDataset, out: Path, ckpt_dir: Path, split: str, model, device: str, amp: bool,
                workers: int, model_id: str, frozen: dict, extra: dict) -> None:
    images = dataset.split(split)
    logits, grids = infer(model, images, device, amp, workers)
    grid_path = ckpt_dir / f"patch_grids-{split}.npz"
    np.savez_compressed(grid_path, index=np.array([i.index for i in images]), image_logit=logits, grid=grids)
    header = make_header(model_id, split, dataset, {**extra, "frozen": frozen, "logit_field": LOGIT_FIELD,
                                                    "slot_logits_rule": SLOT_LOGITS_RULE, "threshold_rule": RULE,
                                                    "patch_grids_sha256": sha256_file(grid_path)})
    write_predictions(out / predictions_name(split), header, score_rows(images, logits, grids), dataset)


def check_outputs_free(out: Path, ckpt_dir: Path) -> None:
    names = [out / predictions_name(s) for s in EVAL_SPLITS] + [out / THRESHOLD_FILE, out / RUN_FILE,
                                                                 ckpt_dir / CHECKPOINT]
    found = [p for p in names if p.exists() or p.is_symlink()]
    if found:
        raise cli.InputError(f"{found[0]} already exists; outputs are never overwritten (delete it to re-run)")


class ComponentLoss:
    """Wraps ``train.loss.loss_sums`` and accumulates each term's contribution to the update loss
    (image BCE / I, patch / I, ranking / P: unweighted, so L = img + 1.0 * patch + 0.5 * rank)."""

    def __init__(self, inner, n_images: int, n_pairs: int):
        self.inner, self.n_images, self.n_pairs = inner, n_images, n_pairs
        self.reset()

    def reset(self) -> None:
        self.img = self.patch = self.rank = 0.0

    def __call__(self, img_logit, patch_logit, batch, sl):
        img, patch, rank = self.inner(img_logit, patch_logit, batch, sl)
        self.img += float(img.detach()) / self.n_images
        self.patch += float(patch.detach()) / self.n_images
        self.rank += float(rank.detach()) / self.n_pairs
        return img, patch, rank


def train(args, dataset_root: Path, dev: dict, run: dict, log_path: Path):
    """Build and train; returns the trained model. Fills ``run`` as it goes."""
    import torch

    from promptshield.models.heads import param_groups
    from promptshield.spike import update
    from promptshield.spike.configs import load_spike_config
    from promptshield.train.loss import loss_sums
    from promptshield.train.model import build_train_model

    device = dev["device"]
    cuda = device.startswith("cuda")
    amp_dtype = torch.bfloat16 if cuda and not args.no_amp else None
    torch.manual_seed(args.seed)
    if cuda:
        torch.backends.cudnn.benchmark = True
    model, info = build_train_model(args.config, pretrained=not args.no_pretrained, cfg=load_spike_config())
    run["model"] = info
    model = model.to(device)

    overfit = args.overfit_pairs is not None
    pairs = load_train_pairs(dataset_root, args.overfit_pairs if overfit else args.max_train_pairs)
    if overfit and len(pairs) < args.overfit_pairs:
        raise cli.InputError(f"--overfit-pairs {args.overfit_pairs}: the dataset has only {len(pairs)} train pairs")
    seq = schedule(len(pairs), args.updates, args.seed)
    run["data"] = {"train_pairs": len(pairs), "updates": args.updates,
                   "updates_per_epoch": len(pairs) // PAIRS_PER_UPDATE,
                   "epochs": args.updates / (len(pairs) // PAIRS_PER_UPDATE),
                   "schedule_sha256": hashlib.sha256(json.dumps(seq).encode()).hexdigest(),
                   "augmentation": not overfit, "pair_ids": [p.pair_id for p in pairs] if overfit else None}

    def make_opt(m):
        return torch.optim.AdamW(param_groups(m))

    opt = make_opt(model)
    base_lrs = [g["lr"] for g in opt.param_groups]
    batches = update_batches(pairs, seq, args.seed, device, args.workers, aug=not overfit)
    first = next(batches)
    if args.micro is not None:
        micro = args.micro
    elif cuda:
        micro = update.choose_micro_pairs(model, make_opt, first, MICRO_CANDIDATES, device, amp_dtype=amp_dtype,
                                          loss_sum=loss_sums)
    else:
        micro = PAIRS_PER_UPDATE
    run["micro_pairs"] = micro
    run["accumulation_steps"] = len(update.split_pairs(PAIRS_PER_UPDATE, micro))
    print(f"[{_now()}] {args.config}: {len(pairs)} train pairs, {args.updates} updates, micro {micro} pairs, "
          f"device {device}", flush=True)

    per_epoch = len(pairs) // PAIRS_PER_UPDATE
    epoch_losses: dict[int, list[float]] = {}
    parts = ComponentLoss(loss_sums, 2 * PAIRS_PER_UPDATE, PAIRS_PER_UPDATE)
    window: list[dict] = []
    run["curve"] = []
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as log:
        for u in range(args.updates):
            batch = first if u == 0 else next(batches)
            factor = lr_factor(u, args.updates, args.warmup)
            for group, base in zip(opt.param_groups, base_lrs, strict=True):
                group["lr"] = base * factor
            parts.reset()
            loss = update.accumulated_update(model, opt, batch, micro, device, amp_dtype=amp_dtype,
                                             loss_sum=parts)
            epoch_losses.setdefault(u // per_epoch, []).append(loss)
            rec = {"update": u + 1, "loss": loss, "img_bce": parts.img, "patch_bce": parts.patch,
                   "rank": parts.rank, "lr_factor": factor, "elapsed_s": round(time.perf_counter() - t0, 3)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            window.append(rec)
            if (u + 1) % args.print_every == 0 or u + 1 == args.updates:
                mean = {k: sum(r[k] for r in window) / len(window) for k in ("loss", "img_bce", "patch_bce", "rank")}
                run["curve"].append({"update": u + 1, **mean, "lr_factor": factor})
                window = []
                rate = (u + 1) / (time.perf_counter() - t0)
                print(f"[{_now()}] update {u + 1}/{args.updates}  loss {mean['loss']:.4f}  "
                      f"img_bce {mean['img_bce']:.4f}  patch_bce {mean['patch_bce']:.4f}  rank {mean['rank']:.4f}  "
                      f"{rate:.2f} upd/s  eta {(args.updates - u - 1) / rate / 60:.1f} min", flush=True)
    if cuda:
        torch.cuda.synchronize(device)
    run["train_seconds"] = time.perf_counter() - t0
    run["epoch_mean_loss"] = {str(e + 1): sum(v) / len(v) for e, v in sorted(epoch_losses.items())}
    if cuda:
        run["peak_alloc_bytes"] = torch.cuda.max_memory_allocated(device)
    return model, amp_dtype is not None


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.train.run", "Lean Step 4 training run for one configuration.")
        p.add_argument("--config", required=True, choices=TRAIN_CONFIGS)
        p.add_argument("--dataset", type=Path, required=True, help="the v1 dataset folder")
        p.add_argument("--out", type=Path, required=True, help="results folder: predictions, record, run.json")
        p.add_argument("--checkpoint-dir", type=Path, required=True, help="checkpoint, patch grids, train log")
        p.add_argument("--device", default="cuda", help="cuda, cuda:N (or cpu/mps for tests)")
        p.add_argument("--updates", type=int, default=None,
                       help=f"default {DEFAULT_UPDATES} ({OVERFIT_UPDATES} with --overfit-pairs)")
        p.add_argument("--warmup", type=int, default=None,
                       help=f"default {DEFAULT_WARMUP} ({OVERFIT_WARMUP} with --overfit-pairs)")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--micro", type=int, choices=MICRO_CANDIDATES, default=None,
                       help="micro-batch in pairs (default: largest that fits on CUDA, 8 elsewhere)")
        p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
        p.add_argument("--max-train-pairs", type=int, default=None, help="smoke tests only: first N train pairs")
        p.add_argument("--no-pretrained", action="store_true", help="smoke tests only")
        p.add_argument("--no-amp", action="store_true", help="fp32 throughout (bf16 autocast is CUDA-only anyway)")
        p.add_argument("--print-every", type=int, default=None,
                       help=f"default {DEFAULT_PRINT_EVERY} ({OVERFIT_PRINT_EVERY} with --overfit-pairs)")
        p.add_argument("--overfit-pairs", type=int, default=None,
                       help="sanity check: train on the first N train pairs (multiple of 8), no augmentation, "
                            "then report image AUROC and pair accuracy on them; writes only overfit.json")
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        overfit = args.overfit_pairs is not None
        if overfit and (args.overfit_pairs < PAIRS_PER_UPDATE or args.overfit_pairs % PAIRS_PER_UPDATE):
            raise cli.InputError(f"--overfit-pairs must be a positive multiple of {PAIRS_PER_UPDATE}")
        if overfit and args.max_train_pairs is not None:
            raise cli.InputError("--overfit-pairs and --max-train-pairs are exclusive")
        if args.updates is None:
            args.updates = OVERFIT_UPDATES if overfit else DEFAULT_UPDATES
        if args.warmup is None:
            args.warmup = min(args.updates, OVERFIT_WARMUP if overfit else DEFAULT_WARMUP)
        if args.print_every is None:
            args.print_every = OVERFIT_PRINT_EVERY if overfit else DEFAULT_PRINT_EVERY
        if args.updates < 1 or not 1 <= args.warmup <= args.updates:
            raise cli.InputError("--updates must be >= 1 and --warmup between 1 and --updates")
        try:
            dev = gpus.describe(args.device)
        except gpus.UnsupportedGPU as exc:
            raise cli.InputError(f"unsupported device: {exc}") from None
        if overfit:
            _overfit(args, dev)
            return
        check_outputs_free(args.out, args.checkpoint_dir)
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
        args.out.mkdir(parents=True, exist_ok=True)
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        with exclusive_lock(args.out):
            check_outputs_free(args.out, args.checkpoint_dir)
            _run(args, dataset, dev)

    return cli.run(body)


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    """P(pos score > neg score), ties counting one half (Mann-Whitney)."""
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def score_pairs(model, pairs, device: str, amp: bool) -> tuple[np.ndarray, np.ndarray]:
    """(clean logits, injected logits) for ``pairs``, eval mode, no augmentation, one pair at a time."""
    import torch

    from promptshield.train.data import pair_example

    clean, injected = [], []
    model.eval()
    with torch.no_grad(), torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
        for pair in pairs:
            x, _, _ = pair_example(pair, 0, 0, aug=False)
            img, _ = model(torch.from_numpy(x).to(device))
            clean.append(float(img[0]))
            injected.append(float(img[1]))
    return np.array(clean), np.array(injected)


def _overfit(args, dev: dict) -> None:
    """The overfit sanity check (module docstring)."""
    from promptshield.spike.run import environment
    from promptshield.train.data import load_train_pairs

    out_file = args.out / OVERFIT_FILE
    if out_file.exists() or (args.checkpoint_dir / LOG_FILE).exists():
        raise cli.InputError(f"{out_file} or {args.checkpoint_dir / LOG_FILE} already exists; never overwritten")
    args.out.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run: dict = {"started_at": _now(), "mode": "overfit", "config": args.config, "seed": args.seed, "device": dev,
                 "environment": environment(dev),
                 "recipe": {"overfit_pairs": args.overfit_pairs, "updates": args.updates, "warmup": args.warmup,
                            "pairs_per_update": PAIRS_PER_UPDATE, "augmentation": False,
                            "pretrained": not args.no_pretrained}}
    model, amp = train(args, args.dataset, dev, run, args.checkpoint_dir / LOG_FILE)
    pairs = load_train_pairs(args.dataset, args.overfit_pairs)
    clean, injected = score_pairs(model, pairs, dev["device"], amp)
    run["final"] = {"image_auroc": auroc(clean, injected), "pair_accuracy": float(np.mean(injected > clean)),
                    "clean_logits": clean.tolist(), "injected_logits": injected.tolist(),
                    "mean_margin": float(np.mean(injected - clean))}
    run["finished_at"] = _now()
    out_file.write_text(json.dumps(run, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    f = run["final"]
    print(f"[{_now()}] overfit {args.overfit_pairs} pairs: image AUROC {f['image_auroc']:.4f}  "
          f"pair accuracy {f['pair_accuracy']:.4f}  mean margin {f['mean_margin']:.4f}  -> {out_file}", flush=True)


def _run(args, dataset: EvalDataset, dev: dict) -> None:
    import torch

    from promptshield.spike.run import environment

    run: dict = {"started_at": _now(), "config": args.config, "seed": args.seed, "device": dev,
                 "environment": environment(dev), "dataset_fingerprint": dataset.fingerprint,
                 "recipe": {"updates": args.updates, "warmup": args.warmup, "pairs_per_update": PAIRS_PER_UPDATE,
                            "lr_backbone": 1e-4, "lr_head": 1e-3, "weight_decay": 0.05, "clip_norm": 1.0,
                            "lambda_patch": 1.0, "mu_rank": 0.5, "schedule": "linear warmup + cosine to 0",
                            "checkpoint": "final", "max_train_pairs": args.max_train_pairs,
                            "pretrained": not args.no_pretrained}}
    model, amp = train(args, dataset.root, dev, run, args.checkpoint_dir / LOG_FILE)
    ckpt = args.checkpoint_dir / CHECKPOINT
    torch.save(model.state_dict(), ckpt)
    run["checkpoint_sha256"] = sha256_file(ckpt)
    config_sha = hashlib.sha256(json.dumps({"config": args.config, "recipe": run["recipe"], "seed": args.seed},
                                           sort_keys=True).encode()).hexdigest()
    frozen = {"weights_sha256": run["checkpoint_sha256"], "config_sha256": config_sha,
              "git_commit": harness_git_state().commit, "seed": args.seed}
    model_id = f"lean_{args.config}"
    extra = {"config": args.config, "train_updates": args.updates, "micro_pairs": run["micro_pairs"],
             "gpu": dev.get("gpu")}
    t0 = time.perf_counter()
    write_split(dataset, args.out, args.checkpoint_dir, "val", model, dev["device"], amp, args.workers, model_id,
                frozen, extra)
    record, _ = publish_folder(args.out, dataset, model_id)
    for split in ("test_id", "test_ood"):
        write_split(dataset, args.out, args.checkpoint_dir, split, model, dev["device"], amp, args.workers,
                    model_id, frozen, extra)
    run["inference_seconds"] = time.perf_counter() - t0
    run["threshold"] = record["headline"]
    run["frozen"] = frozen
    run["patch_grids_sha256"] = {s: sha256_file(args.checkpoint_dir / f"patch_grids-{s}.npz") for s in EVAL_SPLITS}
    run["finished_at"] = _now()
    (args.out / RUN_FILE).write_text(json.dumps(run, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(f"[{_now()}] wrote {args.out} and {ckpt}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
