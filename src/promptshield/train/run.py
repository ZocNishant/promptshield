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

``--train-fraction F`` (scaling ablation, default 1) keeps a seeded fraction F of the v1 train attack
phrases and only the pairs whose attack phrase is kept; benign phrases are not filtered
(``train.data.phrase_subset``); the update count, recipe and seed are unchanged, so the smaller set is
seen for more epochs. ``run.json`` records F, the kept phrase ids and their SHA-256 under
``data.phrase_subset``; for F < 1 the model id becomes ``lean_<config>_frac<F>``.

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
from promptshield.train.data import PAIRS_PER_UPDATE, load_train_pairs, phrase_subset, schedule, update_batches
from promptshield.train.model import TRAIN_CONFIGS

DEFAULT_UPDATES = 6750  # 10 epochs of v1 train (675 full updates each)
DEFAULT_WARMUP = 500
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


def train(args, dataset_root: Path, dev: dict, run: dict, log_path: Path, *, select_pairs=None, image_targets=None,
          loss_sum=None, pairs=None, resume=None, recipe_record=None):
    """Build and train; returns the trained model. Fills ``run`` as it goes.

    Hooks for the v2 distillation arms (``train.distill``); all default to the v1 recipe:
    ``select_pairs(pairs) -> pairs`` runs after the train fraction and ``--max-train-pairs``, before the
    schedule; ``image_targets(pairs) -> (n, 2) array`` replaces the hard image labels
    (``data.update_batches``); ``loss_sum`` replaces ``train.loss.loss_sums``; ``pairs`` (a list of
    ``TrainPair``) replaces reading them from ``dataset_root`` (Stage A builds them from its verified
    train+val view).

    ``resume`` (a ``train.resume.Resume``, default off) saves the full training state every
    ``resume.every`` updates and after the last, and resumes from a snapshot of the same identity. The
    data identity (schedule, pairs, targets) and the matched recipe in force (``recipe_record(amp) ->
    dict``: precision and backend settings) are bound here and checked against every snapshot's meta
    **before** any snapshot is loaded or written; the recipe is checked again before every save."""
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

    loaded = load_train_pairs(dataset_root) if pairs is None else list(pairs)
    pairs, subset = phrase_subset(loaded, args.train_fraction, args.seed)
    if args.max_train_pairs:
        pairs = pairs[: args.max_train_pairs]
    if select_pairs is not None:
        pairs = select_pairs(pairs)
    targets = image_targets(pairs) if image_targets is not None else None
    loss_sum = loss_sum or loss_sums
    seq = schedule(len(pairs), args.updates, args.seed)
    print(f"[{_now()}] train fraction {args.train_fraction}: {subset['attack_phrases']['kept']}/"
          f"{subset['attack_phrases']['total']} attack phrases (benign unfiltered: "
          f"{subset['benign_phrases']['in_kept_pairs']}/{subset['benign_phrases']['total']} in kept pairs), "
          f"{subset['pairs']['kept']}/{subset['pairs']['total']} "
          f"pairs (kept phrases sha256 {subset['kept_phrases_sha256'][:12]})", flush=True)
    run["train_fraction"] = args.train_fraction
    run["kept_phrases_sha256"] = subset["kept_phrases_sha256"]
    run["data"] = {"train_pairs": len(pairs), "updates": args.updates, "phrase_subset": subset,
                   "updates_per_epoch": len(pairs) // PAIRS_PER_UPDATE,
                   "epochs": args.updates / (len(pairs) // PAIRS_PER_UPDATE),
                   "schedule_sha256": hashlib.sha256(json.dumps(seq).encode()).hexdigest()}

    def make_opt(m):
        return torch.optim.AdamW(param_groups(m))

    opt = make_opt(model)
    base_lrs = [g["lr"] for g in opt.param_groups]
    saved = None
    if resume is not None:
        recipe = recipe_record(amp_dtype is not None) if recipe_record is not None else None
        gen = resume.bind({"schedule_sha256": run["data"]["schedule_sha256"], "train_pairs": len(pairs),
                           "updates": args.updates, "kept_phrases_sha256": subset["kept_phrases_sha256"],
                           "image_targets_sha256": None if targets is None else hashlib.sha256(
                               np.ascontiguousarray(targets, dtype=np.float32).tobytes()).hexdigest(),
                           "matched_recipe": recipe})
        if gen is not None:
            saved = resume.load(gen)  # on the CPU; the model and optimizer loaders place their own tensors
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            if [float(x) for x in saved["base_lrs"]] != [float(x) for x in base_lrs]:
                raise FloatingPointError(f"saved base learning rates {saved['base_lrs']} differ from {base_lrs}")
            print(f"[{_now()}] resuming from update {saved['update']}/{args.updates} ({gen.state_path.name}, "
                  f"found by {resume.found_by})", flush=True)
    start = saved["update"] if saved else 0
    batches = update_batches(pairs, seq, args.seed, device, args.workers, image_targets=targets, start=start)
    first = next(batches) if start < args.updates else None  # creating the loader draws from the CPU RNG
    if saved:
        micro = int(saved["micro"])  # never probed again: the resumed run keeps the first segment's micro-batch
    elif args.micro is not None:
        micro = args.micro
    elif cuda:
        micro = update.choose_micro_pairs(model, make_opt, first, MICRO_CANDIDATES, device, amp_dtype=amp_dtype,
                                          loss_sum=loss_sum)
    else:
        micro = PAIRS_PER_UPDATE
    run["micro_pairs"] = micro
    run["accumulation_steps"] = len(update.split_pairs(PAIRS_PER_UPDATE, micro))
    print(f"[{_now()}] {args.config}: {len(pairs)} train pairs, {args.updates} updates, micro {micro} pairs, "
          f"device {device}", flush=True)

    per_epoch = len(pairs) // PAIRS_PER_UPDATE
    losses: list[float] = [float(x) for x in saved["losses"]] if saved else []
    log_rows: list[dict] = list(saved["log"]) if saved else []
    if saved:  # after the loader exists, as in the uninterrupted run at this update
        from promptshield.train.resume import restore_rng

        restore_rng(saved["rng"], device)
    offset = float(saved["elapsed_s"]) if saved else 0.0
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as log:
        log.writelines(json.dumps(row) + "\n" for row in log_rows)
        for u in range(start, args.updates):
            batch = first if u == start else next(batches)
            factor = lr_factor(u, args.updates, args.warmup)
            for group, base in zip(opt.param_groups, base_lrs, strict=True):
                group["lr"] = base * factor
            loss = update.accumulated_update(model, opt, batch, micro, device, amp_dtype=amp_dtype,
                                             loss_sum=loss_sum)
            losses.append(loss)
            elapsed = offset + time.perf_counter() - t0
            row = {"update": u + 1, "loss": loss, "lr_factor": factor, "elapsed_s": round(elapsed, 3)}
            log_rows.append(row)
            log.write(json.dumps(row) + "\n")
            if resume is not None and resume.due(u + 1, args.updates):
                log.flush()
                from promptshield.train.resume import capture_rng

                resume.check_recipe(recipe_record(amp_dtype is not None) if recipe_record is not None else None)
                resume.save({"update": u + 1, "updates": args.updates, "model": model.state_dict(),
                             "optimizer": opt.state_dict(), "base_lrs": [float(x) for x in base_lrs],
                             "rng": capture_rng(device), "micro": micro,
                             "data_position": (u + 1) * PAIRS_PER_UPDATE, "losses": losses, "log": log_rows,
                             "elapsed_s": elapsed})
            if (u + 1) % args.print_every == 0 or u + 1 == args.updates:
                recent = losses[(u // per_epoch) * per_epoch:][-args.print_every:]
                rate = (u + 1 - start) / (time.perf_counter() - t0)
                print(f"[{_now()}] update {u + 1}/{args.updates}  loss {sum(recent) / len(recent):.4f}  "
                      f"{rate:.2f} upd/s  eta {(args.updates - u - 1) / rate / 60:.1f} min", flush=True)
    epoch_losses: dict[int, list[float]] = {}
    for u, loss in enumerate(losses):
        epoch_losses.setdefault(u // per_epoch, []).append(loss)
    if cuda:
        torch.cuda.synchronize(device)
    run["train_seconds"] = offset + time.perf_counter() - t0
    if resume is not None:
        run["resume"] = resume.record()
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
        p.add_argument("--updates", type=int, default=DEFAULT_UPDATES)
        p.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--micro", type=int, choices=MICRO_CANDIDATES, default=None,
                       help="micro-batch in pairs (default: largest that fits on CUDA, 8 elsewhere)")
        p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
        p.add_argument("--train-fraction", type=float, default=1.0,
                       help="scaling ablation: keep this seeded fraction of train attack phrases")
        p.add_argument("--max-train-pairs", type=int, default=None, help="smoke tests only: first N train pairs")
        p.add_argument("--no-pretrained", action="store_true", help="smoke tests only")
        p.add_argument("--no-amp", action="store_true", help="fp32 throughout (bf16 autocast is CUDA-only anyway)")
        p.add_argument("--print-every", type=int, default=100)
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        if args.updates < 1 or not 1 <= args.warmup <= args.updates:
            raise cli.InputError("--updates must be >= 1 and --warmup between 1 and --updates")
        if not 0.0 < args.train_fraction <= 1.0:
            raise cli.InputError("--train-fraction must be in (0, 1]")
        try:
            dev = gpus.describe(args.device)
        except gpus.UnsupportedGPU as exc:
            raise cli.InputError(f"unsupported device: {exc}") from None
        check_outputs_free(args.out, args.checkpoint_dir)
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
        args.out.mkdir(parents=True, exist_ok=True)
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        with exclusive_lock(args.out):
            check_outputs_free(args.out, args.checkpoint_dir)
            _run(args, dataset, dev)

    return cli.run(body)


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
    frozen_cfg = {"config": args.config, "recipe": run["recipe"], "seed": args.seed}
    if args.train_fraction != 1.0:  # F = 1 keeps the pre-ablation config hash
        frozen_cfg["train_fraction"] = args.train_fraction
        frozen_cfg["kept_phrases_sha256"] = run["kept_phrases_sha256"]
    config_sha = hashlib.sha256(json.dumps(frozen_cfg, sort_keys=True).encode()).hexdigest()
    frozen = {"weights_sha256": run["checkpoint_sha256"], "config_sha256": config_sha,
              "git_commit": harness_git_state().commit, "seed": args.seed}
    model_id = f"lean_{args.config}" + (f"_frac{args.train_fraction:g}" if args.train_fraction != 1.0 else "")
    extra = {"config": args.config, "train_updates": args.updates, "micro_pairs": run["micro_pairs"],
             "gpu": dev.get("gpu")}
    if args.train_fraction != 1.0:
        extra["train_fraction"] = args.train_fraction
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
