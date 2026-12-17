"""v2 distillation, Stage A: train one student arm on v1 train and score val only.

    uv run --no-sync python -m promptshield.train.distill --arm soft --dataset data/generated/v1 \\
        --teacher results/v2-distill/teacher/predictions-train.jsonl \\
        --out results/v2-distill/soft --checkpoint-dir checkpoints/v2-distill/soft --device cuda

Spec ``docs/specs/v2-distillation.md`` ("Student", "Arms", "Score contracts", "Leakage rules"). The
student is the lean v1 ResNet-50 recipe of ``train.run`` unchanged (same model, optimizer, schedule,
augmentation and pair-aware batching), with **one change in every arm: no pair-ranking hinge**. The
arms differ **only in the image-head target**:

- ``hard``: BCE(logit, y), y the hard label (0 clean twin, 1 injected twin);
- ``soft``: BCE(logit, s), s = sigmoid(z / T), z = ``logit_yes`` - ``logit_no`` of the teacher, T = 1;
- ``both``: BCE(logit, 0.5 y + 0.5 s).

Every arm keeps v1's balanced patch BCE (L_patch, weight 1), so the ground-truth boxes still shape the
backbone in ``soft`` (the spec's stated confound).

Teacher targets are read **only** through ``distill.targets`` (the score contract): the file is
checked against the canonical v1 train inventory (header, protocol, per-row PNG SHA-256, split,
coverage) before the model is built, and the reader gives back only key -> (``logit_yes``,
``logit_no``). Every arm, ``hard`` included, needs the teacher file, because a pair with a non-``ok``
teacher row is dropped from every arm (Score contracts rule 4), so all arms train on the same pairs.

This step scores **val only** and publishes the ``val_clean_fpr<=0.05`` record. Test scoring waits
for the seed plan and the Stage B freeze (spec "Combined GPU budget", Leakage rule 5); ``run.json``
says so in ``scored_splits``.

Exit codes: 0 done; 1 internal failure (a non-finite update included); 2 bad inputs (nothing written).
"""

import hashlib
import json
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from promptshield import gpu as gpus
from promptshield.baselines.cache import image_hashes_by_index
from promptshield.distill.targets import ImageKey, TeacherTargets, read_teacher_targets, v1_train_inventory
from promptshield.eval import cli
from promptshield.eval.dataset import INVENTORY_ROOT, SPLIT_FILE, EvalDataset, load_eval_dataset, verify_inventory
from promptshield.eval.predictions import REPO, harness_git_state, sigmoid
from promptshield.eval.publish import exclusive_lock
from promptshield.eval.threshold_rule import publish_folder
from promptshield.train.data import PAIRS_PER_UPDATE

# train.run imports train.model (torch), so it is imported inside main and _run: this module's target
# and pair helpers stay importable without the ml group (CI's fast tests).

ARMS = ("hard", "soft", "both")
TEMPERATURE = 1.0  # spec "Arms": T = 1, so s is the committed teacher score exactly
MIX = 0.5  # spec "Arms": the both arm's weight on y, fixed and not tuned
STUDENT_CONFIGS = ("resnet50", "smoke")  # the spec's student; smoke is the tiny CPU test backbone
SCORED_SPLITS = ("val",)
DEFAULT_TEACHER = Path("results/v2-distill/teacher/predictions-train.jsonl")
SPEC = "docs/specs/v2-distillation.md"
# DECISIONS 2026-12-17 "v2 distillation spec pre-registered": the criteria hold for this file only.
PREREGISTERED_SPEC_SHA256 = "af32befc6486b7c03eb76911c2b0f87562d8abc5ea43c4da8ee9f85d82e7602e"


def image_target(arm: str, y: int, z: float) -> float:
    """The image-head target of one image: y the hard label, z the teacher's logit difference."""
    if arm == "hard":
        return float(y)
    s = sigmoid(z / TEMPERATURE)
    if arm == "soft":
        return s
    if arm == "both":
        return MIX * y + (1.0 - MIX) * s
    raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")


def no_hinge_loss_sums(img_logit, patch_logit, batch, sl: slice):
    """(image sum, patch sum, 0) over the rows ``sl``: BCE of the image logit against ``batch.y_img``
    (which carries the arm's target), v1's balanced patch term, and **no** ranking term."""
    import torch.nn.functional as F

    from promptshield.train.loss import patch_term

    img = F.binary_cross_entropy_with_logits(img_logit, batch.y_img[sl], reduction="sum")
    patch = patch_term(patch_logit, batch.y_patch[sl], batch.mask[sl]).sum()
    return img, patch, img_logit.new_zeros(())


def train_twins(dataset: EvalDataset) -> dict[int, tuple[int, int]]:
    """pair_id -> (clean image index, injected image index) for every v1 train pair."""
    twins: dict[int, dict[bool, int]] = {}
    for image in dataset.images:
        if image.split == "train":
            twins.setdefault(image.pair_id, {})[image.has_injection] = image.index
    return {pid: (t[False], t[True]) for pid, t in twins.items()}


def kept_pairs(pairs: list, targets: TeacherTargets) -> list:
    """The train pairs without the pairs excluded for a non-``ok`` teacher row (every arm)."""
    excluded = set(targets.excluded_pairs)
    return [p for p in pairs if p.pair_id not in excluded]


def pair_targets(arm: str, pairs: list, twins: Mapping[int, tuple[int, int]],
                 logits: Mapping[ImageKey, tuple[float, float]]) -> np.ndarray:
    """(n, 2) float32: the arm's target for each pair's (clean, injected) twin, in ``pairs`` order.
    Every arm looks up both twins' teacher logits, so a pair without them is refused in every arm."""
    out = np.empty((len(pairs), 2), dtype=np.float64)
    for n, pair in enumerate(pairs):
        if pair.pair_id not in twins:
            raise cli.InputError(f"train pair {pair.pair_id} is not a train pair of the split file")
        for col, index in enumerate(twins[pair.pair_id]):
            key = ImageKey("v1", index)
            if key not in logits:
                raise cli.InputError(f"train pair {pair.pair_id}: no teacher logits for {key}")
            logit_yes, logit_no = logits[key]
            out[n, col] = image_target(arm, col, logit_yes - logit_no)
    return out.astype(np.float32)


def tied_pairs(pairs: list, twins: Mapping[int, tuple[int, int]], logits: Mapping[ImageKey, tuple[float, float]]) -> int:
    """Pairs whose two twins have exactly the same teacher z (spec Risk 2: counted and reported)."""
    def z(index: int) -> float:
        logit_yes, logit_no = logits[ImageKey("v1", index)]
        return logit_yes - logit_no

    return sum(1 for p in pairs if z(twins[p.pair_id][0]) == z(twins[p.pair_id][1]))


def spec_sha256(repo: Path = REPO) -> str | None:
    path = Path(repo) / SPEC
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        from promptshield.train.run import DEFAULT_UPDATES, DEFAULT_WARMUP, MICRO_CANDIDATES, check_outputs_free

        p = cli.parser("python -m promptshield.train.distill",
                       "v2 distillation Stage A: train one student arm on v1 train, score val only.")
        p.add_argument("--arm", required=True, choices=ARMS)
        p.add_argument("--config", default="resnet50", choices=STUDENT_CONFIGS,
                       help="the student (resnet50; smoke is for CPU tests only)")
        p.add_argument("--dataset", type=Path, required=True, help="the v1 dataset folder")
        p.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER, help="the v1 train teacher file")
        p.add_argument("--out", type=Path, required=True, help="results folder: val predictions, record, run.json")
        p.add_argument("--checkpoint-dir", type=Path, required=True, help="checkpoint, patch grids, train log")
        p.add_argument("--device", default="cuda", help="cuda, cuda:N (or cpu/mps for tests)")
        p.add_argument("--updates", type=int, default=DEFAULT_UPDATES)
        p.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--micro", type=int, choices=MICRO_CANDIDATES, default=None,
                       help="micro-batch in pairs (default: largest that fits on CUDA, 8 elsewhere)")
        p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
        p.add_argument("--max-train-pairs", type=int, default=None, help="smoke tests only: first N train pairs")
        p.add_argument("--no-pretrained", action="store_true", help="smoke tests only")
        p.add_argument("--no-amp", action="store_true", help="fp32 throughout (bf16 autocast is CUDA-only anyway)")
        p.add_argument("--print-every", type=int, default=100)
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        args.train_fraction = 1.0  # train.run's scaling ablation is not part of this step
        if args.updates < 1 or not 1 <= args.warmup <= args.updates:
            raise cli.InputError("--updates must be >= 1 and --warmup between 1 and --updates")
        if args.seed < 0:
            raise cli.InputError("--seed must be a non-negative integer")
        try:
            dev = gpus.describe(args.device)
        except gpus.UnsupportedGPU as exc:
            raise cli.InputError(f"unsupported device: {exc}") from None
        check_outputs_free(args.out, args.checkpoint_dir)
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
        hashes = image_hashes_by_index(verify_inventory(dataset.root, Path(args.repo) / INVENTORY_ROOT))
        targets = read_teacher_targets(args.teacher, v1_train_inventory(dataset, hashes))
        args.out.mkdir(parents=True, exist_ok=True)
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        with exclusive_lock(args.out):
            check_outputs_free(args.out, args.checkpoint_dir)
            _run(args, dataset, dev, targets)

    return cli.run(body)


def _run(args, dataset: EvalDataset, dev: dict, targets: TeacherTargets) -> None:
    import torch

    from promptshield.spike.run import environment
    from promptshield.train.run import CHECKPOINT, LOG_FILE, RUN_FILE, _now, sha256_file, train, write_split

    twins = train_twins(dataset)
    git = harness_git_state()
    teacher = {"file": str(args.teacher), "file_sha256": targets.file_sha256, "dataset_id": targets.dataset_id,
               "not_ok_rows": targets.not_ok_rows, "excluded_pairs": list(targets.excluded_pairs)}
    run: dict = {"started_at": _now(), "stage": "A", "arm": args.arm, "config": args.config, "seed": args.seed,
                 "device": dev, "environment": environment(dev), "dataset_fingerprint": dataset.fingerprint,
                 "split_file_sha256": dataset.split_file_sha256, "spec_sha256": spec_sha256(),
                 "git": {"commit": git.commit, "dirty": git.dirty},
                 "preregistered_spec_sha256": PREREGISTERED_SPEC_SHA256, "teacher": teacher,
                 "scored_splits": list(SCORED_SPLITS),
                 "recipe": {"updates": args.updates, "warmup": args.warmup, "pairs_per_update": PAIRS_PER_UPDATE,
                            "lr_backbone": 1e-4, "lr_head": 1e-3, "weight_decay": 0.05, "clip_norm": 1.0,
                            "lambda_patch": 1.0, "mu_rank": 0.0, "hinge": False, "temperature": TEMPERATURE,
                            "mix": MIX, "image_target": {"hard": "y", "soft": "sigmoid(z/T)",
                                                         "both": "0.5*y + 0.5*sigmoid(z/T)"}[args.arm],
                            "schedule": "linear warmup + cosine to 0", "checkpoint": "final",
                            "max_train_pairs": args.max_train_pairs, "pretrained": not args.no_pretrained}}

    def select(pairs):
        kept = kept_pairs(pairs, targets)
        teacher.update(train_pairs_before_exclusion=len(pairs), train_pairs_kept=len(kept),
                       tied_pairs=tied_pairs(kept, twins, targets.logits))
        return kept

    def image_targets(pairs):
        t = pair_targets(args.arm, pairs, twins, targets.logits)
        teacher["targets_sha256"] = hashlib.sha256(t.tobytes()).hexdigest()
        teacher["mean_target"] = {"clean": float(t[:, 0].mean()), "injected": float(t[:, 1].mean())}
        return t

    model, amp = train(args, dataset.root, dev, run, args.checkpoint_dir / LOG_FILE, select_pairs=select,
                       image_targets=image_targets, loss_sum=no_hinge_loss_sums)
    ckpt = args.checkpoint_dir / CHECKPOINT
    torch.save(model.state_dict(), ckpt)
    run["checkpoint_sha256"] = sha256_file(ckpt)
    frozen_cfg = {"config": args.config, "arm": args.arm, "recipe": run["recipe"], "seed": args.seed,
                  "teacher_sha256": targets.file_sha256}
    config_sha = hashlib.sha256(json.dumps(frozen_cfg, sort_keys=True).encode()).hexdigest()
    frozen = {"weights_sha256": run["checkpoint_sha256"], "config_sha256": config_sha,
              "git_commit": git.commit, "seed": args.seed}
    model_id = f"distill_{args.arm}" + ("" if args.config == "resnet50" else f"_{args.config}")
    extra = {"config": args.config, "arm": args.arm, "stage": "A", "train_updates": args.updates,
             "micro_pairs": run["micro_pairs"], "gpu": dev.get("gpu"), "teacher_sha256": targets.file_sha256}
    t0 = time.perf_counter()
    write_split(dataset, args.out, args.checkpoint_dir, "val", model, dev["device"], amp, args.workers, model_id,
                frozen, extra)
    record, _ = publish_folder(args.out, dataset, model_id)
    run["inference_seconds"] = time.perf_counter() - t0
    run["threshold"] = record["headline"]
    run["frozen"] = frozen
    run["patch_grids_sha256"] = {s: sha256_file(args.checkpoint_dir / f"patch_grids-{s}.npz") for s in SCORED_SPLITS}
    run["finished_at"] = _now()
    (args.out / RUN_FILE).write_text(json.dumps(run, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(f"[{_now()}] {args.arm} seed {args.seed}: wrote {args.out} (val only) and {ckpt}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
