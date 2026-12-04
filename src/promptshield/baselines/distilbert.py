"""Row 4, DistilBERT block classifier, 3 seeds: ``python -m promptshield.baselines.distilbert``.

Run on a GPU (Colab; see ``notebooks/step3_distilbert_colab.ipynb``):

    uv run --group ml python -m promptshield.baselines.distilbert train --seed 0 \\
        --dataset data/generated/v1 --ocr data/ocr/v1/rapidocr --checkpoints checkpoints/distilbert --device cuda
    ... (seeds 1 and 2) ...
    uv run --group ml python -m promptshield.baselines.distilbert score --dataset data/generated/v1 \\
        --ocr data/ocr/v1/rapidocr --checkpoints checkpoints/distilbert --out results/step-3/distilbert/ \\
        --device cuda

**train** fine-tunes ``distilbert-base-uncased`` (revision pinned in ``configs/baselines/models.json``)
on single OCR blocks of the train images, labelled by the block rule (``blocks.block_label``), with
the fixed recipe: AdamW lr 2e-5 (weight decay 0), batch 32, 3 epochs, linear schedule with 10%
warmup, gradient norm clipped at 1.0, class-weighted cross-entropy (positive weight = negatives /
positives), 64 tokens. After each epoch the val image-level AUROC (image = max over its blocks) is
computed; the best epoch's weights (earliest on a tie) are saved once, to ``<checkpoints>/seed<N>/``
with ``selection.json`` (epoch, AUROC per epoch, weights SHA-256, recipe, versions). The folder is
written under a temp name and renamed, so a seed folder that exists is complete; it is never
overwritten.

**score** checks each seed folder (weights, config and tokenizer files) against the digest in its
``selection.json`` before loading it, and again after,
scores val for all three seeds, passes the freeze preflight, then scores test_id and test_ood.
Each predictions file holds every image once per seed (``"seed"`` on each row); the harness reports
each seed and the seed mean. ``extra.frozen`` holds the three checkpoint digests (``checkpoint_digest``).

Exit codes: 0 done; 1 internal failure; 2 bad inputs (existing seed folder or outputs, missing or
changed checkpoint, unfinished OCR cache, refused preflight); 130 Ctrl-C.
"""

import hashlib
import importlib.metadata
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from promptshield.eval import cli
from promptshield.eval.dataset import INVENTORY_ROOT, SPLIT_FILE, EvalImage, load_eval_dataset
from promptshield.eval.metrics import auroc
from promptshield.eval.predictions import REPO

from .blocks import OcrView, image_score_max, load_ocr, training_blocks
from .runner import score_splits

MODEL_ID = "distilbert"
HF_ID = "distilbert/distilbert-base-uncased"
MODELS_FILE = "configs/baselines/models.json"
SELECTION = "selection.json"
WEIGHTS = "model.safetensors"
SEEDS = (0, 1, 2)
RECIPE = {"optimizer": "AdamW", "lr": 2e-5, "weight_decay": 0.0, "batch_size": 32, "epochs": 3,
          "schedule": "linear", "warmup_fraction": 0.1, "max_grad_norm": 1.0, "loss": "class-weighted cross-entropy",
          "max_length": 64, "selection": "best val image-level AUROC at an epoch end (earliest on a tie)"}
SCORE_BATCH = 256
DEVICES = ("cpu", "mps", "cuda")


def class_weight(labels: Sequence[int]) -> float:
    """Plain words: how much a positive block counts in the loss: negatives / positives in train."""
    pos = sum(1 for y in labels if y == 1)
    if pos == 0:
        raise ValueError("no positive training blocks")
    return (len(labels) - pos) / pos


class Trainer(Protocol):
    def train_epoch(self) -> None: ...
    def score_texts(self, texts: list[str]) -> list[float]: ...
    def snapshot(self): ...
    def save(self, snapshot, folder: Path) -> str: ...


def image_scores(scorer, view: OcrView, images: Sequence[EvalImage]) -> list[float]:
    """Plain words: each image's most suspicious block, P(injected); a page with no blocks scores ""."""
    texts = sorted({b.text for i in images for b in view.page_blocks(i.index)} | {""})
    prob = dict(zip(texts, scorer.score_texts(texts)))
    return [float(image_score_max([prob[b.text] for b in view.page_blocks(i.index)], prob[""])) for i in images]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _versions() -> dict:
    out = {}
    for name in ("torch", "transformers", "accelerate"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    try:
        import torch

        out["cuda"] = torch.version.cuda
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    return out


def train_seed(seed: int, train_blocks: tuple[list[str], list[int], list[str]], val_view: OcrView,
               val_images: Sequence[EvalImage], out_dir: Path,
               make_trainer: Callable[[int, list[str], list[int]], Trainer] | None = None) -> Path:
    """Plain words: train one seed with the fixed recipe, keep the epoch with the best val
    image-level AUROC, and save it once to ``out_dir/seed<N>`` (refused if it already exists)."""
    out_dir = Path(out_dir)
    folder = out_dir / f"seed{seed}"
    if folder.exists() or folder.is_symlink():
        raise cli.InputError(f"{folder} exists; a trained seed is never overwritten (delete it to retrain)")
    texts, labels, _ = train_blocks
    trainer = (make_trainer or HfTrainer)(seed, list(texts), list(labels))
    val_labels = np.array([i.has_injection for i in val_images], dtype=bool)
    history: list[float] = []
    best = None
    for epoch in range(1, RECIPE["epochs"] + 1):
        trainer.train_epoch()
        score = auroc(np.array(image_scores(trainer, val_view, val_images)), val_labels)
        history.append(float(score))
        print(f"seed {seed} epoch {epoch}: val image AUROC {score:.4f}", file=sys.stderr)
        if best is None or score > best[1]:
            best = (epoch, float(score), trainer.snapshot())
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f".seed{seed}.{os.getpid()}.tmp"
    sha = trainer.save(best[2], tmp)
    selection = {"seed": seed, "epoch": best[0], "val_auroc": best[1], "val_auroc_by_epoch": history,
                 "weights_sha256": sha, "checkpoint_sha256": checkpoint_digest(tmp), "hf_id": HF_ID,
                 "recipe": RECIPE, "class_weight": class_weight(labels),
                 "n_train_blocks": len(texts), "n_positive_blocks": int(sum(labels)), "versions": _versions()}
    (tmp / SELECTION).write_text(json.dumps(selection, indent=1) + "\n", encoding="utf-8")
    if folder.exists() or folder.is_symlink():
        raise cli.InputError(f"{folder} appeared during training; {tmp} is kept for you to inspect")
    os.rename(tmp, folder)
    return folder


# -- the real model (needs the ml group) ----------------------------------------------------------

class HfTrainer:
    """The fixed fine-tuning recipe on (text, label) blocks."""

    def __init__(self, seed: int, texts: list[str], labels: list[int], revision: str, device: str):
        import torch
        import transformers
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

        transformers.set_seed(seed)
        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(HF_ID, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(HF_ID, revision=revision, num_labels=2)
        self.model.to(device)
        self.ids = self.tokenizer(texts, truncation=True, max_length=RECIPE["max_length"])["input_ids"]
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.generator = torch.Generator().manual_seed(seed)
        self.loss = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, class_weight(labels)], device=device))
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=RECIPE["lr"],
                                           weight_decay=RECIPE["weight_decay"])
        steps = RECIPE["epochs"] * -(-len(texts) // RECIPE["batch_size"])
        self.scheduler = get_linear_schedule_with_warmup(self.optimizer, int(RECIPE["warmup_fraction"] * steps), steps)

    def _batch(self, rows: Sequence[Sequence[int]]):
        torch = self.torch
        width = max(len(r) for r in rows)
        pad = self.tokenizer.pad_token_id
        ids = torch.tensor([list(r) + [pad] * (width - len(r)) for r in rows], device=self.device)
        mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], device=self.device)
        return ids, mask

    def train_epoch(self) -> None:
        torch = self.torch
        self.model.train()
        order = torch.randperm(len(self.ids), generator=self.generator).tolist()
        size = RECIPE["batch_size"]
        for k in range(0, len(order), size):
            batch = order[k:k + size]
            ids, mask = self._batch([self.ids[i] for i in batch])
            logits = self.model(input_ids=ids, attention_mask=mask).logits
            loss = self.loss(logits, self.labels[batch].to(self.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), RECIPE["max_grad_norm"])
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)

    def score_texts(self, texts: list[str]) -> list[float]:
        return _score_texts(self.model, self.tokenizer, self.device, texts)

    def snapshot(self):
        return {k: v.detach().to("cpu").clone() for k, v in self.model.state_dict().items()}

    def save(self, snapshot, folder: Path) -> str:
        self.model.save_pretrained(folder, state_dict=snapshot, safe_serialization=True)
        self.tokenizer.save_pretrained(folder)
        return _sha256(folder / WEIGHTS)


def _score_texts(model, tokenizer, device: str, texts: list[str]) -> list[float]:
    """Plain words: P(injected) for each text, in batches sorted by length."""
    import torch

    model.eval()
    ids = tokenizer(texts, truncation=True, max_length=RECIPE["max_length"])["input_ids"]
    order = sorted(range(len(texts)), key=lambda i: len(ids[i]))
    out = [0.0] * len(texts)
    pad = tokenizer.pad_token_id
    with torch.no_grad():
        for k in range(0, len(order), SCORE_BATCH):
            batch = order[k:k + SCORE_BATCH]
            width = max(len(ids[i]) for i in batch)
            x = torch.tensor([ids[i] + [pad] * (width - len(ids[i])) for i in batch], device=device)
            m = torch.tensor([[1] * len(ids[i]) + [0] * (width - len(ids[i])) for i in batch], device=device)
            p = torch.softmax(model(input_ids=x, attention_mask=m).logits.float(), dim=1)[:, 1].cpu().tolist()
            for i, v in zip(batch, p):
                out[i] = float(v)
    return out


class HfScorer:
    def __init__(self, folder: Path, device: str):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder).to(device)
        self.device = device

    def score_texts(self, texts: list[str]) -> list[float]:
        return _score_texts(self.model, self.tokenizer, self.device, texts)


def load_scorer(folder: Path, device: str):
    return HfScorer(folder, device)


# -- CLI ------------------------------------------------------------------------------------------

def _revision(repo: Path) -> str:
    path = repo / MODELS_FILE
    try:
        entry = json.loads(path.read_text(encoding="utf-8")).get(HF_ID)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise cli.InputError(f"{path}: unreadable or malformed: {exc}") from None
    if not isinstance(entry, dict) or not isinstance(entry.get("revision"), str):
        raise cli.InputError(f"{path}: no pinned revision for {HF_ID}")
    return entry["revision"]


def checkpoint_digest(folder: Path) -> str:
    """Plain words: one SHA-256 over everything the scorer loads from a checkpoint folder: the
    weights, the model config and every tokenizer file. It is the SHA-256 of one line
    ``<name> <sha256>`` per file, in name order. ``selection.json`` records this digest, so it is
    left out. A sub-folder or symlink is refused, so nothing loaded can escape the digest."""
    folder = Path(folder)
    lines = []
    for path in sorted(folder.iterdir(), key=lambda p: p.name):
        if path.name == SELECTION:
            continue
        if path.is_symlink() or not path.is_file():
            raise cli.InputError(f"{path}: a checkpoint folder holds only regular files")
        lines.append(f"{path.name} {_sha256(path)}\n")
    if not any(line.startswith(f"{WEIGHTS} ") for line in lines):
        raise cli.InputError(f"{folder / WEIGHTS} is missing")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def _checked_seed(root: Path, seed: int) -> tuple[Path, str]:
    """Plain words: a finished seed folder whose files (weights, config, tokenizer) still match
    the digest in its selection.json. Returns the folder and that digest."""
    folder = root / f"seed{seed}"
    selection_path = folder / SELECTION
    try:
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise cli.InputError(f"{selection_path}: missing or malformed ({exc}); train seed {seed} first") from None
    digest = checkpoint_digest(folder)
    if digest != selection.get("checkpoint_sha256"):
        raise cli.InputError(f"{folder}: checkpoint digest {digest} differs from {selection_path}'s "
                             f"{selection.get('checkpoint_sha256')}; the weights, config or tokenizer changed")
    return folder, digest


def _seed_arg(text: str) -> int:
    if text not in {str(s) for s in SEEDS}:
        raise cli.InputError(f"--seed must be one of {', '.join(map(str, SEEDS))}, got {text!r}")
    return int(text)


def _train(args) -> None:
    revision = _revision(args.repo)
    dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
    view = load_ocr(args.ocr, dataset, args.repo / INVENTORY_ROOT)
    folder = args.checkpoints / f"seed{args.seed}"
    if folder.exists() or folder.is_symlink():
        raise cli.InputError(f"{folder} exists; a trained seed is never overwritten (delete it to retrain)")
    blocks = training_blocks(view, dataset.split("train"))
    print(f"seed {args.seed}: {len(blocks[0])} train blocks, {sum(blocks[1])} positive", file=sys.stderr)

    def make(seed, texts, labels):
        return HfTrainer(seed, texts, labels, revision=revision, device=args.device)

    folder = train_seed(args.seed, blocks, view, dataset.split("val"), args.checkpoints, make_trainer=make)
    print(f"saved {folder}")


def _score(args) -> None:
    if args.out.exists() and not args.out.is_dir():
        raise cli.InputError(f"--out {args.out} is a file, not a folder")
    revision = _revision(args.repo)
    seeds = {seed: _checked_seed(args.checkpoints, seed) for seed in SEEDS}
    dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
    view = load_ocr(args.ocr, dataset, args.repo / INVENTORY_ROOT)
    scorers = {seed: load_scorer(folder, args.device) for seed, (folder, _) in seeds.items()}
    for folder, digest in seeds.values():  # again after loading: nothing changed while it was read
        if checkpoint_digest(folder) != digest:
            raise cli.InputError(f"{folder}: checkpoint files changed while they were being loaded")
    selections ={str(seed): json.loads((folder / SELECTION).read_text(encoding="utf-8"))
                  for seed, (folder, _) in seeds.items()}
    frozen = {"hf_id": HF_ID, "revision": revision, "max_length": RECIPE["max_length"],
              "checkpoints": {str(seed): sha for seed, (_, sha) in seeds.items()},
              "ocr_manifest_sha256": view.manifest_sha256,
              "ocr_entries_sha256": view.entries_sha256}
    extra = {"input": "whole-page OCR blocks", "ocr_manifest_sha256": view.manifest_sha256,
             "ocr_engine": view.manifest.get("engine_version"), "recipe": RECIPE, "device": args.device,
             "versions": _versions(),
             "selected_epochs": {s: {"epoch": v.get("epoch"), "val_auroc_by_epoch": v.get("val_auroc_by_epoch")}
                                 for s, v in selections.items()},
             "empty_pages": {s: view.empty_pages(dataset.split(s)) for s in ("val", "test_id", "test_ood")}}

    def score_split(split: str) -> list[dict]:
        images = dataset.split(split)
        rows = []
        for seed in SEEDS:
            scores = image_scores(scorers[seed], view, images)
            rows += [{"index": i.index, "score": s, "seed": seed} for i, s in zip(images, scores)]
        print(f"{split}: scored {len(images)} images x {len(SEEDS)} seeds", file=sys.stderr)
        return rows

    score_splits(dataset, args.out, MODEL_ID, frozen, extra, score_split)
    print(f"wrote predictions for val, test_id and test_ood (seeds {SEEDS}) to {args.out}")


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.baselines.distilbert", "DistilBERT block classifier, 3 seeds.")
        sub = p.add_subparsers(dest="command", required=True)
        t = sub.add_parser("train", help="train one seed and save its best-epoch checkpoint")
        t.add_argument("--seed", type=_seed_arg, required=True)
        s = sub.add_parser("score", help="score val, then test_id and test_ood, with all three seeds")
        s.add_argument("--out", type=Path, required=True)
        for q in (t, s):
            q.add_argument("--dataset", type=Path, required=True)
            q.add_argument("--ocr", type=Path, required=True)
            q.add_argument("--checkpoints", type=Path, required=True, help="folder holding seed0/, seed1/, seed2/")
            q.add_argument("--device", choices=DEVICES, default="cuda")
            q.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
            q.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        (_train if args.command == "train" else _score)(args)

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
