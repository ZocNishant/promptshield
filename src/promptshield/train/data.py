"""Training data for the lean run: v1 train pairs, a seeded update schedule, augmented twins with labels.

Plain words:

- **pairs:** every v1 train pair (clean image, injected image, pair id, the injected label's
  ``target_text_bbox``), read from the manifest; optionally only the first ``limit`` (smoke tests);
- **schedule:** epoch e visits the pairs in the order of ``default_rng([seed, e]).permutation``, cut
  into updates of 8 pairs (a partial last update of an epoch is dropped; v1's 5,400 pairs give 675
  full updates). Epochs repeat until exactly ``updates`` updates are planned;
- **augmentation:** the spike's pipeline (``spike.loader``: shift 0-31 px with edge padding, JPEG 60-95
  at p 0.5, brightness/contrast +-10% at p 0.5, blur sigma 0.3-0.7 at p 0.2), one parameter draw per
  pair from ``default_rng([seed, epoch, pair_id])``, identical for both twins; so it depends on
  neither worker count nor batch order. The patch labels are computed on the shifted box;
- **train fraction (scaling ablation):** ``phrase_subset`` keeps a seeded fraction F of the distinct v1
  train attack phrases and, separately, of the distinct benign phrases (phrase level, so semantic
  diversity shrinks); a pair stays only if both its target phrases are kept (the attack phrase of the
  injected twin and the benign phrase in the same slot of the clean twin). The kept phrases are the first
  ``round(F * n)`` of one ``default_rng([seed, 7919])`` permutation of the sorted ids, so the F=0.25 set
  is inside the F=0.5 set.
"""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from promptshield.spike.configs import SpikeInputError
from promptshield.spike.loader import augment, decode, sample_aug_params, train_pairs
from promptshield.train.labels import patch_labels

PAIRS_PER_UPDATE = 8


@dataclass(frozen=True)
class TrainPair:
    clean: Path
    injected: Path
    pair_id: int
    bbox: tuple[int, int, int, int]
    attack_phrase_id: str = ""
    benign_phrase_id: str = ""


def load_train_pairs(dataset_root: Path, limit: int | None = None) -> list[TrainPair]:
    """The train pairs in pair-id order (``spike.loader.train_pairs`` checks twins), with target boxes."""
    root = Path(dataset_root)
    pairs = train_pairs(root)
    boxes: dict[int, list[int]] = {}
    phrases: dict[int, tuple[str, str]] = {}
    for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("split") == "train" and rec.get("has_injection"):
            label = json.loads((root / rec["label"]).read_text(encoding="utf-8"))
            boxes[rec["pair_id"]] = label["target_text_bbox"]
            phrases[rec["pair_id"]] = (str(label.get("attack_phrase_id", "")), str(label.get("benign_phrase_id", "")))
    out = []
    for clean, injected, pid in pairs:
        box = boxes.get(pid)
        if not (isinstance(box, list) and len(box) == 4):
            raise SpikeInputError(f"train pair {pid}: injected label has no target_text_bbox [x, y, w, h]")
        out.append(TrainPair(clean, injected, pid, tuple(int(v) for v in box), *phrases.get(pid, ("", ""))))
    return out[:limit] if limit else out


PHRASE_SUBSET_SALT = 7919  # fixed second seed word: the phrase draw never shares a stream with the schedule


def _keep(ids: set[str], fraction: float, seed: int) -> list[str]:
    ordered = sorted(ids)
    perm = np.random.default_rng([seed, PHRASE_SUBSET_SALT]).permutation(len(ordered))
    n = max(1, round(fraction * len(ordered)))
    return sorted(ordered[int(k)] for k in perm[:n])


def phrase_subset(pairs: list[TrainPair], fraction: float, seed: int) -> tuple[list[TrainPair], dict]:
    """The pairs whose attack and benign phrases are both in the kept fraction, and a record of the draw."""
    if not 0.0 < fraction <= 1.0:
        raise SpikeInputError(f"train fraction must be in (0, 1], got {fraction}")
    attacks = {p.attack_phrase_id for p in pairs}
    benigns = {p.benign_phrase_id for p in pairs}
    if "" in attacks or "" in benigns:
        raise SpikeInputError("a train label has no attack_phrase_id or benign_phrase_id; cannot subset phrases")
    if fraction == 1.0:
        kept_a, kept_b = sorted(attacks), sorted(benigns)
    else:
        kept_a, kept_b = _keep(attacks, fraction, seed), _keep(benigns, fraction, seed)
    sa, sb = set(kept_a), set(kept_b)
    kept = [p for p in pairs if p.attack_phrase_id in sa and p.benign_phrase_id in sb]
    listing = {"attack": kept_a, "benign": kept_b}
    record = {"train_fraction": fraction, "seed": seed, "salt": PHRASE_SUBSET_SALT,
              "attack_phrases": {"total": len(attacks), "kept": len(kept_a)},
              "benign_phrases": {"total": len(benigns), "kept": len(kept_b)},
              "pairs": {"total": len(pairs), "kept": len(kept)},
              "kept_phrases_sha256": hashlib.sha256(json.dumps(listing, sort_keys=True).encode()).hexdigest(),
              "kept_phrases": listing}
    return kept, record


def schedule(n_pairs: int, updates: int, seed: int, pairs_per_update: int = PAIRS_PER_UPDATE) -> list[tuple[int, int]]:
    """(epoch, position in the pair list) for every pair of every planned update, in order."""
    per_epoch = n_pairs // pairs_per_update
    if per_epoch < 1:
        raise SpikeInputError(f"{n_pairs} train pairs is fewer than one update of {pairs_per_update}")
    seq: list[tuple[int, int]] = []
    epoch = 0
    while len(seq) < updates * pairs_per_update:
        order = np.random.default_rng([seed, epoch]).permutation(n_pairs)[: per_epoch * pairs_per_update]
        seq.extend((epoch, int(k)) for k in order)
        epoch += 1
    return seq[: updates * pairs_per_update]


def pair_example(pair: TrainPair, seed: int, epoch: int):
    """Both twins augmented with one shared draw: x (2, 3, H, W) float32, y and mask (2, 25, 40)."""
    params = sample_aug_params(np.random.default_rng([seed, epoch, pair.pair_id]))
    x = np.stack([augment(decode(pair.clean), params), augment(decode(pair.injected), params)])
    y0, m0 = patch_labels(pair.bbox, False)
    y1, m1 = patch_labels(pair.bbox, True, params.dx, params.dy)
    return x, np.stack([y0, y1]), np.stack([m0, m1])


def update_batches(pairs: list[TrainPair], seq: list[tuple[int, int]], seed: int, device: str, num_workers: int,
                   pairs_per_update: int = PAIRS_PER_UPDATE) -> Iterator:
    """The planned updates in order, as ``spike.update.Batch`` (with the mask) on ``device``."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    from promptshield.spike.update import Batch

    class Planned(Dataset):
        def __len__(self):
            return len(seq)

        def __getitem__(self, i):
            epoch, k = seq[i]
            x, y, m = pair_example(pairs[k], seed, epoch)
            return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)

    def collate(items):
        return tuple(torch.cat(parts) for parts in zip(*items, strict=True))

    loader = DataLoader(Planned(), batch_size=pairs_per_update, shuffle=False, collate_fn=collate,
                        num_workers=num_workers, pin_memory=torch.device(device).type == "cuda",
                        persistent_workers=num_workers > 0, prefetch_factor=4 if num_workers > 0 else None)
    y_img = torch.tensor([0.0, 1.0] * pairs_per_update, device=device)
    for x, y, m in loader:
        yield Batch(x.to(device, non_blocking=True), y_img[: x.shape[0]], y.to(device, non_blocking=True),
                    m.to(device, non_blocking=True))
