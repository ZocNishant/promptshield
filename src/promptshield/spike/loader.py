"""The spike's data side: v1 train pairs, a cost proxy for the spec's augmentation, throughput.

Plain words: the loader reads both twins of a pair as 1280x800 PNGs from local disk, applies one
shared set of augmentation parameters to both (spec "Augmentation": shift 0-31 px with edge
padding, JPEG 60-95 at p 0.5, brightness/contrast +-10% at p 0.5, blur sigma 0.3-0.7 at p 0.2),
and yields updates of 8 pairs. It measures throughput only: 4e builds and tests the real
augmentation (seeding by (seed, epoch, pair_id), shifted boxes and patch labels). Here blur runs on
the 8-bit image before the brightness/contrast step, a cost-neutral reordering.
"""

import io
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from promptshield.spike.configs import SpikeInputError

W, H = 1280, 800
PAIRS_PER_UPDATE = 8


@dataclass(frozen=True)
class AugParams:
    dx: int
    dy: int
    jpeg_quality: int | None
    contrast: float | None
    brightness: float | None
    blur_sigma: float | None


def train_pairs(dataset_root: Path) -> list[tuple[Path, Path, int]]:
    """(clean image, injected image, pair_id) for every train pair, in pair-id order, from the
    manifest. A train pair without exactly one clean and one injected image refuses."""
    path = Path(dataset_root) / "manifest.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise SpikeInputError(f"{path}: cannot read the dataset manifest: {exc}") from None
    twins: dict[int, dict[bool, list[Path]]] = {}
    for line in lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("split") != "train":
            continue
        twins.setdefault(rec["pair_id"], {False: [], True: []})[bool(rec["has_injection"])].append(
            Path(dataset_root) / rec["image"])
    out = []
    for pid in sorted(twins):
        clean, injected = twins[pid][False], twins[pid][True]
        if len(clean) != 1 or len(injected) != 1:
            raise SpikeInputError(f"{path}: train pair {pid} has {len(clean)} clean and {len(injected)} injected "
                                  "images, expected one of each")
        out.append((clean[0], injected[0], pid))
    if not out:
        raise SpikeInputError(f"{path}: no train pairs")
    return out


def decode(path: Path) -> np.ndarray:
    """An (800, 1280, 3) uint8 array; any other size refuses (never resized)."""
    with Image.open(path) as im:
        if im.size != (W, H):
            raise SpikeInputError(f"{path}: {im.size[0]}x{im.size[1]}, expected 1280x800")
        return np.asarray(im.convert("RGB"))


def sample_aug_params(rng: np.random.Generator) -> AugParams:
    dx, dy = (int(v) for v in rng.integers(0, 32, size=2))
    quality = int(rng.integers(60, 96)) if rng.random() < 0.5 else None
    contrast = brightness = None
    if rng.random() < 0.5:
        contrast, brightness = float(rng.uniform(0.9, 1.1)), float(rng.uniform(-0.1, 0.1))
    sigma = float(rng.uniform(0.3, 0.7)) if rng.random() < 0.2 else None
    return AugParams(dx, dy, quality, contrast, brightness, sigma)


def augment(img: np.ndarray, p: AugParams) -> np.ndarray:
    """One image through the proxy pipeline; returns (3, 800, 1280) float32 in [0, 1]."""
    shifted = np.pad(img, ((p.dy, 0), (p.dx, 0), (0, 0)), mode="edge")[:H, :W]
    pil = Image.fromarray(np.ascontiguousarray(shifted))
    if p.jpeg_quality is not None:
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=p.jpeg_quality)
        buf.seek(0)
        pil = Image.open(buf).convert("RGB")
    if p.blur_sigma is not None:
        pil = pil.filter(ImageFilter.GaussianBlur(radius=p.blur_sigma))
    x = np.asarray(pil, dtype=np.float32) / 255.0
    if p.contrast is not None:
        x = np.clip((x - 0.5) * p.contrast + 0.5 + p.brightness, 0.0, 1.0)
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)


def pair_sample(pair: tuple[Path, Path, int], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Both twins, augmented with one shared parameter draw."""
    params = sample_aug_params(rng)
    return augment(decode(pair[0]), params), augment(decode(pair[1]), params)


def _loader(pairs, num_workers: int, seed: int, pairs_per_update: int):
    import torch
    from torch.utils.data import DataLoader, Dataset

    class PairDataset(Dataset):
        def __len__(self):
            return len(pairs)

        def __getitem__(self, i):
            clean, injected = pair_sample(pairs[i], np.random.default_rng([seed, i]))
            return torch.from_numpy(np.stack([clean, injected]))

    def collate(items):
        return torch.cat(items)  # (2 * pairs, 3, H, W), twins adjacent

    g = torch.Generator().manual_seed(seed)
    return DataLoader(PairDataset(), batch_size=pairs_per_update, shuffle=True, generator=g, collate_fn=collate,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available(), drop_last=True,
                      persistent_workers=num_workers > 0)


def _cycle(loader) -> Iterator:
    while True:
        yield from loader


def loader_throughput(pairs, num_workers: int, n_updates: int, seed: int = 0, warmup: int = 2,
                      pairs_per_update: int = PAIRS_PER_UPDATE) -> dict:
    """Images per second the loader delivers (decode + augmentation + collation), after ``warmup``
    batches so worker start-up is excluded."""
    it = _cycle(_loader(pairs, num_workers, seed, pairs_per_update))
    for _ in range(warmup):
        next(it)
    t0 = time.perf_counter()
    n = sum(next(it).shape[0] for _ in range(n_updates))
    elapsed = time.perf_counter() - t0
    return {"images_per_s": n / elapsed, "num_workers": num_workers, "n_images": n, "warmup_batches": warmup,
            "pairs_per_update": pairs_per_update}


def real_update_batches(pairs, num_workers: int, seed: int, device: str,
                        pairs_per_update: int = PAIRS_PER_UPDATE) -> Iterator:
    """Endless updates of real augmented v1 pairs, moved to ``device``, with random patch labels."""
    import torch

    from promptshield.spike.update import Batch

    g = torch.Generator().manual_seed(seed)
    y_img = torch.tensor([0.0, 1.0] * pairs_per_update, device=device)
    for x in _cycle(_loader(pairs, num_workers, seed, pairs_per_update)):
        y_patch = (torch.rand((x.shape[0], 25, 40), generator=g) < 0.02).float()
        y_patch[0::2] = 0.0
        yield Batch(x.to(device, non_blocking=True), y_img, y_patch.to(device))
