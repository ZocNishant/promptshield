"""One complete accumulated AdamW update, the micro-batch choice, and the timings (spec 4a).

Plain words: an update is 8 pairs = 16 images (twins in rows 2k, 2k+1). It may be split into
micro-batches of whole pairs; each micro-batch's loss is its *sum* of per-example terms divided by
the whole update's I images and P pairs, so the accumulated gradient equals the unsplit one.
Gradients are clipped once (global norm 1.0) after the last micro-batch, then AdamW steps.

The loss is a cost proxy with the real shapes (image BCE + patch BCE + 0.5 * pair margin ranking,
lambda = 1, mu = 0.5); 4e builds the real loss with the ignore mask and the balanced patch term.
"""

import gc
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from promptshield.models.backbones import GRID, NATIVE_HW, BackboneFailure

LAMBDA_PATCH = 1.0
MU_RANK = 0.5
CLIP_NORM = 1.0
_clip = torch.nn.utils.clip_grad_norm_  # a module global, so tests can count the calls


@dataclass
class Batch:
    x: torch.Tensor  # (I, 3, H, W); twins in rows 2k (clean) and 2k+1 (injected)
    y_img: torch.Tensor  # (I,) float, 1 for the injected twin
    y_patch: torch.Tensor  # (I, 25, 40) float; all 0 on clean images


def synthetic_update_batch(pairs: int = 8, seed: int = 0, device: str = "cuda",
                           hw: tuple[int, int] = NATIVE_HW) -> Batch:
    """Seeded random pixels and labels in the real shapes (plan Decision 8)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand((2 * pairs, 3, *hw), generator=g)
    y_img = torch.tensor([0.0, 1.0] * pairs)
    y_patch = (torch.rand((2 * pairs, *GRID), generator=g) < 0.02).float()
    y_patch[0::2] = 0.0
    return Batch(x.to(device), y_img.to(device), y_patch.to(device))


def proxy_loss_sum(img_logit: torch.Tensor, patch_logit: torch.Tensor, y_img: torch.Tensor,
                   y_patch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sums over the slice: image BCE, per-image mean patch BCE, and the per-pair margin-1 hinge."""
    img = F.binary_cross_entropy_with_logits(img_logit, y_img, reduction="sum")
    patch = F.binary_cross_entropy_with_logits(patch_logit, y_patch, reduction="none").mean(dim=(1, 2)).sum()
    rank = torch.clamp(1 - (img_logit[1::2] - img_logit[0::2]), min=0).sum()
    return img, patch, rank


def split_pairs(n_pairs: int, micro: int | Sequence[int]) -> list[int]:
    """Micro-batch sizes in pairs: chunks of ``micro`` (the last may be smaller), or an explicit list."""
    if isinstance(micro, int):
        if micro < 1:
            raise ValueError("micro-batch must be >= 1 pair")
        return [min(micro, n_pairs - i) for i in range(0, n_pairs, micro)]
    if sum(micro) != n_pairs or any(m < 1 for m in micro):
        raise ValueError(f"micro-batch sizes {list(micro)} don't cover {n_pairs} pairs")
    return list(micro)


def accumulated_update(model: nn.Module, opt: torch.optim.Optimizer, batch: Batch, micro: int | Sequence[int],
                       device: str, amp_dtype: torch.dtype | None = torch.bfloat16) -> float:
    """One complete update; returns the update loss L (float)."""
    model.train()
    n_images = batch.x.shape[0]
    n_pairs = n_images // 2
    total = 0.0
    start = 0
    for size in split_pairs(n_pairs, micro):
        sl = slice(2 * start, 2 * (start + size))
        start += size
        with torch.autocast(device_type=torch.device(device).type, dtype=amp_dtype or torch.bfloat16,
                            enabled=amp_dtype is not None):
            img, patch = model(batch.x[sl])
        img_sum, patch_sum, rank_sum = proxy_loss_sum(img, patch, batch.y_img[sl], batch.y_patch[sl])
        loss = img_sum / n_images + LAMBDA_PATCH * patch_sum / n_images + MU_RANK * rank_sum / n_pairs
        loss.backward()
        total += float(loss.detach())
    _clip([p for p in model.parameters() if p.grad is not None], CLIP_NORM)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return total


def _free(opt: torch.optim.Optimizer, device: str) -> None:
    opt.zero_grad(set_to_none=True)
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def choose_micro_pairs(model: nn.Module, opt: torch.optim.Optimizer, batch: Batch, candidates: Sequence[int],
                       device: str, amp_dtype: torch.dtype | None = torch.bfloat16) -> int:
    """The largest candidate whose complete update fits; this update also allocates AdamW's state."""
    for micro in candidates:
        try:
            accumulated_update(model, opt, batch, micro, device, amp_dtype=amp_dtype)
            return micro
        except torch.cuda.OutOfMemoryError:
            _free(opt, device)
    raise BackboneFailure(f"OOM at 1 pair: no micro-batch in {list(candidates)} fits at 1280x800")


def _sync(device: str) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def time_updates(model: nn.Module, opt: torch.optim.Optimizer, make_batch: Callable[[int], Batch], micro: int,
                 warmup: int, timed: int, device: str, amp_dtype: torch.dtype | None = torch.bfloat16) -> dict:
    """``warmup`` untimed updates, then ``timed`` timed ones (each between two syncs, so fetching the
    batch is inside the time). Peak memory is reset after warm-up, with the optimizer state allocated."""
    cuda = torch.device(device).type == "cuda"
    for i in range(warmup):
        accumulated_update(model, opt, make_batch(i), micro, device, amp_dtype=amp_dtype)
    _sync(device)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    for i in range(timed):
        t0 = time.perf_counter()
        losses.append(accumulated_update(model, opt, make_batch(warmup + i), micro, device, amp_dtype=amp_dtype))
        _sync(device)
        times.append(time.perf_counter() - t0)
    return {"warmup": warmup, "timed": timed, "mean_s": sum(times) / len(times), "max_s": max(times),
            "times_s": times, "losses": losses,
            "peak_alloc_bytes": torch.cuda.max_memory_allocated() if cuda else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else None}


def time_inference(model: nn.Module, batch: Batch, warmup: int, timed: int, device: str,
                   amp_dtype: torch.dtype | None = torch.bfloat16) -> dict:
    """Forward-only images per second under autocast and no_grad, on one batch."""
    model.eval()
    try:
        with torch.no_grad(), torch.autocast(device_type=torch.device(device).type,
                                             dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            for _ in range(warmup):
                model(batch.x)
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(timed):
                model(batch.x)
            _sync(device)
            elapsed = time.perf_counter() - t0
    finally:
        model.train()
    n = batch.x.shape[0]
    return {"images_per_s": n * timed / elapsed, "batch_images": n, "warmup": warmup, "timed": timed}
