"""One complete accumulated AdamW update, the micro-batch choice, and the timings (spec 4a).

Plain words: an update is 8 pairs = 16 images (twins in rows 2k, 2k+1). It may be split into
micro-batches of whole pairs; each micro-batch's loss is its *sum* of per-example terms divided by
the whole update's I images and P pairs, so the accumulated gradient equals the unsplit one.
Before the step, the update loss and the global gradient norm must be finite (else
``FloatingPointError``, gradients dropped, no step); then gradients are clipped once (global norm
1.0) after the last micro-batch, and AdamW steps.

**Scope of the accumulation equivalence (Codex P3, 2026-12-05; for 4e and Step 5):** the split update
equals the unsplit one exactly, up to float order, for a deterministic forward pass, as the tests check.
With stochastic layers in train mode it holds **in expectation, not sample for sample**: MambaVision-T's
pinned constructor uses stochastic depth (drop-path rate 0.2), and splitting an update draws its random
masks per micro-batch, in a different order. The loss weighting is still right; identical masks would
need fixed masks or drop-path off. ResNet-50 and DeiT-S (no drop-path in their pinned configs) are
unaffected.

The micro-batch is sized by ``choose_micro_pairs`` on **disposable state**: each candidate runs on a
fresh optimizer, and the model's weights are restored afterwards, so the run's own weights and
optimizer never see the probe.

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
    mask: torch.Tensor | None = None  # (I, 25, 40) bool, True = cell counts (the real loss; None in the spike)


# loss_sum(img_logit, patch_logit, batch, rows) -> (image sum, patch sum, rank sum) over the rows' slice
LossSum = Callable[[torch.Tensor, torch.Tensor, Batch, slice], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


def _proxy(img_logit, patch_logit, batch: Batch, sl: slice):
    return proxy_loss_sum(img_logit, patch_logit, batch.y_img[sl], batch.y_patch[sl])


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
                       device: str, amp_dtype: torch.dtype | None = torch.bfloat16,
                       loss_sum: LossSum | None = None) -> float:
    """One complete update; returns the update loss L (float). FloatingPointError, with no step taken,
    if the loss or the global gradient norm is not finite. ``loss_sum`` (default: the spike's proxy)
    gives the three per-slice sums; the lean training run passes the real loss (``train.loss``)."""
    loss_sum = loss_sum or _proxy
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
        img_sum, patch_sum, rank_sum = loss_sum(img, patch, batch, sl)
        loss = img_sum / n_images + LAMBDA_PATCH * patch_sum / n_images + MU_RANK * rank_sum / n_pairs
        if not torch.isfinite(loss.detach()):
            opt.zero_grad(set_to_none=True)
            raise FloatingPointError(f"non-finite update loss {float(loss.detach())}; no optimizer step")
        loss.backward()
        total += float(loss.detach())
    norm = _clip([p for p in model.parameters() if p.grad is not None], CLIP_NORM)
    if not torch.isfinite(torch.as_tensor(norm)):
        opt.zero_grad(set_to_none=True)
        raise FloatingPointError(f"non-finite global gradient norm {float(norm)} (loss {total}); no optimizer step")
    opt.step()
    opt.zero_grad(set_to_none=True)
    return total


def _free(device: str) -> None:
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def _rng_state(device: str) -> tuple:
    """The CPU RNG state and, on CUDA, the RNG state of ``device`` (the one the run draws from)."""
    cuda = torch.device(device).type == "cuda"
    return torch.get_rng_state(), torch.cuda.get_rng_state(device) if cuda else None


def _set_rng_state(state: tuple, device: str) -> None:
    cpu, cuda = state
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda, device)


def choose_micro_pairs(model: nn.Module, make_opt: Callable[[nn.Module], torch.optim.Optimizer], batch: Batch,
                       candidates: Sequence[int], device: str, amp_dtype: torch.dtype | None = torch.bfloat16,
                       loss_sum: LossSum | None = None) -> int:
    """The largest candidate whose complete update (optimizer state included) fits. Each candidate
    runs on a fresh optimizer from ``make_opt``, discarded after. After every candidate, whether it fit,
    ran out of memory part-way or raised, the probe restores (Codex P2 and re-check P2): the model's
    weights and buffers from a CPU snapshot, the CPU RNG state and ``device``'s CUDA RNG state (stochastic
    depth and dropout draw from them), and every module's train/eval mode (``accumulated_update``
    switches to train). So the probe leaves no trace in the run's state, and the first scheduled update
    for a seed is the same whichever candidates were tried."""
    snapshot = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    rng = _rng_state(device)
    modes = {name: m.training for name, m in model.named_modules()}
    try:
        for micro in candidates:
            opt = make_opt(model)
            try:
                kw = {"loss_sum": loss_sum} if loss_sum is not None else {}  # the spike's call stays unchanged
                accumulated_update(model, opt, batch, micro, device, amp_dtype=amp_dtype, **kw)
                return micro
            except torch.cuda.OutOfMemoryError:
                pass
            finally:
                opt.zero_grad(set_to_none=True)
                model.zero_grad(set_to_none=True)
                del opt
                model.load_state_dict(snapshot)
                _set_rng_state(rng, device)
                for name, m in model.named_modules():
                    m.training = modes[name]
                _free(device)
    finally:
        del snapshot
    raise BackboneFailure(f"OOM at 1 pair: no micro-batch in {list(candidates)} fits at 1280x800")


def _sync(device: str) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def time_updates(model: nn.Module, opt: torch.optim.Optimizer, make_batch: Callable[[int], Batch], micro: int,
                 warmup: int, timed: int, device: str, amp_dtype: torch.dtype | None = torch.bfloat16) -> dict:
    """``warmup`` untimed updates, then ``timed`` timed ones (each between two syncs, so fetching the
    batch is inside the time). Peak memory is reset after warm-up, with the optimizer state allocated."""
    cuda = torch.device(device).type == "cuda"
    for i in range(warmup):
        accumulated_update(model, opt, make_batch(i), micro, device, amp_dtype=amp_dtype)
    _sync(device)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    times, losses = [], []
    for i in range(timed):
        t0 = time.perf_counter()
        losses.append(accumulated_update(model, opt, make_batch(warmup + i), micro, device, amp_dtype=amp_dtype))
        _sync(device)
        times.append(time.perf_counter() - t0)
    return {"warmup": warmup, "timed": timed, "mean_s": sum(times) / len(times), "max_s": max(times),
            "times_s": times, "losses": losses,
            "peak_alloc_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None}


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
