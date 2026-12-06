"""The real Step 4 loss as per-slice sums, for ``spike.update.accumulated_update`` (spec "Labels and loss").

Plain words, per micro-batch slice of whole pairs (twins in rows 2k clean, 2k+1 injected):

- image term: BCE of the image logit against has_injection, summed;
- patch term per image, over cells the mask keeps: with at least one positive cell,
  1/2 mean BCE over positives + 1/2 mean BCE over negatives; otherwise mean BCE over negatives; summed;
- ranking term per pair: max(0, 1 - (injected logit - clean logit)), summed.

The accumulated update divides these by the whole update's image and pair counts and weights them
L = img/I + 1.0 * patch/I + 0.5 * rank/P (lambda and mu fixed in ``spike.update``).
"""

import torch
import torch.nn.functional as F


def patch_term(patch_logit: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-image balanced patch BCE, shape (B,)."""
    bce = F.binary_cross_entropy_with_logits(patch_logit, y, reduction="none")
    pos = (y > 0.5) & mask
    neg = (y <= 0.5) & mask
    n_pos = pos.sum(dim=(1, 2))
    n_neg = neg.sum(dim=(1, 2)).clamp(min=1)
    pos_mean = (bce * pos).sum(dim=(1, 2)) / n_pos.clamp(min=1)
    neg_mean = (bce * neg).sum(dim=(1, 2)) / n_neg
    return torch.where(n_pos > 0, 0.5 * pos_mean + 0.5 * neg_mean, neg_mean)


def loss_sums(img_logit: torch.Tensor, patch_logit: torch.Tensor, batch, sl: slice):
    """(image sum, patch sum, rank sum) over the rows ``sl`` of ``batch`` (a ``spike.update.Batch`` with a mask)."""
    y_img = batch.y_img[sl]
    img = F.binary_cross_entropy_with_logits(img_logit, y_img, reduction="sum")
    patch = patch_term(patch_logit, batch.y_patch[sl], batch.mask[sl]).sum()
    rank = torch.clamp(1 - (img_logit[1::2] - img_logit[0::2]), min=0).sum()
    return img, patch, rank
