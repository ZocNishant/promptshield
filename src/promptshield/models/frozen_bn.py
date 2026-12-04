"""Frozen-statistics BatchNorm (spec "Model -> Normalisation").

Plain words: every BatchNorm2d is replaced by a layer that always normalises with the pretrained
running mean and variance, in train and eval mode alike, and never updates them. Its scale (gamma)
and shift (beta) stay trainable. So no image's features depend on the other images in its batch,
and gradient accumulation over micro-batches is exact.
"""

import torch
from torch import nn


class FrozenStatsBatchNorm2d(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    @classmethod
    def from_bn(cls, bn: nn.BatchNorm2d) -> "FrozenStatsBatchNorm2d":
        """Plain words: copy a BatchNorm2d's stats, eps, gamma and beta into a frozen layer."""
        if not bn.affine or not bn.track_running_stats or bn.running_mean is None:
            raise ValueError("FrozenStatsBatchNorm2d needs an affine BatchNorm2d with running statistics")
        new = cls(bn.num_features, bn.eps)
        with torch.no_grad():
            new.weight.copy_(bn.weight)
            new.bias.copy_(bn.bias)
            new.running_mean.copy_(bn.running_mean)
            new.running_var.copy_(bn.running_var)
        return new.to(device=bn.weight.device, dtype=bn.weight.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.weight * (self.running_var + self.eps).rsqrt()
        shift = self.bias - self.running_mean * scale
        return x * scale.view(1, -1, 1, 1).to(x.dtype) + shift.view(1, -1, 1, 1).to(x.dtype)

    def extra_repr(self) -> str:
        return f"{self.num_features}, eps={self.eps}"


def freeze_batchnorm(module: nn.Module) -> int:
    """Replace every ``nn.BatchNorm2d`` inside ``module`` in place; return how many were replaced."""
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, FrozenStatsBatchNorm2d.from_bn(child))
            count += 1
        else:
            count += freeze_batchnorm(child)
    return count
