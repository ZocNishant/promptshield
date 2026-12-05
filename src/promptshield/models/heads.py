"""The two heads on a stride-32 map, and the model that runs them in fp32 (spec "Model").

Plain words: the image head pools the (B, C, 25, 40) map by global average and global max,
concatenates them (2C) and maps that to one logit. Three image heads exist: linear (Step 4), and
the MLP and KAN heads Step 5 compares, both [2C -> 64 -> 1] (DECISIONS 2026-12-04, 4a). The patch
head is a 1x1 conv to a (B, 25, 40) logit grid. Both heads run outside autocast, in fp32.
"""

import torch
from torch import nn

from promptshield.models.frozen_bn import FrozenStatsBatchNorm2d
from promptshield.models.kan import KAN


def _pool(feat: torch.Tensor) -> torch.Tensor:
    return torch.cat([feat.mean(dim=(2, 3)), feat.amax(dim=(2, 3))], dim=1)


class ImageHead(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.fc = nn.Linear(2 * c, 1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.fc(_pool(feat)).squeeze(1)


class MLPHead(nn.Module):
    def __init__(self, c: int, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * c, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.mlp(_pool(feat)).squeeze(1)


class KANHead(nn.Module):
    def __init__(self, c: int, hidden: int = 64):
        super().__init__()
        self.kan = KAN([2 * c, hidden, 1])

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.kan(_pool(feat)).squeeze(1)


class PatchHead(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv = nn.Conv2d(c, 1, kernel_size=1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.conv(feat).squeeze(1)


class TwoHeadModel(nn.Module):
    """The backbone runs under the caller's autocast; both heads run with autocast off on an fp32
    copy of the map, so the image logit and the patch logits are always fp32."""

    def __init__(self, backbone: nn.Module, image_head: nn.Module, patch_head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.image_head = image_head
        self.patch_head = patch_head

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)
        with torch.autocast(device_type=feat.device.type, enabled=False):
            feat = feat.float()
            return self.image_head(feat), self.patch_head(feat)


NORM_TYPES = (FrozenStatsBatchNorm2d, nn.modules.batchnorm._NormBase, nn.LayerNorm, nn.GroupNorm)


def no_decay_names(model: nn.Module) -> set[str]:
    """Parameter names that get no weight decay: every bias, every parameter of a norm layer (frozen
    BN, BatchNorm, LayerNorm including timm's LayerNorm2d, GroupNorm), and the names a submodule lists
    in its timm-style ``no_weight_decay()`` (DeiT: ``pos_embed``, ``cls_token``), and every parameter
    flagged ``_no_weight_decay`` (MambaVision's ``A_log`` and ``D``; DECISIONS 2026-12-04, Codex P2)."""
    names = {n for n, p in model.named_parameters()
             if n.split(".")[-1] == "bias" or getattr(p, "_no_weight_decay", False)}
    for prefix, module in model.named_modules():
        dot = f"{prefix}." if prefix else ""
        if isinstance(module, NORM_TYPES):
            names |= {dot + n for n, _ in module.named_parameters(recurse=False)}
        hook = getattr(module, "no_weight_decay", None)
        if callable(hook):
            names |= {dot + n for n in hook()}
    return names


def param_groups(model: TwoHeadModel, lr_backbone: float = 1e-4, lr_head: float = 1e-3,
                 wd: float = 0.05) -> list[dict]:
    """AdamW groups: learning rate 1e-4 for the backbone and 1e-3 for the heads; weight decay 0.05
    except none on the ``no_decay_names`` (spec Training recipe, amended 2026-12-04 in 4a)."""
    skip = no_decay_names(model)
    groups: dict[tuple[bool, bool], list] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        head = name.startswith(("image_head.", "patch_head."))
        groups.setdefault((head, name not in skip), []).append(p)
    return [{"params": ps, "lr": lr_head if head else lr_backbone, "weight_decay": wd if decay else 0.0}
            for (head, decay), ps in sorted(groups.items())]
