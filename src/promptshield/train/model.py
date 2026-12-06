"""The lean training model: a spike configuration (or ``siglip_b16``) with input normalisation in front.

Plain words: images reach the model as RGB in [0, 1] (the loader and inference both decode that
way); the backbone sees ``(x - mean) / std`` with the mean and std its weights were pretrained with:
ImageNet's for the spike backbones, 0.5 / 0.5 for SigLIP. ``siglip_b16`` is a training-only
configuration (a pretraining ablation, DECISIONS 2026-12-06): SigLIP-B/16 with the same linear image
head and patch head; the spike's five configurations are unchanged. ``smoke`` is a tiny CPU-only stand-in (one stride-32 conv to the same
25x40 grid) for the CI smoke test; it is never a reported configuration.
"""

import torch
from torch import nn

from promptshield.spike.configs import CONFIGS, SpikeInputError

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SIGLIP_MEAN = SIGLIP_STD = (0.5, 0.5, 0.5)
SMOKE = "smoke"
SIGLIP = "siglip_b16"
TRAIN_CONFIGS = (*CONFIGS, SIGLIP, SMOKE)


class Normalized(nn.Module):
    def __init__(self, inner: nn.Module, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        super().__init__()
        self.inner = inner
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner((x - self.mean) / self.std)


class _SmokeBackbone(nn.Module):
    def __init__(self, c: int = 8):
        super().__init__()
        self.conv = nn.Conv2d(3, c, kernel_size=32, stride=32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from promptshield.models.backbones import check_grid

        return check_grid(torch.relu(self.conv(x)), self.conv.out_channels)


def build_train_model(name: str, *, pretrained: bool, cfg) -> tuple[nn.Module, dict]:
    """(TwoHeadModel with a normalised backbone, info). Unknown names refuse."""
    from promptshield.models.heads import ImageHead, PatchHead, TwoHeadModel
    from promptshield.spike.configs import build_model

    mean, std = IMAGENET_MEAN, IMAGENET_STD
    if name == SIGLIP:
        from promptshield.models.backbones import build_backbone

        backbone, c, binfo = build_backbone(SIGLIP, pretrained=pretrained, cfg=cfg)
        image_head = ImageHead(c)
        model = TwoHeadModel(backbone, image_head, PatchHead(c))
        info = {"backbone": SIGLIP, "image_head": "linear", "backbone_info": binfo,
                "params_image_head": sum(p.numel() for p in image_head.parameters())}
        mean, std = SIGLIP_MEAN, SIGLIP_STD
    elif name == SMOKE:
        backbone = _SmokeBackbone()
        model = TwoHeadModel(backbone, ImageHead(8), PatchHead(8))
        info = {"backbone": SMOKE, "image_head": "linear", "backbone_info": {"source": "smoke test stand-in"}}
    elif name in CONFIGS:
        model, info = build_model(name, pretrained=pretrained, cfg=cfg)
    else:
        raise SpikeInputError(f"unknown config {name!r}; expected one of {list(TRAIN_CONFIGS)}")
    model.backbone = Normalized(model.backbone, mean, std)
    info["input_normalisation"] = {"mean": list(mean), "std": list(std)}
    info["params_total"] = sum(p.numel() for p in model.parameters())
    return model, info
