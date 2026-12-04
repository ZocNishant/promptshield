"""The three backbones at native 1280x800, each giving a (B, C, 25, 40) map at stride 32.

Plain words: our wrappers never resize, crop, tile or pad the page. Every forward pass checks that
the map is exactly 25x40; anything else raises ``BackboneFailure`` with the shape, which the spike
records as a failed configuration (DECISIONS 2026-12-04, 4a). Every BatchNorm2d is frozen.

- ``resnet50``: torchvision, ``IMAGENET1K_V2``, the trunk through ``layer4`` (2048 channels).
- ``deit_s16``: timm ``deit_small_patch16_224`` (ImageNet-1k only) built at img_size (800, 1280),
  so its 14x14 position embeddings are interpolated to 50x80 when the pinned weights load; sdpa is
  required. The 50x80 token map is average-pooled 2x2 to 25x40 (384 channels).
- ``mambavision_t``: ``nvidia/MambaVision-T-1K`` through transformers remote code at the pinned
  revision (needs mamba-ssm, so CUDA). The last stage's map, then the model's own final BatchNorm
  (frozen), as in pretraining (640 channels). Its own window padding is recorded, not changed.
"""

import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from promptshield.models.frozen_bn import freeze_batchnorm
from promptshield.models.geometry import mambavision_window_padding
from promptshield.spike.configs import SpikeConfig, SpikeInputError

GRID = (25, 40)
NATIVE_HW = (800, 1280)
BACKBONES = ("resnet50", "deit_s16", "mambavision_t")


class BackboneFailure(RuntimeError):
    """A backbone can't run as specified at 1280x800 (wrong grid, missing kernel, import error, OOM)."""


def check_grid(feat: torch.Tensor, c: int) -> torch.Tensor:
    if feat.dim() != 4 or feat.shape[1] != c or tuple(feat.shape[2:]) != GRID:
        raise BackboneFailure(f"expected a (B, {c}, 25, 40) map, got shape {tuple(feat.shape)}; "
                              f"spatial {tuple(feat.shape[2:])}. Not adapted (no padding or resizing).")
    return feat


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _ResNetTrunk(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.body = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2,
                                  net.layer3, net.layer4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return check_grid(self.body(x), 2048)


class _DeiTGrid(nn.Module):
    def __init__(self, vit: nn.Module):
        super().__init__()
        self.vit = vit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.vit.forward_features(x)[:, self.vit.num_prefix_tokens:]
        b, n, c = tokens.shape
        gh, gw = self.vit.patch_embed.grid_size
        if n != gh * gw:
            raise BackboneFailure(f"DeiT returned {n} patch tokens for a {gh}x{gw} grid")
        grid = tokens.transpose(1, 2).reshape(b, c, gh, gw)
        return check_grid(nn.functional.avg_pool2d(grid, 2), 384)


class _MambaGrid(nn.Module):
    def __init__(self, hf_model: nn.Module):
        super().__init__()
        self.hf = hf_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, outs = self.hf(x)
        return check_grid(self.hf.model.norm(outs[-1]), 640)


def _resnet50(pretrained: bool) -> tuple[nn.Module, int, dict]:
    from torchvision.models import ResNet50_Weights, resnet50

    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    net = resnet50(weights=weights)
    info: dict = {"source": "torchvision resnet50", "weights": "IMAGENET1K_V2" if pretrained else None}
    if pretrained:
        path = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
        info["weights_sha256"] = _sha256(path)
    model = _ResNetTrunk(net)
    info["frozen_bn"] = freeze_batchnorm(model)
    return model, 2048, info


def _deit_s16(pretrained: bool, cfg: SpikeConfig) -> tuple[nn.Module, int, dict]:
    import timm

    kwargs: dict = {"img_size": NATIVE_HW, "num_classes": 0}
    info: dict = {"source": f"timm deit_small_patch16_224 ({cfg.deit_hf_repo})", "timm": timm.__version__}
    if pretrained:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(cfg.deit_hf_repo, "model.safetensors", revision=cfg.deit_revision)
        kwargs["pretrained_cfg_overlay"] = {"file": path}
        info.update(revision=cfg.deit_revision, weights_sha256=_sha256(Path(path)),
                    pos_embed_interpolated_from=[14, 14])
    vit = timm.create_model("deit_small_patch16_224", pretrained=pretrained, **kwargs)
    fused = [bool(getattr(blk.attn, "fused_attn", False)) for blk in vit.blocks]
    if not all(fused):
        raise BackboneFailure("DeiT attention is not using sdpa (fused_attn is False); set TIMM_FUSED_ATTN")
    gh, gw = vit.patch_embed.grid_size
    info.update(fused_attn=True, tokens=gh * gw, token_grid=[gh, gw])
    return _DeiTGrid(vit), 384, info


def _mambavision_t(cfg: SpikeConfig) -> tuple[nn.Module, int, dict]:
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel

    info: dict = {"source": cfg.mambavision_hf_repo, "revision": cfg.mambavision_revision}
    code = {}
    for name in ("configuration_mambavision.py", "modeling_mambavision.py"):
        code[name] = _sha256(Path(hf_hub_download(cfg.mambavision_hf_repo, name, revision=cfg.mambavision_revision)))
    info["remote_code_sha256"] = code
    config_path = hf_hub_download(cfg.mambavision_hf_repo, "config.json", revision=cfg.mambavision_revision)
    windows = json.loads(Path(config_path).read_text(encoding="utf-8"))["window_size"]
    info["window_sizes"] = windows
    info["internal_window_padding"] = mambavision_window_padding(*NATIVE_HW, windows, transformer_stages=(2, 3))
    try:
        hf = AutoModel.from_pretrained(cfg.mambavision_hf_repo, revision=cfg.mambavision_revision,
                                       trust_remote_code=True)
    except Exception as exc:  # the exact error is the spike's result
        raise BackboneFailure(f"{type(exc).__name__}: {exc}") from exc
    model = _MambaGrid(hf)
    info["frozen_bn"] = freeze_batchnorm(model)
    return model, 640, info


def build_backbone(name: str, *, pretrained: bool, cfg: SpikeConfig) -> tuple[nn.Module, int, dict]:
    """Build one backbone; return (module, out-channels, info). Unknown names refuse."""
    if name == "resnet50":
        return _resnet50(pretrained)
    if name == "deit_s16":
        return _deit_s16(pretrained, cfg)
    if name == "mambavision_t":
        if not pretrained:
            raise SpikeInputError("mambavision_t is only built from the pinned pretrained revision")
        return _mambavision_t(cfg)
    raise SpikeInputError(f"unknown backbone {name!r}; expected one of {BACKBONES}")
