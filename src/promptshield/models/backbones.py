"""The backbones at native 1280x800, each giving a (B, C, 25, 40) map at stride 32.

Plain words: our wrappers never resize, crop, tile or pad the page. Every forward pass checks that
the map is exactly 25x40; anything else raises ``BackboneFailure`` with the shape, which the spike
records as a failed configuration (DECISIONS 2026-12-04, 4a). Every BatchNorm2d is frozen.

- ``resnet50``: torchvision, ``IMAGENET1K_V2``, the trunk through ``layer4`` (2048 channels).
- ``deit_s16``: timm ``deit_small_patch16_224`` (ImageNet-1k only) built at img_size (800, 1280),
  so its 14x14 position embeddings are interpolated to 50x80 when the pinned weights load; sdpa is
  required. The 50x80 token map is average-pooled 2x2 to 25x40 (384 channels).
- ``siglip_b16`` (lean training only, not a spike configuration): timm ``vit_base_patch16_siglip_384``
  with the SigLIP WebLI image-text weights (Zhai et al., 2023; via timm) at the pinned revision, built
  at img_size (800, 1280) so the 24x24 position embeddings are interpolated to 50x80; sdpa required.
  ``global_pool=""`` drops the unused attention-pool head (its checkpoint keys are skipped). Same
  2x2 average pool to 25x40 (768 channels). It expects inputs normalised with mean = std = 0.5.
- ``mambavision_t``: ``nvidia/MambaVision-T-1K``'s remote code and weights at the pinned revision
  (needs mamba-ssm, so CUDA), built by ``load_mambavision`` with a strict state-dict load. The last
  stage's map, then the model's own final BatchNorm (frozen), as in pretraining (640 channels). Its
  own window padding is recorded, not changed.
"""

import hashlib
import inspect
import json
from pathlib import Path

import torch
from torch import nn

from promptshield.models.frozen_bn import freeze_batchnorm
from promptshield.models.geometry import mambavision_window_padding
from promptshield.spike.configs import SpikeConfig, SpikeInputError

GRID = (25, 40)
NATIVE_HW = (800, 1280)
BACKBONES = ("resnet50", "deit_s16", "mambavision_t", "siglip_b16")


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
    """A timm ViT's patch tokens as a grid, average-pooled 2x2 to 25x40 (DeiT-S and SigLIP-B)."""

    def __init__(self, vit: nn.Module):
        super().__init__()
        self.vit = vit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.vit.forward_features(x)[:, self.vit.num_prefix_tokens:]
        b, n, c = tokens.shape
        gh, gw = self.vit.patch_embed.grid_size
        if n != gh * gw:
            raise BackboneFailure(f"ViT returned {n} patch tokens for a {gh}x{gw} grid")
        grid = tokens.transpose(1, 2).reshape(b, c, gh, gw)
        return check_grid(nn.functional.avg_pool2d(grid, 2), self.vit.embed_dim)


class _MambaGrid(nn.Module):
    def __init__(self, mv: nn.Module):
        super().__init__()
        self.mv = mv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, outs = self.mv.forward_features(x)
        return check_grid(self.mv.norm(outs[-1]), 640)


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


def _siglip_b16(pretrained: bool, cfg: SpikeConfig) -> tuple[nn.Module, int, dict]:
    import timm

    kwargs: dict = {"img_size": NATIVE_HW, "num_classes": 0, "global_pool": ""}
    info: dict = {"source": f"timm vit_base_patch16_siglip_384 ({cfg.siglip_hf_repo})", "timm": timm.__version__,
                  "pretraining": "SigLIP image-text (WebLI)", "attn_pool": "dropped (global_pool='')"}
    if pretrained:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(cfg.siglip_hf_repo, "model.safetensors", revision=cfg.siglip_revision)
        kwargs["pretrained_cfg_overlay"] = {"file": path}
        info.update(revision=cfg.siglip_revision, weights_sha256=_sha256(Path(path)),
                    pos_embed_interpolated_from=[24, 24])
    vit = timm.create_model("vit_base_patch16_siglip_384", pretrained=pretrained, **kwargs)
    if vit.num_prefix_tokens != 0 or vit.embed_dim != 768:
        raise BackboneFailure(f"SigLIP-B/16 expected 0 prefix tokens and width 768, got "
                              f"{vit.num_prefix_tokens} and {vit.embed_dim}")
    if not all(bool(getattr(blk.attn, "fused_attn", False)) for blk in vit.blocks):
        raise BackboneFailure("SigLIP attention is not using sdpa (fused_attn is False); set TIMM_FUSED_ATTN")
    gh, gw = vit.patch_embed.grid_size
    info.update(fused_attn=True, tokens=gh * gw, token_grid=[gh, gw],
                input_mean=list(vit.pretrained_cfg["mean"]), input_std=list(vit.pretrained_cfg["std"]))
    return _DeiTGrid(vit), 768, info


def check_state_dict_keys(model_keys: set[str], checkpoint_keys: set[str]) -> None:
    """Strict load: refuse (BackboneFailure) unless the checkpoint has exactly the model's keys."""
    missing, unexpected = sorted(model_keys - checkpoint_keys), sorted(checkpoint_keys - model_keys)
    if missing or unexpected:
        raise BackboneFailure(f"state-dict mismatch: missing {missing[:10]} ({len(missing)}), "
                              f"unexpected {unexpected[:10]} ({len(unexpected)})")


def load_mambavision(cfg: SpikeConfig) -> tuple[nn.Module, dict]:
    """The full pinned MambaVision-T-1K (classifier head included), built from the remote code's
    plain ``MambaVision`` module and loaded strictly from the pinned ``model.safetensors``.

    Plain words: transformers 5 can't instantiate the 2024 remote ``PreTrainedModel`` wrapper
    (``all_tied_weights_keys``), so we skip that wrapper: transformers only imports the pinned code,
    we build ``MambaVision`` with the config's arguments exactly as the wrapper does, and load every
    checkpoint tensor (the ``model.`` prefix removed) with zero missing and zero unexpected keys
    (human, 2026-12-04). A test checks the logits equal transformers 4.x's own load.
    """
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    repo, rev = cfg.mambavision_hf_repo, cfg.mambavision_revision
    info: dict = {"source": repo, "revision": rev, "loader": "remote-code MambaVision + strict safetensors load"}
    info["remote_code_sha256"] = {
        name: _sha256(Path(hf_hub_download(repo, name, revision=rev)))
        for name in ("configuration_mambavision.py", "modeling_mambavision.py")}
    conf = json.loads(Path(hf_hub_download(repo, "config.json", revision=rev)).read_text(encoding="utf-8"))
    weights = Path(hf_hub_download(repo, "model.safetensors", revision=rev))
    info["weights_sha256"] = _sha256(weights)
    try:
        cls = get_class_from_dynamic_module("modeling_mambavision.MambaVision", repo, revision=rev)
    except Exception as exc:  # the exact error is the spike's result
        raise BackboneFailure(f"{type(exc).__name__}: {exc}") from exc
    model = cls(depths=conf["depths"], num_heads=conf["num_heads"], window_size=conf["window_size"],
                dim=conf["dim"], in_dim=conf["in_dim"], mlp_ratio=conf["mlp_ratio"])
    # The constructor's stochastic-depth default (0.2) stays on in train mode: accumulation is then
    # equivalent in expectation only, not sample for sample (spike/update.py; Codex P3, for 4e).
    drop = inspect.signature(cls).parameters.get("drop_path_rate")
    info["drop_path_rate"] = None if drop is None or drop.default is inspect.Parameter.empty else drop.default
    state = load_file(str(weights))
    if not all(k.startswith("model.") for k in state):
        raise BackboneFailure("checkpoint keys don't all start with 'model.'")
    state = {k.removeprefix("model."): v for k, v in state.items()}
    check_state_dict_keys(set(model.state_dict()), set(state))
    model.load_state_dict(state, strict=True)
    info["load"] = {"missing": [], "unexpected": [], "checkpoint_tensors": len(state)}
    info["window_sizes"] = conf["window_size"]
    info["internal_window_padding"] = mambavision_window_padding(*NATIVE_HW, conf["window_size"],
                                                                 transformer_stages=(2, 3))
    return model, info


def _mambavision_t(cfg: SpikeConfig) -> tuple[nn.Module, int, dict]:
    mv, info = load_mambavision(cfg)
    mv.head = nn.Identity()  # the ImageNet classifier is not part of the backbone
    model = _MambaGrid(mv)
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
    if name == "siglip_b16":
        return _siglip_b16(pretrained, cfg)
    raise SpikeInputError(f"unknown backbone {name!r}; expected one of {BACKBONES}")
