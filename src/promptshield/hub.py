"""Load the released ResNet-50 detector from a Hugging Face Hub repo (or a local export folder).

Plain words: a Hub export is three files. ``config.json`` describes the model (backbone, heads,
input size, normalization, patch grid, the frozen val threshold); ``model.safetensors`` holds the
weights; ``README.md`` is the model card. ``build_model`` rebuilds the network from the config alone
(no pretrained download), and ``load_local`` / ``load_from_hub`` fill it with a strict
``load_state_dict`` from the safetensors file. Nothing is unpickled: no ``torch.load``.

The model takes RGB pages in [0, 1], shape (B, 3, 800, 1280), and returns
``(image_logit (B,), patch_logits (B, 25, 40))``; normalization happens inside the model.
Score = sigmoid(image_logit); a page is flagged when score >= ``config["threshold"]["value"]``.
``promptshield.demo.core.fit_page`` and ``score_page`` do the page fitting and scoring.
"""

import json
import math
from pathlib import Path

FORMAT = "promptshield-hub"
FORMAT_VERSION = 1
CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"


def _expect(config: dict, path: str, want) -> None:
    node = config
    for key in path.split("."):
        if not isinstance(node, dict) or key not in node:
            raise ValueError(f"config.json: missing {path!r}")
        node = node[key]
    if node != want or type(node) is not type(want):
        raise ValueError(f"config.json: {path} is {node!r}, this loader supports only {want!r}")


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# Every field that changes what the model computes or what it expects as input, with the only value
# this loader builds. A config that declares anything else is refused, never silently ignored.
SUPPORTED = {
    "format": FORMAT,
    "format_version": FORMAT_VERSION,
    "backbone.name": "resnet50",
    "backbone.channels": 2048,
    "backbone.stride": 32,
    "backbone.batchnorm": "frozen_statistics",
    "image_head.type": "linear",
    "image_head.pooling": ["global_average", "global_max"],
    "image_head.in_features": 4096,
    "image_head.out_features": 1,
    "patch_head.type": "conv1x1",
    "patch_head.in_channels": 2048,
    "patch_head.out_channels": 1,
    "input.width": 1280,
    "input.height": 800,
    "input.channels": "RGB",
    "input.layout": "NCHW",
    "input.range": [0.0, 1.0],
    "input.dtype": "float32",
    "normalization.applied_inside_model": True,
    "patch_grid": [25, 40],
    "patch_size_px": 32,
    "threshold.applies_to": "sigmoid(image_logit)",
}


def check_config(config: dict) -> None:
    """Refuse a config this loader can't rebuild exactly: any inference field other than the supported
    RGB float32 1280x800 input, one image logit and a 25x40 patch grid; normalization means that are
    not three finite numbers or stds that are not three finite positive numbers; a threshold outside [0, 1]."""
    if not isinstance(config, dict):
        raise TypeError(f"config.json: expected a JSON object, got {type(config).__name__}")
    for path, want in SUPPORTED.items():
        _expect(config, path, want)
    norm = config["normalization"]
    for key in ("mean", "std"):
        v = norm.get(key)
        if not (isinstance(v, list) and len(v) == 3 and all(_finite(x) for x in v)):
            raise ValueError(f"config.json: normalization.{key} must be three finite numbers, got {v!r}")
    if not all(x > 0 for x in norm["std"]):
        raise ValueError(f"config.json: normalization.std must be positive, got {norm['std']!r}")
    t = config.get("threshold", {}).get("value")
    if not (_finite(t) and 0.0 <= t <= 1.0):
        raise ValueError(f"config.json: threshold.value must be a score in [0, 1], got {t!r}")


def _as_float32(model):
    """Cast every parameter and buffer (the non-persistent normalization ones too) to float32 and check it,
    whatever ``torch.get_default_dtype()`` is."""
    import torch

    model = model.to(torch.float32)
    bad = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.dtype != torch.float32]
    if bad:
        raise RuntimeError(f"tensors not float32 after cast: {bad[:5]}")
    return model


def build_model(config: dict):
    """The untrained network described by ``config``: float32, eval mode, random weights, nothing downloaded."""
    from promptshield.models.backbones import build_backbone
    from promptshield.models.heads import ImageHead, PatchHead, TwoHeadModel
    from promptshield.train.model import Normalized

    check_config(config)
    backbone, c, _ = build_backbone("resnet50", pretrained=False, cfg=None)
    model = TwoHeadModel(backbone, ImageHead(c), PatchHead(c))
    norm = config["normalization"]
    model.backbone = Normalized(model.backbone, tuple(norm["mean"]), tuple(norm["std"]))
    return _as_float32(model).eval()


def load_local(folder: str | Path, device: str = "cpu"):
    """(model on ``device`` in eval mode, config dict) from a folder holding config.json + model.safetensors."""
    from safetensors.torch import load_file

    folder = Path(folder)
    config = json.loads((folder / CONFIG_NAME).read_text(encoding="utf-8"))
    model = build_model(config)
    tensors = load_file(folder / WEIGHTS_NAME)
    bad = sorted(k for k, v in tensors.items() if str(v.dtype) != "torch.float32")
    if bad:
        raise ValueError(f"{WEIGHTS_NAME}: tensors must be float32, these are not: {bad[:5]}")
    model.load_state_dict(tensors, strict=True)
    return _as_float32(model).to(device).eval(), config


def load_from_hub(repo_id: str, *, revision: str | None = None, device: str = "cpu", token: str | None = None):
    """(model, config) from a Hub model repo such as ``zocnishant/promptshield-resnet50``.

    Downloads only config.json and model.safetensors (cached by huggingface_hub). ``revision`` pins a
    branch, tag or commit; ``token`` is needed while the repo is private (or log in with ``hf auth login``).
    """
    from huggingface_hub import hf_hub_download

    paths = [Path(hf_hub_download(repo_id, name, revision=revision, token=token))
             for name in (CONFIG_NAME, WEIGHTS_NAME)]
    if paths[0].parent != paths[1].parent:  # same snapshot folder, so config and weights match
        raise RuntimeError(f"{repo_id}: config and weights came from different snapshots: {paths}")
    return load_local(paths[0].parent, device=device)
