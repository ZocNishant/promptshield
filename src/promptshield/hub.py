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
    if node != want:
        raise ValueError(f"config.json: {path} is {node!r}, this loader supports only {want!r}")


def check_config(config: dict) -> None:
    """Refuse a config this loader can't rebuild exactly (other format, backbone, head, size or grid)."""
    _expect(config, "format", FORMAT)
    _expect(config, "format_version", FORMAT_VERSION)
    _expect(config, "backbone.name", "resnet50")
    _expect(config, "backbone.channels", 2048)
    _expect(config, "backbone.batchnorm", "frozen_statistics")
    _expect(config, "image_head.type", "linear")
    _expect(config, "image_head.pooling", ["global_average", "global_max"])
    _expect(config, "patch_head.type", "conv1x1")
    _expect(config, "input.width", 1280)
    _expect(config, "input.height", 800)
    _expect(config, "input.layout", "NCHW")
    _expect(config, "input.range", [0.0, 1.0])
    _expect(config, "patch_grid", [25, 40])
    norm = config.get("normalization", {})
    for key in ("mean", "std"):
        v = norm.get(key)
        if not (isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v)):
            raise ValueError(f"config.json: normalization.{key} must be three numbers, got {v!r}")
    t = config.get("threshold", {}).get("value")
    if not isinstance(t, (int, float)) or not 0.0 <= t <= 1.0:
        raise ValueError(f"config.json: threshold.value must be a score in [0, 1], got {t!r}")


def build_model(config: dict):
    """The untrained network described by ``config`` (eval mode, random weights, nothing downloaded)."""
    from promptshield.models.backbones import build_backbone
    from promptshield.models.heads import ImageHead, PatchHead, TwoHeadModel
    from promptshield.train.model import Normalized

    check_config(config)
    backbone, c, _ = build_backbone("resnet50", pretrained=False, cfg=None)
    model = TwoHeadModel(backbone, ImageHead(c), PatchHead(c))
    norm = config["normalization"]
    model.backbone = Normalized(model.backbone, tuple(norm["mean"]), tuple(norm["std"]))
    return model.eval()


def load_local(folder: str | Path, device: str = "cpu"):
    """(model on ``device`` in eval mode, config dict) from a folder holding config.json + model.safetensors."""
    from safetensors.torch import load_file

    folder = Path(folder)
    config = json.loads((folder / CONFIG_NAME).read_text(encoding="utf-8"))
    model = build_model(config)
    model.load_state_dict(load_file(folder / WEIGHTS_NAME), strict=True)
    return model.to(device).eval(), config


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
