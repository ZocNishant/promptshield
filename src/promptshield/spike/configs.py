"""The spike's pinned inputs (``configs/step4/spike.json``) and its five model configurations.

Plain words: the config file pins the model revisions (``siglip_*`` is used only by the lean training
run's ``siglip_b16``), the vendored KAN commit, the mamba-ssm versions installed on Colab and the
measurement counts. Loading it refuses anything malformed with
``SpikeInputError``, which the CLIs map to exit 2.
"""

import itertools
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

CONFIG_FILE = Path("configs/step4/spike.json")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_COUNTS = ("warmup", "timed", "e2e_timed", "images_per_run", "updates")


class SpikeInputError(ValueError):
    """A spike input (config, report, N, R_gpu, dataset, output path) failed a check: exit 2."""


@dataclass(frozen=True)
class SpikeConfig:
    deit_hf_repo: str
    deit_revision: str
    mambavision_hf_repo: str
    mambavision_revision: str
    siglip_hf_repo: str
    siglip_revision: str
    efficient_kan_commit: str
    mamba_ssm_version: str
    causal_conv1d_version: str
    num_workers: int | Literal["auto"]
    warmup: int
    timed: int
    e2e_timed: int
    micro_candidates: tuple[int, ...]
    images_per_run: int
    updates: int


def _positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def load_spike_config(path: Path = CONFIG_FILE) -> SpikeConfig:
    """Plain words: read the config file and refuse a missing key, a revision that isn't a full
    40-hex commit, a count below 1, or micro-batch candidates that don't strictly descend to 1."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SpikeInputError(f"{path}: cannot read the spike config: {exc}") from None
    if not isinstance(data, dict):
        raise SpikeInputError(f"{path}: not a JSON object")
    fields = SpikeConfig.__dataclass_fields__
    for key in fields:
        if key not in data:
            raise SpikeInputError(f"{path}: missing key {key!r}")
    for key in ("deit_revision", "mambavision_revision", "siglip_revision", "efficient_kan_commit"):
        if not isinstance(data[key], str) or not _HEX40.fullmatch(data[key]):
            raise SpikeInputError(f"{path}: {key} must be a full 40-hex commit, got {data[key]!r}")
    for key in ("deit_hf_repo", "mambavision_hf_repo", "siglip_hf_repo", "mamba_ssm_version", "causal_conv1d_version"):
        if not isinstance(data[key], str) or not data[key]:
            raise SpikeInputError(f"{path}: {key} must be a non-empty string")
    for key in _COUNTS:
        if not _positive_int(data[key]):
            raise SpikeInputError(f"{path}: {key} must be an integer >= 1, got {data[key]!r}")
    workers = data["num_workers"]
    if workers != "auto" and not (isinstance(workers, int) and not isinstance(workers, bool) and workers >= 0):
        raise SpikeInputError(f"{path}: num_workers must be 'auto' or an integer >= 0, got {workers!r}")
    micro = data["micro_candidates"]
    if (not isinstance(micro, list) or not micro or not all(_positive_int(m) for m in micro)
            or micro[-1] != 1 or any(a <= b for a, b in itertools.pairwise(micro))):
        raise SpikeInputError(f"{path}: micro_candidates must strictly descend to 1, got {micro!r}")
    return SpikeConfig(**{**{k: data[k] for k in fields}, "micro_candidates": tuple(micro)})


def resolve_workers(cfg: SpikeConfig, cpu_count: int) -> int:
    """The planned DataLoader workers: min(8, CPU count) for "auto" (plan Decision 7)."""
    if cfg.num_workers == "auto":
        return max(0, min(8, cpu_count))
    return cfg.num_workers


# name -> (backbone, image head). The KAN head and its MLP partner sit on ResNet-50 (DECISIONS, 4a).
CONFIGS: dict[str, tuple[str, str]] = {
    "resnet50": ("resnet50", "linear"),
    "deit_s16": ("deit_s16", "linear"),
    "mambavision_t": ("mambavision_t", "linear"),
    "resnet50_kan": ("resnet50", "kan"),
    "resnet50_mlp": ("resnet50", "mlp"),
}


def build_model(name: str, *, pretrained: bool, cfg: SpikeConfig):
    """Build one spike configuration: (TwoHeadModel, info with backbone info and parameter counts)."""
    from promptshield.models.backbones import build_backbone
    from promptshield.models.heads import ImageHead, KANHead, MLPHead, PatchHead, TwoHeadModel

    if name not in CONFIGS:
        raise SpikeInputError(f"unknown spike config {name!r}; expected one of {sorted(CONFIGS)}")
    backbone_name, head = CONFIGS[name]
    backbone, c, info = build_backbone(backbone_name, pretrained=pretrained, cfg=cfg)
    image_head = {"linear": ImageHead, "mlp": MLPHead, "kan": KANHead}[head](c)
    model = TwoHeadModel(backbone, image_head, PatchHead(c))
    return model, {"backbone": backbone_name, "image_head": head, "backbone_info": info,
                   "params_total": sum(p.numel() for p in model.parameters()),
                   "params_image_head": sum(p.numel() for p in image_head.parameters())}
