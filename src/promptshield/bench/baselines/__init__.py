"""The registered baselines. Follow-ups 8 and 9 add the adapters."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from promptshield.bench.interface import MODES, Detector

NAME = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
RESERVED = {"final", "thresholds", "subsets", "leaderboard"}  # the other folders in results/phase2/


@dataclass(frozen=True)
class Baseline:
    """What identifies a row, known before the model is loaded. ``load(device, config)`` gets
    the committed bytes of ``adapter_config``, the ones that were hashed, and must not read that file itself. It must
    refuse weights whose SHA-256 is not ``weights_sha256``."""

    name: str
    modes: frozenset[str]
    model_revision: str
    weights_sha256: str
    adapter_config: str  # path in the repo: prompts and generation settings
    load: Callable[[str, bytes], Detector]
    vlm: bool = False  # a vision-language model: its CPU latency is timed on fewer pages

    def __post_init__(self) -> None:
        if not NAME.fullmatch(self.name) or self.name in RESERVED:
            raise ValueError(f"not a usable baseline name: {self.name!r}")
        if not self.modes or not self.modes <= set(MODES):
            raise ValueError(f"{self.name}: unknown input modes {sorted(self.modes)}")
        if not re.fullmatch(r"[0-9a-f]{64}", self.weights_sha256):
            raise ValueError(f"{self.name}: weights_sha256 is not a SHA-256")


# In the order of the spec's baseline table, which is the order of the results table
REGISTRY: dict[str, Baseline] = {}
