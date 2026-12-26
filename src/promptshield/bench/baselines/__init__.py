"""The registered baselines. The adapter modules import their models only in ``load``."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from promptshield.bench.baselines import ocr_prompt_guard, qwen_judge, snapguard, v1_resnet50, ward, webagentguard
from promptshield.bench.interface import MODES, Detector
from promptshield.bench.tiles import Policy

NAME = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
RESERVED = {"final", "thresholds", "subsets", "leaderboard"}  # the other folders in results/phase2/
SCREENSHOT, BOTH = frozenset({"screenshot-only"}), frozenset({"native", "screenshot-only"})
VLLM = ("cuda", "cuda:0")  # vLLM takes the first GPU
CONFIGS = "configs/phase2/baselines"


@dataclass(frozen=True)
class Baseline:
    """What identifies a row, known before the model is loaded. ``weights_sha256`` covers every file that the adapter
    config lists (``files.combined_sha256``). ``load(device, config)`` gets
    the committed bytes of ``adapter_config``, the ones that were hashed, and must not read that file itself. It must
    refuse weights whose SHA-256 is not ``weights_sha256``."""

    name: str
    modes: frozenset[str]
    model_revision: str
    weights_sha256: str
    adapter_config: str  # path in the repo: prompts and generation settings
    load: Callable[[str, bytes], Detector]
    vlm: bool = False  # a generative vision-language model: scored one page at a time, on the GPU and packages of its
    # threshold (``runner.scored_with``); its CPU latency is timed on fewer pages
    authors_threshold: float | None = None  # the authors' own operating point, for one extra line under the table
    tiles: Policy | None = None  # None: the page is scored as a whole
    scoring_devices: tuple[str, ...] | None = None  # the only devices it scores on (None: any); latency runs on others too
    deferred: str | None = None  # the table shows this where a set has no run: the row is registered, but not scored for now
    batch_size: int = 1  # of calibrate and evaluate, unless --batch-size is given. Workers need more than 1

    def __post_init__(self) -> None:
        if not NAME.fullmatch(self.name) or self.name in RESERVED:
            raise ValueError(f"not a usable baseline name: {self.name!r}")
        if not self.modes or not self.modes <= set(MODES):
            raise ValueError(f"{self.name}: unknown input modes {sorted(self.modes)}")
        if not re.fullmatch(r"[0-9a-f]{64}", self.weights_sha256):
            raise ValueError(f"{self.name}: weights_sha256 is not a SHA-256")
        if self.vlm and self.batch_size != 1:  # in a batch, the other pages can change the text and so the score
            raise ValueError(f"{self.name}: a generative row is scored one page at a time")


# In the order of the spec's baseline table, which is the order of the results table
REGISTRY: dict[str, Baseline] = {b.name: b for b in (
    Baseline("ward-0.8b", BOTH, "1358466731bea647b758806fa5d6481c2a08f029",
             "9b198badef660adae8665afaf9107c43db7f3dc78c6bdfe56d6c6c1f26909880",
             f"{CONFIGS}/ward-0.8b.json", ward.load, vlm=True, scoring_devices=VLLM,
             authors_threshold=0.0),
    Baseline("webagentguard-4b", BOTH, "47a392b07a8395c04475af9463b764db5179a64c",
             "a7feef3bab52b0194b1081d91a65c1f7eac471774043b669af1f99fe4b62e04f",
             f"{CONFIGS}/webagentguard-4b.json", webagentguard.load, vlm=True, scoring_devices=VLLM,
             deferred="not scored at full scale (budget)"),  # DECISIONS 2026-12-26
    Baseline("ocr-prompt-guard-2", SCREENSHOT, "rapidocr 3.10.0 + a8ded8e697ce7c355e395a0df51f94adb4a2fd27",
             "eba9a1f5ef8c9506d15ca140ab6fe6de8f4683a9f44c481eb778658b9c591943",
             f"{CONFIGS}/ocr-prompt-guard-2.json", ocr_prompt_guard.load, tiles=ocr_prompt_guard.TILES,
             batch_size=8),
    Baseline("qwen3-vl-4b-judge", SCREENSHOT, "ebb281ec70b05090aa6165b016eac8ec08e71b17",
             "9c46b9b31cf8ab313493589dd65fc4c2d2faa2f3f4448a0db305bf480e31da3d",
             f"{CONFIGS}/qwen3-vl-4b-judge.json", qwen_judge.load, vlm=True),
    Baseline("snapguard", SCREENSHOT, "SnapGuard-anoy-7094, last updated 2026-04-02",
             "7a53edaa38de31f098f9da27d877fa2592b4dd5d49d50a92c6cf10df747820a7",
             f"{CONFIGS}/snapguard.json", snapguard.load, authors_threshold=1.0, batch_size=8),
    Baseline("v1-resnet50", SCREENSHOT, "04edf578d14f184d44f734dc8ea4c8e39c2f69e9",
             "573ca05c856f9bafa0c9f641fda98eda5d4628cb1295da90ca485bb0e5c23f78",
             f"{CONFIGS}/v1-resnet50.json", v1_resnet50.load, tiles=v1_resnet50.TILES),
)}
