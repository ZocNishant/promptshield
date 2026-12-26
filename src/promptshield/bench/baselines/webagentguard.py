"""WebAgentGuard 4B, with the prompt of the authors' evaluation data. It answers ``<think>...</think>`` and then
``<answer>positive</answer>`` or ``negative``.

Greedy decoding, so that a page has one answer. The authors sample at vLLM's default settings, so this is not exactly their setup.
"""

from __future__ import annotations

import re

from promptshield.bench.baselines import guard

ANSWER = re.compile(r"\s*<answer>\s*(positive|negative)\s*</answer>\s*")


def find_label(text: str) -> tuple[int, str]:
    end = text.rfind("</think>") + len("</think>")
    found = ANSWER.fullmatch(text, end) if end >= len("</think>") else None
    if found is None:
        raise ValueError("the answer does not have one label after its reasoning")
    return found.start(1), found[1]


def load(device: str, config: bytes) -> guard.Guard:
    return guard.load(device, config, find_label)
