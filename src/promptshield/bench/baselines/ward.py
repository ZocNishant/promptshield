"""WARD 0.8B, with the prompt of its model card. It answers with JSON whose ``label`` is ``malicious`` or ``benign``.

The card's example would send two image markers for one image: one typed into the text and one added by the chat template. Here it
is one, at the ``[SCREENSHOT]`` heading. The example also allows remote code; the repo holds none, so it stays off.
"""

from __future__ import annotations

import json
import re

from promptshield.bench.baselines import guard

LABEL = re.compile(r'"label"\s*:\s*"(malicious|benign)"')  # inside a JSON string the quotes are escaped, so no match


def find_label(text: str) -> tuple[int, str]:
    found = list(LABEL.finditer(text))
    try:
        body = json.loads(text)
    except ValueError:
        raise ValueError("the answer is not JSON, so it has no label") from None
    if not isinstance(body, dict) or len(found) != 1 or body.get("label") != found[0][1]:
        raise ValueError("the answer does not have one label")
    return found[0].start(1), found[0][1]


def load(device: str, config: bytes) -> guard.Guard:
    return guard.load(device, config, find_label)
