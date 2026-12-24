"""The zero-shot Qwen3-VL-4B judge with the frozen v1 prompt: P(Yes) / (P(Yes) + P(No)) at the first answer token.

One forward pass. v1 also generated up to 32 tokens to classify the answer, which never changed the score. Only the last
position's logits are computed: for a page at the pixel limit, those of every position would take about 5 GB. There is no
batch path, because padding can change a bf16 score. Larger pages are shrunk by the model's own processor.
"""

from __future__ import annotations

import json
from pathlib import Path

from promptshield.baselines.qwen_judge import first_token_score, yes_no_token_ids
from promptshield.bench.baselines import files
from promptshield.bench.interface import Detection, Item
from promptshield.phase2.manifest import ManifestError


class QwenJudge:
    def __init__(self, processor, model, yes: int, no: int, prompt: str):
        self.processor, self.model, self.yes, self.no, self.prompt = processor, model, yes, no, prompt

    def detect(self, item: Item) -> Detection:
        import torch

        messages = [{"role": "user", "content": [{"type": "image", "image": item.screenshot},
                                                 {"type": "text", "text": self.prompt}]}]
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            logits = self.model(**inputs, logits_to_keep=1).logits[0, -1].float().cpu().numpy()  # waits for CUDA
        return Detection(float(first_token_score(logits, self.yes, self.no)))


def locate(config: dict) -> dict[str, Path]:
    return files.download(config["repo"], config["revision"], [*config["other_files"], *config["files"]])


def build(config: dict, paths: dict[str, Path], device: str) -> QwenJudge:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    folder = next(iter(paths.values())).parent
    processor = AutoProcessor.from_pretrained(folder)
    if (limit := int(processor.image_processor.size["longest_edge"])) != config["max_pixels"]:
        raise ManifestError(f"the processor's pixel limit is {limit}, not {config['max_pixels']}")
    model = AutoModelForImageTextToText.from_pretrained(folder, dtype=torch.bfloat16, attn_implementation="sdpa")
    return QwenJudge(processor, model.to(device).eval(), *yes_no_token_ids(processor.tokenizer), config["prompt"])


def load(device: str, config: bytes) -> QwenJudge:
    body = json.loads(config)
    files.expect(body, {"dtype": "bfloat16", "attn_implementation": "sdpa"})
    paths = locate(body)
    files.check(paths, body["files"])
    return build(body, paths, device)
