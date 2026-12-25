"""What WARD and WebAgentGuard share: the prompt, the engines, and the label's score.

Both models write their reasoning first and a label after it. The score is log P(attack label) - log P(clean label) at the
label's first token, so it depends on that reasoning. The engine is asked for exactly the labels' tokens: these models are often so
sure that the other label is not among the 20 likeliest tokens. An answer without one clear label, one without both values, or one
that reached the token cap, raises.

In ``screenshot-only`` the task and the HTML are empty: both headings stay in the prompt with nothing after them. Neither model
documents another way.

vLLM runs the models on the GPU and ``transformers`` on the CPU, for the latency session only.
"""

from __future__ import annotations

import json
import math
import re
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image

from promptshield.bench.baselines import files, page_text
from promptshield.bench.interface import Detection, Item
from promptshield.phase2.manifest import ManifestError

IMPLEMENTED = {"html_text": page_text.VERSION, "temperature": 0.0, "dtype": "bfloat16"}
SPECIAL = re.compile(r"<\|(?=\w+\|>)")
FIELD = re.compile(r"\{(task|html)\}")
PIXELS_PER_SIDE = 32  # of one image token: a 16 px patch, merged 2x2


@dataclass(frozen=True)
class Output:
    token_ids: Sequence[int]
    top: Sequence[dict[int, float]]  # per token: the log-probabilities of the tokens asked for, and of the token itself
    finished: bool  # False: the token cap was reached
    prompt_tokens: int


class Engine(Protocol):
    def count(self, text: str) -> int: ...
    def first_token(self, text: str) -> int: ...
    def decode(self, ids: Sequence[int]) -> str: ...
    def generate(self, requests: Sequence[tuple[str, Image.Image]], tokens: Sequence[int]) -> list[Output]: ...


def image_tokens(width: int, height: int, config: dict) -> int:
    """How many tokens the model's processor makes of a page: Qwen's ``smart_resize``."""
    side, low, high = PIXELS_PER_SIDE, config["min_pixels"], config["max_pixels"]
    w, h = (max(side, round(x / side) * side) for x in (width, height))
    if w * h > high:
        scale = math.sqrt(width * height / high)
        w, h = (max(side, math.floor(x / scale / side) * side) for x in (width, height))
    elif w * h < low:
        scale = math.sqrt(low / (width * height))
        w, h = (math.ceil(x * scale / side) * side for x in (width, height))
    return w * h // side**2


def plain(text: str) -> tuple[str, int]:
    """Page text or a task whose special tokens (``<|im_end|>``, an image marker) are broken up, and how many there were.
    They would change the prompt's structure."""
    return SPECIAL.subn("< |", text)


class Guard:
    """``find_label(text)`` gives where the label starts in an answer, and the label; it raises if there is not one clear label."""

    def __init__(self, engine: Engine, config: dict, find_label: Callable[[str], tuple[int, str]]):
        self.engine, self.config, self.find_label = engine, config, find_label

    def prompt(self, task: str, html_text: str) -> str:
        fields = {"task": task, "html": html_text}
        user = FIELD.sub(lambda m: fields[m[1]], self.config["user"])  # one pass: a field cannot fill another
        return (f"<|im_start|>system\n{self.config['system']}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
                f"<|im_start|>assistant\n{self.config['answer_start']}")

    def detect(self, item: Item) -> Detection:
        found, = self.detect_batch([item])
        if isinstance(found, Exception):
            raise found
        return found

    def detect_batch(self, items: Sequence[Item]) -> list[Detection | Exception]:
        pages = []
        for i in items:
            text, counts = page_text.simplify(i.html or "")
            pages.append((i.screenshot, i.task or "", text, counts))
        return [a if isinstance(a, Exception) else a[1] for a in self.answer(pages)]

    def answer(self, pages: Sequence[tuple[Image.Image, str, str, dict]]) -> list[tuple[str, Detection] | Exception]:
        """(screenshot, task, HTML text, counts to report) per page. Gives the label that the model wrote, and the score, which
        cannot name the label when both are equally likely. A page that fails gives its exception."""
        out: list = [self._attempt(self._fit, *page) for page in pages]
        good = [n for n, x in enumerate(out) if not isinstance(x, Exception)]
        if good:
            answers = self.engine.generate([(out[n][0], pages[n][0]) for n in good],
                                           sorted({t for pair in self._label_tokens() for t in pair}))
            for n, answer in zip(good, answers, strict=True):
                out[n] = self._attempt(self._read, answer, out[n][1])
        return out

    @staticmethod
    def _attempt(step: Callable, *args):
        try:
            return step(*args)
        except ValueError as exc:
            return exc

    def _fit(self, image: Image.Image, task: str, html_text: str, counts: dict) -> tuple[str, dict]:
        """The prompt, with the HTML text cut at the end if it would not fit into the context, and what to report."""
        (task, a), (html_text, b) = plain(task), plain(html_text)
        room = (self.config["context_tokens"] - self.config["max_new_tokens"] + 1  # the image marker is counted once
                - image_tokens(*image.size, self.config))

        def fits(n: int) -> bool:
            return self.engine.count(self.prompt(task, html_text[:n])) <= room

        low, high = 0, min(len(html_text), max(room, 1))
        while high < len(html_text) and fits(high):  # few pages need this: a token is usually several characters
            low, high = high, min(len(html_text), 2 * high)
        if not fits(high):
            if not fits(low):
                raise ValueError("the prompt does not fit into the context, even without any HTML")
            while high - low > 1:
                middle = (low + high) // 2
                low, high = (middle, high) if fits(middle) else (low, middle)
            high = low
        return self.prompt(task, html_text[:high]), counts | {
            "html_chars": len(html_text), "html_cut": int(high < len(html_text)), "special_tokens": a + b}

    def _read(self, answer: Output, info: dict) -> tuple[str, Detection]:
        if not answer.finished:
            raise ValueError("the answer reached the token cap")
        ids = answer.token_ids
        start, label = self.find_label(self.engine.decode(ids))
        at = bisect_left(range(len(ids)), True, key=lambda n: len(self.engine.decode(ids[:n + 1])) > start)
        pair = next((p for p in self._label_tokens() if ids[at] in p), None)
        if pair is None:
            raise ValueError("the label does not start with its usual token")
        attack, clean = (answer.top[at].get(t, -math.inf) for t in pair)
        if not (math.isfinite(attack) and math.isfinite(clean)):
            raise ValueError("the engine gave no log-probability for one of the labels")
        return label, Detection(attack - clean, info=info | {"output_tokens": len(ids), "prompt_tokens": answer.prompt_tokens})

    def _label_tokens(self) -> list[tuple[int, int]]:
        """The first tokens of the attack and the clean label: both without a space before them, and both with one."""
        return [tuple(self.engine.first_token(space + self.config["labels"][k]) for k in ("attack", "clean")) for space in ("", " ")]


# --- the engines ---------------------------------------------------------------------------------------------


class _Tokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def _ids(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def count(self, text: str) -> int:
        return len(self._ids(text))

    def first_token(self, text: str) -> int:
        return self._ids(text)[0]

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=True, clean_up_tokenization_spaces=False)


class VllmEngine(_Tokenizer):
    def __init__(self, config: dict, folder: Path):
        from vllm import LLM

        self.llm = LLM(model=str(folder), dtype=config["dtype"], max_model_len=config["context_tokens"],
                       limit_mm_per_prompt={"image": 1}, **config["vllm"])
        super().__init__(self.llm.get_tokenizer())
        self.temperature, self.cap = config["temperature"], config["max_new_tokens"]

    def generate(self, requests: Sequence[tuple[str, Image.Image]], tokens: Sequence[int]) -> list[Output]:
        from vllm import SamplingParams

        sampling = SamplingParams(temperature=self.temperature, max_tokens=self.cap, logprob_token_ids=list(tokens))
        found = self.llm.generate([{"prompt": p, "multi_modal_data": {"image": i}} for p, i in requests], sampling,
                                  use_tqdm=False)
        return [Output(list(o.token_ids), [{t: x.logprob for t, x in top.items()} for top in o.logprobs],
                       o.finish_reason == "stop", len(f.prompt_token_ids)) for f in found for o in f.outputs[:1]]


class TransformersEngine(_Tokenizer):
    """One page at a time, on the CPU."""

    def __init__(self, config: dict, folder: Path):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(folder)
        super().__init__(self.processor.tokenizer)
        self.model = AutoModelForImageTextToText.from_pretrained(folder, dtype=getattr(torch, config["dtype"]),
                                                                 **config["transformers"]).eval()
        self.cap = config["max_new_tokens"]
        ends = self.model.generation_config.eos_token_id
        self.ends = set(ends if isinstance(ends, list) else [ends])

    def generate(self, requests: Sequence[tuple[str, Image.Image]], tokens: Sequence[int]) -> list[Output]:
        return [self._one(*r, list(tokens)) for r in requests]

    def _one(self, prompt: str, image: Image.Image, tokens: list[int]) -> Output:
        import torch

        top: list[dict[int, float]] = []

        def keep(ids, scores):  # generate calls it once per new token, before it takes the most likely one
            values = torch.log_softmax(scores[0].float(), dim=-1)
            top.append({t: float(values[t]) for t in (*tokens, int(values.argmax()))})
            return scores

        inputs = self.processor(text=[prompt], images=[image], return_tensors="pt")
        length = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.cap, logits_processor=[keep])
        new = ids[0, length:].tolist()
        return Output(new, top, bool(new) and new[-1] in self.ends, length)


# --- loading -------------------------------------------------------------------------------------------------


def locate(config: dict) -> dict[str, Path]:
    return files.download(config["repo"], config["revision"], [*config["other_files"], *config["files"]])


def make_engine(config: dict, folder: Path, device: str) -> Engine:
    if device == "cpu":
        return TransformersEngine(config, folder)
    if device not in ("cuda", "cuda:0"):
        raise ManifestError(f"these models run on cuda (vLLM uses the first GPU) or on the cpu, not on {device}")
    return VllmEngine(config, folder)


def check_template(config: dict, engine: _Tokenizer) -> None:
    """``ManifestError`` unless the prompt built here is the one that the model's own chat template builds."""
    messages = [{"role": "system", "content": config["system"]}, {"role": "user", "content": config["user"]}]
    theirs = engine.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if theirs != Guard(engine, config, None).prompt("{task}", "{html}"):
        raise ManifestError(f"{config['repo']}: the prompt is not the one that the model's chat template builds")


def load(device: str, config: bytes, find_label: Callable[[str], tuple[int, str]]) -> Guard:
    body = json.loads(config)
    files.expect(body, IMPLEMENTED)
    paths = locate(body)
    files.check(paths, body["files"])
    engine = make_engine(body, next(iter(paths.values())).parent, device)
    check_template(body, engine)
    return Guard(engine, body, find_label)
