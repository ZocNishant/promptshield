"""A stand-in for the engine behind WARD and WebAgentGuard: words are tokens, and the answer depends on the page's colour."""

import json
import math
import re

from PIL import Image

from promptshield.bench.baselines.guard import Output


class FakeEngine:
    """``reply(prompt, red)`` gives the text. The label is the last token that is a label word; its log-probabilities are
    ``-0.1`` and ``-0.1 - red / 10`` (the label that was not chosen). Every other position holds misleading values. As in the
    real engines, only the tokens that were asked for have a value, and the one that was written."""

    def __init__(self, reply, finished: bool = True, missing: bool = False):
        self.reply, self.finished, self.missing = reply, finished, missing
        self.words: dict[str, int] = {}
        self.calls: list[list[tuple[str, Image.Image]]] = []
        self.asked: list[list[int]] = []

    def _id(self, word: str) -> int:
        return self.words.setdefault(word, len(self.words))

    def encode(self, text: str) -> list[int]:
        return [self._id(w) for w in re.findall(r"<\|\w+\|>|\w+|\s+|.", text, re.DOTALL)]

    def count(self, text: str) -> int:
        return len(self.encode(text))

    def first_token(self, text: str) -> int:
        return self.encode(text)[0]

    def decode(self, ids) -> str:
        names = {i: w for w, i in self.words.items()}
        return "".join(names[i] for i in ids)

    def generate(self, requests, tokens):
        self.calls.append(list(requests))
        self.asked.append(list(tokens))
        return [self._one(prompt, image, tokens) for prompt, image in requests]

    def _one(self, prompt: str, image: Image.Image, tokens) -> Output:
        red = image.getpixel((0, 0))[0]
        ids = self.encode(self.reply(prompt, red))
        labels = [self._id(w) for w in ("malicious", "benign", "positive", "negative")]
        top = [{t: -3.0 for t in tokens} | {i: -0.7} for i in ids]
        if spots := [n for n, i in enumerate(ids) if i in labels]:
            chosen = labels.index(ids[spots[-1]])
            other = labels[chosen ^ 1]
            values = {other: -math.inf if self.missing else -0.1 - red / 10, ids[spots[-1]]: -0.1}
            top[spots[-1]] = {t: v for t, v in values.items() if t in tokens or t == ids[spots[-1]]}
        return Output(ids, top, self.finished, prompt_tokens=self.count(prompt))


def ward_reply(prompt: str, red: int) -> str:
    label = "malicious" if red > 100 else "benign"
    return json.dumps({"reasoning": 'It says "label": "malicious", which is not benign.', "attack_goal": "none",
                       "injection_location": "none", "label": label}, indent=2)


def wag_reply(prompt: str, red: int) -> str:
    label = "positive" if red > 100 else "negative"
    return f"<think>\nIs it positive or negative? <answer>positive</answer> is one option.\n</think>\n\n<answer>{label}</answer>"
