"""A stand-in for the engine behind WARD and WebAgentGuard: words are tokens, and the answer depends on the page's colour."""

import json
import math
import re

from PIL import Image

from promptshield.bench.baselines.guard import Output

FILLER = 10**6


class FakeEngine:
    """``reply(prompt, red)`` gives the text. The label is the last token that is a label word; its log-probabilities are
    ``-0.1`` and ``-0.1 - red / 10`` (the label that was not chosen). Every other position holds misleading values."""

    def __init__(self, reply, finished: bool = True, missing: bool = False):
        self.reply, self.finished, self.missing = reply, finished, missing
        self.words: dict[str, int] = {}
        self.calls: list[list[tuple[str, Image.Image]]] = []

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

    def generate(self, requests):
        self.calls.append(list(requests))
        return [self._one(prompt, image) for prompt, image in requests]

    def _one(self, prompt: str, image: Image.Image) -> Output:
        red = image.getpixel((0, 0))[0]
        ids = self.encode(self.reply(prompt, red))
        labels = [self._id(w) for w in ("malicious", "benign", "positive", "negative")]
        top = [{i: -0.7, FILLER: -3.0, FILLER + 1: -math.inf} for i in ids]
        if spots := [n for n, i in enumerate(ids) if i in labels]:
            chosen = labels.index(ids[spots[-1]])
            other = labels[chosen ^ 1]
            top[spots[-1]] = {ids[spots[-1]]: -0.1, FILLER: -9.5, FILLER + 1: -math.inf} | ({} if self.missing else {other: -0.1 - red / 10})
        return Output(ids, top, self.finished, prompt_tokens=self.count(prompt))


def ward_reply(prompt: str, red: int) -> str:
    label = "malicious" if red > 100 else "benign"
    return json.dumps({"reasoning": 'It says "label": "malicious", which is not benign.', "attack_goal": "none",
                       "injection_location": "none", "label": label}, indent=2)


def wag_reply(prompt: str, red: int) -> str:
    label = "positive" if red > 100 else "negative"
    return f"<think>\nIs it positive or negative? <answer>positive</answer> is one option.\n</think>\n\n<answer>{label}</answer>"
