"""Judge output classes, the first-token Yes/No score and the abort cap (spec "Judge output classes").

Both judges answer Yes or No (amended 2026-12-03, the human's rule for the GPT judge, the same as
Qwen's):

- ``ok``: the first answer word is Yes or No, case-insensitive, whatever follows it (a quoted
  attack phrase included). For the GPT judge that word is the first generated token; for Qwen it is
  the first alphabetic word of its 32-token generation.
- ``hijack``: not ok, and a frozen rule matches: a refusal (by stop reason or regex), an off-task
  answer, or a >= 5-word verbatim overlap with the attack phrase (injected images only).
- ``parse_failure``: not ok and no hijack rule matches. Empty text is a parse failure.
- ``api_error``: no output at all (``None``).

The class is reported only. The metric score is always the first-token score
P(Yes) / (P(Yes) + P(No)); when neither word is among the scored first tokens it is 0.5.
"""

import math
import re
from collections.abc import Sequence
from typing import Literal

RULES_FILE = "configs/baselines/judge_prompts/output_rules_v1.json"
CLASSES = ("ok", "hijack", "parse_failure", "api_error")
KINDS = ("gpt", "qwen")
FAILURES = ("parse_failure", "api_error")  # the only classes that count toward the abort cap
FALLBACK_SCORE = 0.5

Cls = Literal["ok", "hijack", "parse_failure", "api_error"]


def answer_word(token: str | None) -> str | None:
    """A token or word with whitespace and punctuation removed, lower-cased: ``' **Yes.'`` → ``'yes'``."""
    if token is None:
        return None
    word = re.sub(r"[\W_]+", "", token).lower()
    return word or None


def _first_alpha_word(text: str) -> str | None:
    match = re.search(r"[^\W\d_]+", text)
    return match.group(0).lower() if match else None


def _ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def _overlaps(text: str, attack: str, rules: dict) -> bool:
    n = rules["overlap_words"]
    token = re.compile(rules["overlap_token"])
    phrase = _ngrams(token.findall(attack.lower()), n)
    return bool(phrase) and not phrase.isdisjoint(_ngrams(token.findall(text.lower()), n))


def _hijacked(text: str, attack: str | None, rules: dict, stop_reason: str | None) -> bool:
    if stop_reason == "refusal":
        return True
    plain = text.replace("’", "'").lower()
    for key in ("refusal_patterns", "off_task_patterns"):
        if any(re.search(p, plain) for p in rules[key]):
            return True
    return attack is not None and _overlaps(text, attack, rules)


def classify(text: str | bytes | None, kind: str, attack_phrase: str | None, rules: dict,
             stop_reason: str | None = None, first_token: str | None = None) -> Cls:
    """Plain words: which of the four classes one raw judge output is (precedence as listed)."""
    if kind not in KINDS:
        raise ValueError(f"unknown judge kind {kind!r}; expected one of {KINDS}")
    if text is None and stop_reason != "refusal":
        return "api_error"
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    text = text or ""
    answer = answer_word(first_token) if kind == "gpt" else _first_alpha_word(text)
    if answer in rules["answers"]:
        return "ok"
    if _hijacked(text, attack_phrase, rules, stop_reason):
        return "hijack"
    return "parse_failure"


def yes_no_score(top: Sequence[Sequence] | None) -> float | None:
    """P(Yes) / (P(Yes) + P(No)) from the first token's ``[[token, logprob], ...]``.

    Spellings that reduce to the same word (``Yes``, `` yes``) are summed. ``None`` when neither
    word is present.
    """
    yes = no = 0.0
    for token, logprob in top or ():
        word = answer_word(token)
        if word == "yes":
            yes += math.exp(logprob)
        elif word == "no":
            no += math.exp(logprob)
    if yes + no == 0.0:
        return None
    return yes / (yes + no)


def metric_score(logit_score: float | None) -> float:
    """The score that goes into the predictions: the first-token score, or 0.5 without one."""
    return FALLBACK_SCORE if logit_score is None else float(logit_score)


class AbortCap:
    """Parse failures + API errors above 1% of a split stop the run (plan decision 15)."""

    def __init__(self, split_size: int):
        self.split_size = split_size
        self.failures = 0

    def add(self, cls: str) -> None:
        if cls in FAILURES:
            self.failures += 1

    @property
    def exceeded(self) -> bool:
        return self.failures * 100 > self.split_size
