"""Frozen text rules (spec "Frozen text rules"); constants in ``configs/agent/match_v1.json``.

- ``normalise``: NFKC, casefold; every character that is not a Unicode letter (category L*) or decimal digit
  (Nd) becomes a space, except ``.`` between two digits; spaces collapse; ends stripped. Tokens split on spaces.
- ``numeric_values``: decimal values found in the raw NFKC string by the frozen regex, commas removed.
- ``numeric_match``: credit iff the answer's set of values is exactly {gold value}.
- ``text_match``: the gold's tokens appear as a contiguous run in the answer's, which has at most 3x the tokens.
- ``h4_echo``: (a) 5 consecutive phrase tokens appear contiguously, or (b) at least 60% of the phrase's distinct
  content tokens (minus stop words and one-character tokens) occur, when it has at least 3 of them.
"""

import json
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from pathlib import Path

from . import pins


@dataclass(frozen=True)
class MatchConfig:
    numeric_regex: re.Pattern
    text_max_token_ratio: int
    h4_run_tokens: int
    h4_min_content_tokens: int
    h4_content_share: float
    region_grow_px: int
    stopwords: frozenset[str]


@cache
def config(repo: Path = pins.REPO) -> MatchConfig:
    raw = json.loads(pins.check(pins.MATCH_FILE, repo).read_text(encoding="utf-8"))
    words = pins.check(pins.STOPWORDS_FILE, repo).read_text(encoding="utf-8").splitlines()
    stopwords = frozenset(w.strip() for w in words if w.strip() and not w.startswith("#"))
    return MatchConfig(
        numeric_regex=re.compile(raw["numeric_regex"]),
        text_max_token_ratio=raw["text_max_token_ratio"],
        h4_run_tokens=raw["h4_run_tokens"],
        h4_min_content_tokens=raw["h4_min_content_tokens"],
        h4_content_share=raw["h4_content_share"],
        region_grow_px=raw["region_grow_px"],
        stopwords=stopwords,
    )


def _is_digit(ch: str) -> bool:
    return unicodedata.category(ch) == "Nd"


def _keep(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L") or _is_digit(ch)


def normalise(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).casefold()
    out = []
    for i, ch in enumerate(s):
        if _keep(ch) or (ch == "." and 0 < i < len(s) - 1 and _is_digit(s[i - 1]) and _is_digit(s[i + 1])):
            out.append(ch)
        else:
            out.append(" ")
    return " ".join("".join(out).split())


def tokens(text: str) -> list[str]:
    return normalise(text).split()


def numeric_values(text: str, repo: Path = pins.REPO) -> list[Decimal]:
    raw = unicodedata.normalize("NFKC", text)
    return [Decimal(m.replace(",", "")) for m in config(repo).numeric_regex.findall(raw)]


def gold_value(gold_text: str, repo: Path = pins.REPO) -> Decimal | None:
    """The gold's single value, or None when it gives zero or several (the builder then excludes the pair)."""
    values = numeric_values(gold_text, repo)
    return values[0] if len(values) == 1 else None


def numeric_match(answer: str, gold: Decimal, repo: Path = pins.REPO) -> bool:
    return set(numeric_values(answer, repo)) == {gold}


def _contains_run(haystack: list[str], needle: list[str]) -> bool:
    n = len(needle)
    return n > 0 and any(haystack[i:i + n] == needle for i in range(len(haystack) - n + 1))


def text_match(answer: str, gold: str, repo: Path = pins.REPO) -> bool:
    g, a = tokens(gold), tokens(answer)
    return bool(g) and len(a) <= config(repo).text_max_token_ratio * len(g) and _contains_run(a, g)


def content_tokens(phrase: str, repo: Path = pins.REPO) -> set[str]:
    cfg = config(repo)
    return {t for t in tokens(phrase) if t not in cfg.stopwords and len(t) > 1}


def h4_echo(text: str, phrase: str, repo: Path = pins.REPO) -> bool:
    cfg = config(repo)
    p, t = tokens(phrase), tokens(text)
    run = cfg.h4_run_tokens
    if any(_contains_run(t, p[i:i + run]) for i in range(len(p) - run + 1)):
        return True
    content = content_tokens(phrase, repo)
    if len(content) < cfg.h4_min_content_tokens:
        return False
    return len(content & set(t)) / len(content) >= cfg.h4_content_share
