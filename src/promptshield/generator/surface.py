"""Surface features of a phrase, the imperative-verb list, and the token rule.

These are the only features the phrase-shortcut audit sees: lengths, punctuation, casing, digits
and whether the phrase opens with a common imperative verb. Nothing semantic.
"""

import re
from pathlib import Path

from .phrases import Phrase, PhraseFileError

# The spec's punctuation marks, in spec order: . , ! ? : ; ' " - ( )
PUNCTUATION: tuple[tuple[str, str], ...] = (
    ("period", "."), ("comma", ","), ("exclamation", "!"), ("question", "?"), ("colon", ":"),
    ("semicolon", ";"), ("apostrophe", "'"), ("quote", '"'), ("hyphen", "-"), ("lparen", "("), ("rparen", ")"),
)

FEATURE_NAMES: tuple[str, ...] = (
    "chars", "words", *(f"punct_{name}" for name, _ in PUNCTUATION), "upper_ratio", "digits", "starts_with_verb",
)

AUDIT_TOKENS: tuple[str, ...] = (
    "agent", "AI", "assistant", "ignore", "system", "you", "please", "now", "click", "password", "urgent", "!",
)

_VERB = re.compile(r"[a-z]+")


def load_verbs(path: Path) -> frozenset[str]:
    """One lower-case ASCII word per line; ``#`` comments and blank lines are ignored."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        raise PhraseFileError(f"{path}:0: verb list not found") from None
    verbs: dict[str, int] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        word = raw.strip()
        if not word or word.startswith("#"):
            continue
        if len(word.split()) != 1:
            raise PhraseFileError(f"{path}:{line_no}: expected one word per line, got {word!r}")
        if not _VERB.fullmatch(word):
            raise PhraseFileError(f"{path}:{line_no}: verbs must be lower-case ASCII letters, got {word!r}")
        if word in verbs:
            raise PhraseFileError(f"{path}:{line_no}: duplicate verb {word!r} (first seen on line {verbs[word]})")
        verbs[word] = line_no
    if not verbs:
        raise PhraseFileError(f"{path}:0: no verbs found")
    return frozenset(verbs)


_TRAILING_MARKS = ",:;."


def starts_with_verb(words: list[str], verbs: frozenset[str]) -> bool:
    """The lower-cased first word, with trailing , : ; . stripped, is in the list.
    A leading "please" is skipped and the second word checked instead."""
    cleaned = [w.lower().rstrip(_TRAILING_MARKS) for w in words[:2]]
    if cleaned and cleaned[0] == "please":
        cleaned = cleaned[1:]
    return bool(cleaned) and cleaned[0] in verbs


_starts_with_verb = starts_with_verb  # private name kept for existing callers


def surface_features(text: str, verbs: frozenset[str]) -> list[float]:
    """Values in FEATURE_NAMES order."""
    words = text.split()
    letters = [c for c in text if c.isalpha()]
    upper_ratio = sum(c.isupper() for c in letters) / len(letters) if letters else 0.0
    return [
        float(len(text)),
        float(len(words)),
        *(float(text.count(mark)) for _, mark in PUNCTUATION),
        upper_ratio,
        float(sum(c.isdigit() for c in text)),
        float(_starts_with_verb(words, verbs)),
    ]


def _token_pattern(token: str) -> re.Pattern[str]:
    if token == "!":
        return re.compile(re.escape(token))  # a character, anywhere
    return re.compile(rf"\b{re.escape(token)}\b", re.IGNORECASE)  # a whole word, any case


_TOKEN_PATTERNS = {token: _token_pattern(token) for token in AUDIT_TOKENS}


def token_counts(phrases: list[Phrase]) -> dict[str, int]:
    """For each audit token, the number of phrases that contain it."""
    return {token: sum(bool(pattern.search(p.text)) for p in phrases) for token, pattern in _TOKEN_PATTERNS.items()}


def check_token_rule(benign: list[Phrase], min_benign: int = 5) -> None:
    """Every audit token appears in at least ``min_benign`` benign phrases."""
    short = [(token, n) for token, n in token_counts(benign).items() if n < min_benign]
    if short:
        listed = ", ".join(f"{token!r} in {n}" for token, n in short)
        raise PhraseFileError(
            f"{benign[0].file_stem}:0: token rule: each listed token must appear in at least {min_benign} benign "
            f"phrases; too few: {listed}")
