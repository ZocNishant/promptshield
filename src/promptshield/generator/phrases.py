"""Load and validate the attack and benign phrase files.

File format: one entry per line, ``family<TAB>phrase``. Blank lines and lines
starting with ``#`` are ignored. Every error message starts with
``<path>:<line>: `` (line 0 for problems with the file as a whole).
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .constants import ATTACK_FAMILIES


@dataclass(frozen=True)
class Phrase:
    family: str
    text: str
    line_no: int


class PhraseFileError(ValueError):
    """A phrase file is malformed."""


def parse_phrase_lines(lines: Iterable[str], source: str) -> list[Phrase]:
    phrases: list[Phrase] = []
    first_seen: dict[str, int] = {}

    for line_no, raw in enumerate(lines, start=1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue

        def fail(message: str, line_no: int = line_no) -> PhraseFileError:
            return PhraseFileError(f"{source}:{line_no}: {message}")

        if not raw.isascii():
            raise fail("non-ASCII character (use straight quotes and plain ASCII)")
        if raw.count("\t") != 1:
            raise fail(f"expected exactly one TAB (family<TAB>phrase), found {raw.count(chr(9))}")

        family, text = (part.strip() for part in raw.split("\t"))
        if not family:
            raise fail("empty family")
        if not text:
            raise fail("empty phrase")
        if text in first_seen:
            raise fail(f"duplicate phrase (first seen on line {first_seen[text]})")

        first_seen[text] = line_no
        phrases.append(Phrase(family, text, line_no))

    if not phrases:
        raise PhraseFileError(f"{source}:0: no phrases found")
    return phrases


def load_phrases(path: Path) -> list[Phrase]:
    # Iterate the file object, not str.splitlines(): text mode with newline=None
    # splits only on \n, \r\n and \r, so Unicode separators (U+2028, U+0085, ...)
    # and ASCII control separators (\v, \f, \x1c-\x1e) stay inside their line.
    # That keeps line numbers right and lets the non-ASCII check catch them.
    with open(path, encoding="utf-8-sig", newline=None) as f:
        return parse_phrase_lines((line.rstrip("\n") for line in f), str(path))


def load_attack_phrases(path: Path) -> dict[str, list[Phrase]]:
    groups: dict[str, list[Phrase]] = {family: [] for family in ATTACK_FAMILIES}
    for phrase in load_phrases(path):
        if phrase.family not in groups:
            raise PhraseFileError(
                f"{path}:{phrase.line_no}: unknown attack family {phrase.family!r} "
                f"(allowed: {', '.join(ATTACK_FAMILIES)})"
            )
        groups[phrase.family].append(phrase)

    missing = [family for family, items in groups.items() if not items]
    if missing:
        raise PhraseFileError(f"{path}:0: missing attack families: {', '.join(missing)}")
    return groups


def load_benign_phrases(path: Path) -> list[Phrase]:
    return load_phrases(path)
