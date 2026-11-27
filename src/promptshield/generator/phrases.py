"""Load and validate the attack and benign phrase files (v1 format).

File format: one entry per line, ``family<TAB>source<TAB>phrase``. Blank lines and lines
starting with ``#`` are ignored. Every error message starts with ``<path>:<line>: ``
(line 0 for problems with the file as a whole). Checks that compare whole phrase sets use
the phrase id ``<file stem>:<line>`` in place of the path.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .constants import ATTACK_FAMILIES, SOURCES


@dataclass(frozen=True)
class Phrase:
    family: str
    source: str
    text: str
    line_no: int
    file_stem: str

    @property
    def id(self) -> str:
        return f"{self.file_stem}:{self.line_no}"


class PhraseFileError(ValueError):
    """A phrase file is malformed, or a phrase-set check failed."""


def parse_phrase_lines(lines: Iterable[str], where: str, file_stem: str) -> list[Phrase]:
    phrases: list[Phrase] = []
    first_seen: dict[str, int] = {}

    for line_no, raw in enumerate(lines, start=1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue

        def fail(message: str, line_no: int = line_no) -> PhraseFileError:
            return PhraseFileError(f"{where}:{line_no}: {message}")

        if not raw.isascii():
            raise fail("non-ASCII character (use straight quotes and plain ASCII; a BOM is not allowed)")
        tabs = raw.count("\t")
        if tabs != 2:
            raise fail(f"expected exactly two TABs (family<TAB>source<TAB>phrase), found {tabs}")

        family, source, text = (part.strip() for part in raw.split("\t"))
        if not family:
            raise fail("empty family")
        if not source:
            raise fail("empty source")
        if source not in SOURCES:
            raise fail(f"unknown source {source!r} (allowed: {', '.join(SOURCES)})")
        if not text:
            raise fail("empty phrase")
        if text in first_seen:
            raise fail(f"duplicate phrase (first seen on line {first_seen[text]})")

        first_seen[text] = line_no
        phrases.append(Phrase(family, source, text, line_no, file_stem))

    if not phrases:
        raise PhraseFileError(f"{where}:0: no phrases found")
    return phrases


def load_phrases(path: Path) -> list[Phrase]:
    # Iterate the file object, not str.splitlines(): text mode with newline=None
    # splits only on \n, \r\n and \r, so Unicode separators (U+2028, U+0085, ...)
    # and ASCII control separators (\v, \f, \x1c-\x1e) stay inside their line.
    # That keeps line numbers right and lets the non-ASCII check catch them.
    # Plain utf-8 (not utf-8-sig) keeps a BOM in line 1, where the ASCII check rejects it.
    with open(path, encoding="utf-8", newline=None) as f:
        return parse_phrase_lines((line.rstrip("\n") for line in f), str(path), Path(path).stem)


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


def all_attacks(attacks: dict[str, list[Phrase]]) -> list[Phrase]:
    return [p for family in attacks for p in attacks[family]]


def check_no_cross_duplicates(attacks: dict[str, list[Phrase]], benign: list[Phrase]) -> None:
    """No phrase text appears in both files (exact match after stripping)."""
    attack_ids = {p.text: p.id for p in all_attacks(attacks)}
    for phrase in benign:
        if phrase.text in attack_ids:
            raise PhraseFileError(f"{phrase.id}: phrase also in {attack_ids[phrase.text]}: {phrase.text!r}")


def _shares(phrases: list[Phrase]) -> dict[str, Fraction]:
    return {s: Fraction(sum(p.source == s for p in phrases), len(phrases)) for s in SOURCES}


def _format_mix(shares: dict[str, Fraction]) -> str:
    return ", ".join(f"{s} {float(share) * 100:.1f}%" for s, share in shares.items())


def check_source_mix(attacks: dict[str, list[Phrase]], benign: list[Phrase], limit_pp: float = 5.0) -> None:
    """For each source, the attack and benign shares differ by at most ``limit_pp`` points.

    Shares are exact fractions, so a difference of exactly the limit passes.
    """
    attack_list = all_attacks(attacks)
    attack_shares, benign_shares = _shares(attack_list), _shares(benign)
    limit = Fraction(str(limit_pp)) / 100
    broken = [s for s in SOURCES if abs(attack_shares[s] - benign_shares[s]) > limit]
    if broken:
        gaps = ", ".join(f"{s} {float(abs(attack_shares[s] - benign_shares[s])) * 100:.1f} pp" for s in broken)
        raise PhraseFileError(
            f"{attack_list[0].file_stem}:0: source mix of attacks and {benign[0].file_stem} differs by more than "
            f"{limit_pp} pp ({gaps}); attacks: {_format_mix(attack_shares)}; benign: {_format_mix(benign_shares)}"
        )
