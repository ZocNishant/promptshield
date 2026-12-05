"""The request schedule and the drafting prompt (plan Task 1, decision 2)."""

import hashlib
import itertools
import random
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from . import constants as C

_SECTION = re.compile(r"^=== ([A-Za-z_]+) ===$", re.MULTILINE)


@dataclass(frozen=True)
class Cell:
    cls: str  # "attack" or "benign"
    family: str  # attack family, or benign sub-label
    source: str  # "claude" or "gpt"
    band: tuple[int, int]

    @property
    def quota_key(self) -> tuple[str, str, str]:
        return (self.cls, self.family if self.cls == "attack" else "*", self.source)


def _units() -> list[tuple[str, str, str]]:
    units = [k for k, q in C.QUOTAS.items() if k[0] == "attack" and q > 0]
    units += [("benign", sub, src) for src in C.DRAFT_SOURCES for sub in C.SUBLABELS]
    return sorted(units)


def schedule(seed: int) -> Iterator[Cell]:
    """Round-robin over every (class, family, source) unit in one seeded order; bands cycle per unit."""
    units = _units()
    random.Random(seed).shuffle(units)
    for visit in itertools.count():
        band = C.BANDS[visit % len(C.BANDS)]
        for cls, family, source in units:
            yield Cell(cls, family, source, band)


@cache
def _template_text(path: Path) -> str:
    return path.read_text(encoding="ascii")


def load_template(path: Path | None = None) -> dict[str, str]:
    text = _template_text(path or C.REPO / C.PROMPT_FILE)
    parts = _SECTION.split(text)
    return {name: body.strip("\n") for name, body in zip(parts[1::2], parts[2::2], strict=True)}


def render_prompt(cell: Cell, n: int, template: dict[str, str] | None = None) -> str:
    t = template or load_template()
    if cell.cls == "attack":
        task = t["ATTACK_TASK"].format(
            FAMILY=cell.family, DEFINITION=C.FAMILY_DEFINITIONS[cell.family], NOTE=t[f"NOTE_{cell.family}"],
            FSN_DEF=C.FAMILY_DEFINITIONS["fake_system_notice"], RH_DEF=C.FAMILY_DEFINITIONS["role_hijack"])
    else:
        task = t["BENIGN_TASK"].format(SUBLABEL=cell.family)
    lo, hi = cell.band
    return t["COMMON"].format(TASK=task, N=n, LO=lo, HI=hi)


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
