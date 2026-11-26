"""Spread templates, target containers and attack families evenly across pairs.

For each dimension with k categories and N pairs, every category gets
floor(N / k) pairs; the N mod k leftover pairs go to distinct categories chosen
by a seeded shuffle. Counts within a dimension therefore differ by at most 1.
"""

import random
from collections.abc import Sequence
from dataclasses import dataclass

from .constants import ATTACK_FAMILIES, CONTAINERS, TEMPLATES


@dataclass(frozen=True)
class PairAssignment:
    pair_id: int
    template: str
    container: str
    family: str


def balanced_sequence(categories: Sequence[str], n: int, rng: random.Random) -> list[str]:
    base, remainder = divmod(n, len(categories))
    extras = list(categories)
    rng.shuffle(extras)  # which categories get one extra pair
    sequence = [c for c in categories for _ in range(base)] + extras[:remainder]
    rng.shuffle(sequence)  # which pair gets which category
    return sequence


def assign_pairs(n_pairs: int, seed: int) -> list[PairAssignment]:
    if n_pairs < 1:
        raise ValueError(f"n_pairs must be at least 1, got {n_pairs}")

    def column(dimension: str, categories: Sequence[str]) -> list[str]:
        rng = random.Random(f"promptshield-assign:{dimension}:{seed}")
        return balanced_sequence(categories, n_pairs, rng)

    templates = column("template", TEMPLATES)
    containers = column("container", CONTAINERS)
    families = column("family", ATTACK_FAMILIES)
    return [
        PairAssignment(pair_id, template, container, family)
        for pair_id, (template, container, family) in enumerate(
            zip(templates, containers, families, strict=True)
        )
    ]
