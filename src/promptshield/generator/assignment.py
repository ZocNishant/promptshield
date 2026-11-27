"""Give every pair a split, then spread templates, target containers and families evenly within each split.

Split labels (counts from ``split_sizes``) are shuffled across pair_ids 0..N-1. Within a split, each
dimension with k categories gives every category floor(n / k) of the split's n pairs; the n mod k
leftovers go to distinct categories chosen by a seeded shuffle, so counts differ by at most 1.
test_ood pairs use the held-out families; the other splits use the in-distribution families.
"""

import random
from collections.abc import Sequence
from dataclasses import dataclass

from .constants import CONTAINERS, HELD_OUT_FAMILIES, IN_DIST_FAMILIES, SPLITS, TEMPLATES
from .splits import split_sizes


@dataclass(frozen=True)
class PairAssignment:
    pair_id: int
    split: str
    template: str
    container: str
    family: str


def split_families(split: str) -> tuple[str, ...]:
    """The attack families a split's pairs (and their shadow attacks) come from."""
    return HELD_OUT_FAMILIES if split == "test_ood" else IN_DIST_FAMILIES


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

    sizes = split_sizes(n_pairs)
    labels = [s for s in SPLITS for _ in range(sizes[s])]
    random.Random(f"promptshield-assign:split:{seed}").shuffle(labels)

    assignments: dict[int, PairAssignment] = {}
    for split in SPLITS:
        ids = [i for i, label in enumerate(labels) if label == split]  # this split's pairs, in pair_id order

        def column(dimension: str, categories: Sequence[str], split: str = split, n: int = len(ids)) -> list[str]:
            return balanced_sequence(categories, n, random.Random(f"promptshield-assign:{split}:{dimension}:{seed}"))

        columns = zip(column("template", TEMPLATES), column("container", CONTAINERS),
                      column("family", split_families(split)), strict=True)
        for pair_id, (template, container, family) in zip(ids, columns, strict=True):
            assignments[pair_id] = PairAssignment(pair_id, split, template, container, family)
    return [assignments[i] for i in range(n_pairs)]
