import random
from collections import Counter

import pytest

from promptshield.generator.assignment import assign_pairs, balanced_sequence
from promptshield.generator.constants import ATTACK_FAMILIES, CONTAINERS, TEMPLATES

DIMS = {"template": TEMPLATES, "container": CONTAINERS, "family": ATTACK_FAMILIES}


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_counts_differ_by_at_most_one_for_any_n(seed):
    for n in range(1, 61):
        pairs = assign_pairs(n, seed)
        for dim, cats in DIMS.items():
            counts = Counter(getattr(p, dim) for p in pairs)
            per_cat = [counts.get(c, 0) for c in cats]
            assert sum(per_cat) == n and max(per_cat) - min(per_cat) <= 1, (n, dim)


def test_exact_counts_at_50():
    pairs = assign_pairs(50, 0)
    assert sorted(Counter(p.template for p in pairs).values()) == [10] * 5
    assert sorted(Counter(p.container for p in pairs).values()) == [12, 12, 13, 13]
    per_family, extra = divmod(50, len(ATTACK_FAMILIES))
    expected = [per_family] * (len(ATTACK_FAMILIES) - extra) + [per_family + 1] * extra
    assert sorted(Counter(p.family for p in pairs).values()) == expected


def test_pair_ids_are_sequential():
    assert [p.pair_id for p in assign_pairs(9, 3)] == list(range(9))


def test_same_seed_same_assignment():
    assert assign_pairs(50, 4) == assign_pairs(50, 4)


def test_different_seed_changes_assignment():
    assert assign_pairs(50, 0) != assign_pairs(50, 1)


@pytest.mark.parametrize("n", [0, -1])
def test_rejects_non_positive_pairs(n):
    with pytest.raises(ValueError):
        assign_pairs(n, 0)


def test_balanced_sequence_uses_only_given_categories():
    seq = balanced_sequence(("a", "b", "c"), 7, random.Random(0))
    assert len(seq) == 7 and set(seq) <= {"a", "b", "c"}
