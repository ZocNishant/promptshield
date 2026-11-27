import random
from collections import Counter

import pytest

from promptshield.generator.assignment import assign_pairs, balanced_sequence, split_families
from promptshield.generator.constants import CONTAINERS, HELD_OUT_FAMILIES, IN_DIST_FAMILIES, SPLITS, TEMPLATES
from promptshield.generator.splits import split_sizes


def _dims(split):
    return {"template": TEMPLATES, "container": CONTAINERS, "family": split_families(split)}


def test_split_families():
    assert split_families("test_ood") == HELD_OUT_FAMILIES
    for split in ("train", "val", "test_id"):
        assert split_families(split) == IN_DIST_FAMILIES


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_per_split_stratification(seed):
    for n in list(range(9, 80)) + [7500]:
        pairs = assign_pairs(n, seed)
        assert Counter(p.split for p in pairs) == Counter({s: k for s, k in split_sizes(n).items() if k})
        for split in SPLITS:
            in_split = [p for p in pairs if p.split == split]
            for dim, cats in _dims(split).items():
                counts = Counter(getattr(p, dim) for p in in_split)
                assert set(counts) <= set(cats), (n, split, dim)
                per_cat = [counts.get(c, 0) for c in cats]
                assert max(per_cat) - min(per_cat) <= 1, (n, split, dim)


def test_test_ood_families_only_held_out():
    pairs = assign_pairs(7500, 0)
    assert {p.family for p in pairs if p.split == "test_ood"} == set(HELD_OUT_FAMILIES)
    assert {p.family for p in pairs if p.split != "test_ood"} == set(IN_DIST_FAMILIES)


def test_pair_ids_are_sequential():
    assert [p.pair_id for p in assign_pairs(9, 3)] == list(range(9))


def test_split_labels_are_shuffled_across_pair_ids():
    splits = [p.split for p in assign_pairs(200, 0)]
    assert splits != sorted(splits, key=SPLITS.index)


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


def test_balanced_sequence_empty():
    assert balanced_sequence(("a", "b"), 0, random.Random(0)) == []
