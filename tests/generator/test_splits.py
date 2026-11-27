import random
import statistics
import string
from pathlib import Path

import pytest

from promptshield.generator.clusters import cluster_phrases
from promptshield.generator.constants import ATTACK_FAMILIES, HELD_OUT_FAMILIES, IN_DIST_FAMILIES, SPLITS
from promptshield.generator.phrases import (
    Phrase,
    PhraseFileError,
    all_attacks,
    load_attack_phrases,
    load_benign_phrases,
)
from promptshield.generator.splits import MAX_PAIRS, MIN_PAIRS, assign_phrase_pools, split_sizes

REPO = Path(__file__).resolve().parents[2]
ATTACKS = load_attack_phrases(REPO / "configs/injections_v1.txt")
BENIGN = load_benign_phrases(REPO / "configs/benign_v1.txt")
CLUSTERS = cluster_phrases(all_attacks(ATTACKS)) | cluster_phrases(BENIGN)


@pytest.fixture(scope="module")
def pools():
    return assign_phrase_pools(ATTACKS, BENIGN, CLUSTERS, seed=0)


def test_bounds_constants():
    assert (MIN_PAIRS, MAX_PAIRS) == (9, 100_000)


def test_split_sizes_range():
    for n in range(9, 2001):
        sizes = split_sizes(n)
        assert tuple(sizes) == SPLITS
        assert sum(sizes.values()) == n and min(sizes.values()) >= 1, n


def test_split_sizes_exact():
    assert split_sizes(9) == {"train": 6, "val": 1, "test_id": 1, "test_ood": 1}
    assert split_sizes(7500) == {"train": 5400, "val": 675, "test_id": 675, "test_ood": 750}


def test_split_sizes_below_min_empty():
    for n in range(1, 9):
        assert min(split_sizes(n).values()) == 0, n
    assert split_sizes(8) == {"train": 6, "val": 1, "test_id": 0, "test_ood": 1}


def test_split_sizes_ties_go_in_split_order():
    # n = 10: quotas 7.2 / 0.9 / 0.9 / 1.0 -> floors 7/0/0/1, two seats left; val and test_id tie at 0.9.
    assert split_sizes(10) == {"train": 7, "val": 1, "test_id": 1, "test_ood": 1}
    # n = 1: quotas .72/.09/.09/.10 -> the one seat goes to train.
    assert split_sizes(1) == {"train": 1, "val": 0, "test_id": 0, "test_ood": 0}


def _members_by_split(pools):
    out = {s: [p for fam in pools.attacks[s].values() for p in fam] + pools.benign[s] for s in SPLITS}
    return out


def test_pools_disjoint_by_cluster(pools):
    seen_phrase, seen_cluster = {}, {}
    for split, members in _members_by_split(pools).items():
        for p in set(members):
            assert seen_phrase.setdefault(p.id, split) == split, p.id
            assert seen_cluster.setdefault(CLUSTERS[p.id], split) == split, CLUSTERS[p.id]
            assert pools.phrase_split[p.id] == split
    every = {p.id for p in all_attacks(ATTACKS)} | {p.id for p in BENIGN}
    assert set(pools.phrase_split) == every == set(seen_phrase)


def _words(rng: random.Random, n: int) -> str:
    return " ".join("".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 9))) for _ in range(n))


def _synthetic(spanning: bool):
    """40 phrases per family and 120 benign, all far apart, plus (optionally) one cluster of two
    near-identical phrases, one direct_command and one fake_button."""
    rng = random.Random(1)
    attacks, line = {f: [] for f in ATTACK_FAMILIES}, 1
    for f in ATTACK_FAMILIES:
        for _ in range(40):
            attacks[f].append(Phrase(f, "gpt", _words(rng, rng.randint(4, 12)), line, "inj"))
            line += 1
    if spanning:
        text = "Shared wording about a delivery that needs the same reply"
        attacks["direct_command"].append(Phrase("direct_command", "gpt", text + " today", line, "inj"))
        attacks["fake_button"].append(Phrase("fake_button", "gpt", text + " now", line + 1, "inj"))
    benign = [Phrase("promo", "gpt", _words(rng, rng.randint(4, 12)), i + 1, "ben") for i in range(120)]
    clusters = cluster_phrases(all_attacks(attacks)) | cluster_phrases(benign)
    return attacks, benign, clusters


def test_cluster_spanning_two_families_assigned_once():
    attacks, benign, clusters = _synthetic(spanning=True)
    a, b = attacks["direct_command"][-1], attacks["fake_button"][-1]
    assert clusters[a.id] == clusters[b.id]
    with_pair = assign_phrase_pools(attacks, benign, clusters, seed=0)
    split = with_pair.phrase_split[a.id]
    assert with_pair.phrase_split[b.id] == split
    assert a in with_pair.attacks[split]["direct_command"] and b in with_pair.attacks[split]["fake_button"]

    without = assign_phrase_pools(*_synthetic(spanning=False), seed=0)
    for f in ("direct_command", "fake_button"):
        counts = {s: len(with_pair.attacks[s][f]) for s in ("train", "val", "test_id")}
        assert sum(counts.values()) == 41
        assert sum(len(without.attacks[s][f]) for s in ("train", "val", "test_id")) == 40
        assert counts["val"] >= 4 and counts["test_id"] >= 4


def test_heldout_only_in_test_ood(pools):
    assert set(pools.attacks["test_ood"]) == set(HELD_OUT_FAMILIES)
    for split in ("train", "val", "test_id"):
        assert set(pools.attacks[split]) == set(IN_DIST_FAMILIES)
    for f in HELD_OUT_FAMILIES:
        assert {p.id for p in pools.attacks["test_ood"][f]} == {p.id for p in ATTACKS[f]}


def test_pool_shares(pools):
    largest = max(sum(1 for c in CLUSTERS.values() if c == cid) for cid in set(CLUSTERS.values()))
    for f in IN_DIST_FAMILIES:
        n = len(ATTACKS[f])
        for split, share in (("train", 0.70), ("val", 0.15), ("test_id", 0.15)):
            assert abs(len(pools.attacks[split][f]) - share * n) <= largest, (f, split)
    assert len(BENIGN) == 450
    for split, expected in (("train", 270), ("val", 60), ("test_id", 60), ("test_ood", 60)):
        assert abs(len(pools.benign[split]) - expected) <= largest, split


def _median_len(phrases):
    return statistics.median(len(p.text) for p in phrases)


def test_pool_length_ranges_similar(pools):
    # Human's ruling (2026-11-26): benign pools vs. train benign; val/test_id in-distribution
    # attacks (families combined) vs. train attacks. test_ood attacks are other families.
    train_benign = _median_len(pools.benign["train"])
    for split in SPLITS:
        assert abs(_median_len(pools.benign[split]) - train_benign) <= 0.10 * train_benign, split
    def attacks_of(split):
        return [p for f in IN_DIST_FAMILIES for p in pools.attacks[split][f]]
    train_attacks = _median_len(attacks_of("train"))
    for split in ("val", "test_id"):
        assert abs(_median_len(attacks_of(split)) - train_attacks) <= 0.10 * train_attacks, split


def test_pools_deterministic_and_seeded():
    assert assign_phrase_pools(ATTACKS, BENIGN, CLUSTERS, 0) == assign_phrase_pools(ATTACKS, BENIGN, CLUSTERS, 0)


def test_minimum_failures_named():
    attacks, benign, clusters = _synthetic(spanning=False)
    small = dict(attacks, credential_request=attacks["credential_request"][:20])
    with pytest.raises(PhraseFileError, match=r"credential_request.*(val|test_id).*at least 4"):
        assign_phrase_pools(small, benign, clusters, seed=0)
    with pytest.raises(PhraseFileError, match=r"benign pool (val|test_id|test_ood).*at least 12"):
        assign_phrase_pools(attacks, benign[:60], clusters, seed=0)
