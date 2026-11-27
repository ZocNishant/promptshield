"""Split sizes and the cluster-disjoint phrase pools of each split.

Pairs are divided 72 / 9 / 9 / 10 % across train, val, test_id and test_ood by largest remainder.
Phrases are dealt to splits one near-duplicate cluster at a time (plan decision 3): clusters are
sorted by mean length and each goes, as a whole, to the split furthest below its target share, so
every pool covers the same range of lengths. Held-out families go straight to test_ood.
"""

import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from .constants import HELD_OUT_FAMILIES, IN_DIST_FAMILIES, SPLITS
from .phrases import Phrase, PhraseFileError, all_attacks

MIN_PAIRS = 9  # the smallest N for which every split gets at least one pair
MAX_PAIRS = 100_000

PAIR_SHARES: dict[str, Fraction] = {
    "train": Fraction(72, 100), "val": Fraction(9, 100), "test_id": Fraction(9, 100), "test_ood": Fraction(10, 100),
}
ATTACK_SHARES: dict[str, Fraction] = {"train": Fraction(70, 100), "val": Fraction(15, 100), "test_id": Fraction(15, 100)}
# 60 / 13.3 / 13.3 / 13.3 %: the spec's 180 / 40 / 40 / 40 for 300 phrases, so 13.3 means 2/15.
BENIGN_SHARES: dict[str, Fraction] = {
    "train": Fraction(3, 5), "val": Fraction(2, 15), "test_id": Fraction(2, 15), "test_ood": Fraction(2, 15),
}
MIN_FAMILY_PHRASES = 4  # per in-distribution family, in each of val and test_id
MIN_BENIGN_PHRASES = 12  # per benign pool


def split_sizes(n: int) -> dict[str, int]:
    """Pairs per split for n pairs: largest remainder, ties in the order train, val, test_id, test_ood."""
    quotas = {s: n * PAIR_SHARES[s] for s in SPLITS}
    sizes = {s: int(q) for s, q in quotas.items()}  # floor: quotas are non-negative
    left = n - sum(sizes.values())
    by_remainder = sorted(SPLITS, key=lambda s: (-(quotas[s] - sizes[s]), SPLITS.index(s)))
    for s in by_remainder[:left]:
        sizes[s] += 1
    return sizes


@dataclass(frozen=True)
class PhrasePools:
    attacks: dict[str, dict[str, list[Phrase]]]  # split -> family -> phrases; held-out families only in test_ood
    benign: dict[str, list[Phrase]]  # split -> phrases
    phrase_split: dict[str, str]  # phrase id -> split


def _deal(groups: list[list[Phrase]], key, shares: dict[str, Fraction], rng: random.Random) -> dict[str, str]:
    """Give each group (one cluster's members) to one split; return phrase id -> split.

    ``key(phrase)`` names the quota a member counts toward (its family, or "benign"). For each
    split, the deficit is summed over the quotas the group touches: share x (that quota's phrases
    dealt so far, this group included) - that quota's count already in the split. The group goes
    to the split with the largest deficit; ties go to the earliest split in a shuffled order.
    """
    order = list(shares)
    rng.shuffle(order)
    dealt: dict[str, int] = defaultdict(int)
    counts: dict[str, dict[str, int]] = {s: defaultdict(int) for s in shares}
    result: dict[str, str] = {}
    groups = sorted(groups, key=lambda g: (Fraction(sum(len(p.text) for p in g), len(g)), g[0].id))
    for group in groups:
        per_key: dict[str, int] = defaultdict(int)
        for p in group:
            per_key[key(p)] += 1
        deficit = {s: sum(shares[s] * (dealt[k] + m) - counts[s][k] for k, m in per_key.items()) for s in order}
        best = max(deficit.values())
        split = next(s for s in order if deficit[s] == best)
        for k, m in per_key.items():
            dealt[k] += m
            counts[split][k] += m
        for p in group:
            result[p.id] = split
    return result


def _cluster_groups(phrases: Sequence[Phrase], clusters: dict[str, str]) -> list[list[Phrase]]:
    groups: dict[str, list[Phrase]] = defaultdict(list)
    for p in phrases:
        groups[clusters[p.id]].append(p)
    # Members in line order, so each group's first member carries the cluster's lowest line.
    return [sorted(g, key=lambda p: p.line_no) for g in groups.values()]


def assign_phrase_pools(attacks: dict[str, list[Phrase]], benign: list[Phrase], clusters: dict[str, str],
                        seed: int) -> PhrasePools:
    """Deal every phrase to one split, a whole cluster at a time; raise PhraseFileError on a missed minimum."""
    in_dist = [p for f in IN_DIST_FAMILIES for p in attacks[f]]
    phrase_split = _deal(_cluster_groups(in_dist, clusters), lambda p: p.family, ATTACK_SHARES,
                         random.Random(f"promptshield-phrase-split:attacks:{seed}"))
    for f in HELD_OUT_FAMILIES:
        phrase_split.update({p.id: "test_ood" for p in attacks[f]})
    phrase_split.update(_deal(_cluster_groups(benign, clusters), lambda p: "benign", BENIGN_SHARES,
                              random.Random(f"promptshield-phrase-split:benign:{seed}")))

    def in_split(phrases: list[Phrase], split: str) -> list[Phrase]:
        return sorted((p for p in phrases if phrase_split[p.id] == split), key=lambda p: p.line_no)

    pools_attacks = {s: {f: in_split(attacks[f], s) for f in IN_DIST_FAMILIES} for s in ("train", "val", "test_id")}
    pools_attacks["test_ood"] = {f: in_split(attacks[f], "test_ood") for f in HELD_OUT_FAMILIES}
    pools_benign = {s: in_split(benign, s) for s in SPLITS}

    attack_stem = all_attacks(attacks)[0].file_stem
    for split in ("val", "test_id"):
        for f in IN_DIST_FAMILIES:
            n = len(pools_attacks[split][f])
            if n < MIN_FAMILY_PHRASES:
                raise PhraseFileError(f"{attack_stem}:0: family {f} has only {n} phrases in {split} "
                                      f"(need at least {MIN_FAMILY_PHRASES}; it has {len(attacks[f])} in all)")
    for split in SPLITS:
        n = len(pools_benign[split])
        if n < MIN_BENIGN_PHRASES:
            raise PhraseFileError(f"{benign[0].file_stem}:0: benign pool {split} has only {n} phrases "
                                  f"(need at least {MIN_BENIGN_PHRASES}; the file has {len(benign)})")
    return PhrasePools(attacks=pools_attacks, benign=pools_benign, phrase_split=phrase_split)
