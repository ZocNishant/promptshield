"""The whole dataset plan, decided without a browser: phrase pools, assignments, pair plans and folds."""

from dataclasses import dataclass

from .assignment import PairAssignment, assign_pairs
from .clusters import cluster_phrases
from .constants import IN_DIST_FAMILIES
from .pair import PairPlan, plan_pair
from .phrases import Phrase, all_attacks
from .splits import PhrasePools, assign_phrase_pools


@dataclass(frozen=True)
class DatasetPlan:
    n_pairs: int
    seed: int
    assignments: list[PairAssignment]
    pairs: list[PairPlan]
    pools: PhrasePools
    clusters: dict[str, str]  # phrase id -> cluster id
    folds: dict[str, dict[str, list[int]]]  # family -> train / val / test pair_ids


def make_folds(assignments: list[PairAssignment]) -> dict[str, dict[str, list[int]]]:
    """Leave-one-family-out: fold f trains and validates without family f and tests on test_id's family f."""
    folds = {}
    for f in IN_DIST_FAMILIES:
        folds[f] = {
            "train": [a.pair_id for a in assignments if a.split == "train" and a.family != f],
            "val": [a.pair_id for a in assignments if a.split == "val" and a.family != f],
            "test": [a.pair_id for a in assignments if a.split == "test_id" and a.family == f],
        }
    return folds


def make_plan(n_pairs: int, seed: int, attacks: dict[str, list[Phrase]], benign: list[Phrase]) -> DatasetPlan:
    clusters = cluster_phrases(all_attacks(attacks)) | cluster_phrases(benign)
    pools = assign_phrase_pools(attacks, benign, clusters, seed)
    assignments = assign_pairs(n_pairs, seed)
    pairs = [plan_pair(a, seed, pools, clusters) for a in assignments]
    return DatasetPlan(n_pairs=n_pairs, seed=seed, assignments=assignments, pairs=pairs, pools=pools,
                       clusters=clusters, folds=make_folds(assignments))
