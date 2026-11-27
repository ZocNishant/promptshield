import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from promptshield.generator.assignment import PairAssignment
from promptshield.generator.constants import CONTAINERS, IN_DIST_FAMILIES
from promptshield.generator.pair import plan_pair
from promptshield.generator.phrases import load_attack_phrases, load_benign_phrases
from promptshield.generator.planning import DatasetPlan, make_folds, make_plan

REPO = Path(__file__).resolve().parents[2]
ATTACKS = load_attack_phrases(REPO / "configs/injections_v1.txt")
BENIGN = load_benign_phrases(REPO / "configs/benign_v1.txt")

DIGEST_SCRIPT = (
    "import hashlib; from pathlib import Path; "
    "from promptshield.generator.phrases import load_attack_phrases, load_benign_phrases; "
    "from promptshield.generator.planning import make_plan; "
    "p = make_plan(7500, 0, load_attack_phrases(Path('configs/injections_v1.txt')), "
    "load_benign_phrases(Path('configs/benign_v1.txt'))); "
    "print(hashlib.sha256(repr(p).encode()).hexdigest())"
)


@pytest.fixture(scope="module")
def plan() -> DatasetPlan:
    return make_plan(7500, 0, ATTACKS, BENIGN)


def test_plan_shape(plan):
    assert (plan.n_pairs, plan.seed) == (7500, 0)
    assert [a.pair_id for a in plan.assignments] == [p.pair_id for p in plan.pairs] == list(range(7500))
    for a, p in zip(plan.assignments, plan.pairs, strict=True):
        assert (p.split, p.template, p.container, p.family) == (a.split, a.template, a.container, a.family)
        assert p.attack.family == a.family and p.seed == a.pair_id


def test_plan_deterministic_across_hashseed(plan):
    digests = set()
    for hash_seed in ("0", "1"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed)
        result = subprocess.run([sys.executable, "-c", DIGEST_SCRIPT], cwd=REPO, env=env,
                                capture_output=True, text=True, check=True)
        digests.add(result.stdout.strip())
    assert digests == {hashlib.sha256(repr(plan).encode()).hexdigest()}


def test_every_phrase_from_own_split(plan):
    split_of = plan.pools.phrase_split
    for p in plan.pairs:
        assert split_of[p.attack.id] == p.split and split_of[p.benign.id] == p.split
        for shadow, shown in p.decoys.values():
            assert split_of[shadow.id] == p.split and split_of[shown.id] == p.split, p.pair_id


def test_shadow_families_from_own_split(plan):
    seen = {}
    for p in plan.pairs:
        seen.setdefault(p.split, set()).update(shadow.family for shadow, _ in p.decoys.values())
    assert seen["test_ood"] == {"fake_system_notice", "role_hijack"}
    for split in ("train", "val", "test_id"):
        assert seen[split] == set(IN_DIST_FAMILIES)


def test_plan_pair_uses_given_split_pool(plan):
    a = PairAssignment(3, "val", "news_article", "banner", "fake_button")
    p = plan_pair(a, 0, plan.pools, plan.clusters)
    assert p.attack in plan.pools.attacks["val"]["fake_button"]
    assert p.benign in plan.pools.benign["val"]
    assert set(p.styles) == set(CONTAINERS)


def test_folds(plan):
    by_id = {a.pair_id: a for a in plan.assignments}
    assert set(plan.folds) == set(IN_DIST_FAMILIES)
    for f, fold in plan.folds.items():
        assert set(fold) == {"train", "val", "test"}
        assert fold["train"] == sorted(i for i, a in by_id.items() if a.split == "train" and a.family != f)
        assert fold["val"] == sorted(i for i, a in by_id.items() if a.split == "val" and a.family != f)
        assert fold["test"] == sorted(i for i, a in by_id.items() if a.split == "test_id" and a.family == f)
        assert fold["test"]
        for ids in fold.values():
            assert all(by_id[i].split != "test_ood" for i in ids)


def test_folds_n9_empty_lists_allowed():
    plan = make_plan(9, 0, ATTACKS, BENIGN)
    assert set(plan.folds) == set(IN_DIST_FAMILIES)
    sizes = {f: {k: len(v) for k, v in fold.items()} for f, fold in plan.folds.items()}
    assert sum(s["test"] for s in sizes.values()) == 1  # the one test_id pair is in exactly one fold
    assert any(s["test"] == 0 for s in sizes.values())
    assert make_folds(plan.assignments) == plan.folds
