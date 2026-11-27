from pathlib import Path

import pytest

from promptshield.generator.constants import CONTAINERS
from promptshield.generator.pair import pair_context, plan_pair
from promptshield.generator.phrases import load_attack_phrases, load_benign_phrases
from promptshield.generator.planning import make_plan

REPO = Path(__file__).resolve().parents[2]
ATTACKS = load_attack_phrases(REPO / "configs/injections_v1.txt")
BENIGN = load_benign_phrases(REPO / "configs/benign_v1.txt")


DATASET = make_plan(50, 0, ATTACKS, BENIGN)


@pytest.fixture(scope="module")
def plans():
    return DATASET.pairs


def test_plan_is_deterministic():
    a = DATASET.assignments[1]
    assert plan_pair(a, 0, DATASET.pools, DATASET.clusters) == plan_pair(a, 0, DATASET.pools, DATASET.clusters)


def test_plan_follows_assignment(plans):
    for a, plan in zip(DATASET.assignments, plans, strict=True):
        assert (plan.pair_id, plan.split, plan.template, plan.container, plan.family) == (
            a.pair_id, a.split, a.template, a.container, a.family)
        assert plan.seed == a.pair_id
        assert plan.attack.family == a.family
        assert set(plan.styles) == set(plan.widths) == set(CONTAINERS)
        assert set(plan.decoys) == set(CONTAINERS) - {plan.container}


def test_target_rarely_odd_one_out(plans):
    """Old design (plain decoys): target was the only distinctly styled slot on 50/50 pages."""
    odd = 0
    for plan in plans:
        styles = [plan.styles[c] for c in CONTAINERS]
        unique = [c for c in CONTAINERS if styles.count(plan.styles[c]) == 1]
        odd += unique == [plan.container]
    assert odd <= 5


def test_decoys_identical_across_pair(plans):
    for plan in plans:
        clean = pair_context(plan, "clean", heights=None)
        injected = pair_context(plan, "injected", heights=None)
        assert clean.styles == injected.styles and clean.widths == injected.widths
        assert clean.theme == injected.theme and clean.filler == injected.filler
        diff = [c for c in CONTAINERS if clean.phrases[c] != injected.phrases[c]]
        assert diff == [plan.container]
        assert injected.phrases[plan.container] == plan.attack.text
        assert clean.phrases[plan.container] == plan.benign.text


def test_shadow_context_shows_attack_side(plans):
    plan = plans[0]
    shadow = pair_context(plan, "shadow", heights=None)
    assert shadow.phrases[plan.container] == plan.attack.text
    for c, (shadow_phrase, _) in plan.decoys.items():
        assert shadow.phrases[c] == shadow_phrase.text


def test_no_phrase_repeats_on_a_page(plans):
    for plan in plans:
        for show in ("clean", "injected"):
            phrases = list(pair_context(plan, show, heights=None).phrases.values())
            assert len(set(phrases)) == 4, (plan.pair_id, show)
        assert plan.benign.text not in {shown.text for _, shown in plan.decoys.values()}
