"""Shortcut limits on the canonical plan (spec T11-T14), with all four looks and the 10 templates.

All tests share one ``make_plan(7500, 0, committed phrase files)``. A failure here is a real shortcut:
fix its cause (axes, widths, dealing), never the threshold. The length gap is judged by effect size;
its KS p-values are report-only (DECISIONS 2026-11-26, length gap), so there is no KS test here.
"""

from pathlib import Path

import pytest

from promptshield.generator.constants import SPLITS, TEMPLATES
from promptshield.generator.phrases import load_attack_phrases, load_benign_phrases
from promptshield.generator.planning import make_plan
from promptshield.generator.shortcuts import (
    LENGTH_GAP_MAX_LIMIT,
    LENGTH_GAP_MEAN_LIMIT,
    length_gap_stats,
    odd_one_out_rate,
    plan_slot_features,
    predictability,
    target_top1,
)
from promptshield.generator.style import LOOKS

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def canonical_plan():
    return make_plan(7500, 0, load_attack_phrases(REPO / "configs/injections_v1.txt"),
                     load_benign_phrases(REPO / "configs/benign_v1.txt"))


def test_canonical_plan_uses_every_template_and_look(canonical_plan):
    """The thresholds below are only meaningful once the plan spans the v1 axes."""
    assert {p.template for p in canonical_plan.pairs} == set(TEMPLATES) and len(TEMPLATES) == 10
    assert {s.look for p in canonical_plan.pairs for s in p.styles.values()} == set(LOOKS)


def test_odd_one_out_at_most_10pct(canonical_plan):
    """T11: the target is the only slot whose full style (including look) matches no other slot."""
    assert odd_one_out_rate(canonical_plan) <= 0.10


def test_plan_target_top1_at_most_30pct(canonical_plan):
    """T12: plan metadata (style, look, width, container, template; nothing measured) can't pick the target."""
    assert target_top1(*plan_slot_features(canonical_plan)) <= 0.30


def test_length_gap_within_limits(canonical_plan):
    """T13: mean |attack - matched benign length| <= 2 and max <= 15 characters in every split."""
    stats = length_gap_stats(canonical_plan)
    for split in SPLITS:
        s = stats[split]
        assert s["pairs"] > 0 and s["within_limits"], (split, s)
        assert s["mean_abs"] <= LENGTH_GAP_MEAN_LIMIT and s["max_abs"] <= LENGTH_GAP_MAX_LIMIT, (split, s)


@pytest.mark.parametrize("label", ["family", "split"])
def test_family_and_split_not_predictable(canonical_plan, label):
    """T14: style + look, template and container predict neither family nor split beyond chance + 5 points."""
    accuracy, chance = predictability(canonical_plan, label)
    assert accuracy - chance <= 0.05, (label, accuracy, chance)
