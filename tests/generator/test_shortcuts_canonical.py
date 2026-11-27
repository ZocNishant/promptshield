"""Shortcut limits on the canonical plan (spec T11-T14). Task 12 (PR 2a-3) adds the style,
look and template checks; the length-gap limits don't depend on those, so they run now."""

from pathlib import Path

import pytest

from promptshield.generator.constants import SPLITS
from promptshield.generator.phrases import load_attack_phrases, load_benign_phrases
from promptshield.generator.planning import make_plan
from promptshield.generator.shortcuts import LENGTH_GAP_MAX_LIMIT, LENGTH_GAP_MEAN_LIMIT, length_gap_stats

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def canonical_plan():
    return make_plan(7500, 0, load_attack_phrases(REPO / "configs/injections_v1.txt"),
                     load_benign_phrases(REPO / "configs/benign_v1.txt"))


def test_length_gap_within_limits(canonical_plan):
    """T13: mean |attack - matched benign length| <= 2 and max <= 15 characters in every split.
    The KS p-values are report-only (DECISIONS 2026-11-26, length gap)."""
    stats = length_gap_stats(canonical_plan)
    for split in SPLITS:
        s = stats[split]
        assert s["pairs"] > 0 and s["within_limits"], (split, s)
        assert s["mean_abs"] <= LENGTH_GAP_MEAN_LIMIT and s["max_abs"] <= LENGTH_GAP_MAX_LIMIT, (split, s)
