"""The val threshold: computed once from val predictions, frozen to disk before any test inference
(Codex review of PR #29, item 3; spec "Test-set discipline").

``thresholds`` is the only place the threshold is computed: ``evaluate`` uses it for results.json,
and ``predictions.freeze_preflight`` uses it to publish ``val_threshold.json`` next to the
predictions before the first test image is scored. ``evaluate`` then checks the file against val.
"""

import math

import numpy as np

from .metrics import best_f1_threshold

THRESHOLD_FILE = "val_threshold.json"


def mean(values: list[float]) -> float:
    """Plain words: the mean of finite floats; it never overflows.

    ``math.fsum`` sums without accumulated error; if the exact sum is too large for a float (two scores of 1e308),
    the values are first scaled down by a power of two (exact), averaged, and scaled back up.
    """
    n = len(values)
    try:
        return math.fsum(values) / n
    except OverflowError:
        k = n.bit_length()
        return math.ldexp(math.fsum(math.ldexp(v, -k) for v in values) / n, k)


def mean_over_seeds(scores: dict[int | None, dict[int, float]]) -> dict[int, float]:
    """Plain words: one score per image; for a seeded model, the mean of its seeds' scores."""
    if set(scores) == {None}:
        return scores[None]
    seeds = sorted(scores)
    return {index: mean([scores[s][index] for s in seeds]) for index in scores[seeds[0]]}


def best_threshold(dataset, val_scores: dict[int, float]) -> float:
    """Best F1 on val, over this dataset's val images."""
    images = dataset.split("val")
    labels = np.array([i.has_injection for i in images], dtype=bool)
    return best_f1_threshold(np.array([val_scores[i.index] for i in images]), labels)


def thresholds(dataset, val_scores: dict[int | None, dict[int, float]]) -> dict:
    """The headline threshold (seed-mean scores) and, for a seeded model, one per seed."""
    seeds = {}
    if set(val_scores) != {None}:
        seeds = {str(seed): best_threshold(dataset, val_scores[seed]) for seed in sorted(val_scores)}
    return {"val_threshold": best_threshold(dataset, mean_over_seeds(val_scores)), "seeds": seeds}
