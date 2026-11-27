"""Browser-free shortcut statistics on a dataset plan (spec "Shortcut audit"; tests T11-T14).

Nothing here uses a measured quantity: slot height, line count and slack exist only after
Chromium renders, and are checked by ``audit_rendered`` instead. Task 12 applies the thresholds
to the canonical plan; this module only computes the numbers.

The length gap is judged by effect size, not by a KS test (DECISIONS 2026-11-26, length gap):
in every split the mean |attack - matched benign length| is at most 2 characters and the
largest at most 15. The KS statistics are still computed and reported, but never decide.
"""

from itertools import combinations

import numpy as np
from scipy.stats import ks_2samp
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from .audit import cv_folds, linear_model
from .constants import CONTAINERS, SPLITS, TEMPLATES
from .planning import DatasetPlan
from .style import COLOR_PAIRS, FONT_FAMILIES, FONT_SIZES_PX, FONT_WEIGHTS, LOOKS, Style

# One-hot style axes (including the slot look), then width (px), then one-hot container and template.
STYLE_FEATURES: tuple[str, ...] = (
    *(f"font_family={f}" for f in FONT_FAMILIES),
    *(f"font_size_px={s}" for s in FONT_SIZES_PX),
    *(f"font_weight={w}" for w in FONT_WEIGHTS),
    *(f"colors={fg}/{bg}" for fg, bg in COLOR_PAIRS),
    *(f"look={look}" for look in LOOKS),
)
PLAN_SLOT_FEATURES: tuple[str, ...] = (
    *STYLE_FEATURES,
    "width",
    *(f"container={c}" for c in CONTAINERS),
    *(f"template={t}" for t in TEMPLATES),
)


def odd_one_out_rate(plan: DatasetPlan) -> float:
    """Share of pages where the target is the only slot whose style matches no other slot."""
    odd = 0
    for pair in plan.pairs:
        styles = [pair.styles[c] for c in CONTAINERS]
        unique = [c for c in CONTAINERS if styles.count(pair.styles[c]) == 1]
        odd += unique == [pair.container]
    return odd / len(plan.pairs)


def _style_row(style: Style) -> list[float]:
    return [
        *(float(style.font_family == f) for f in FONT_FAMILIES),
        *(float(style.font_size_px == s) for s in FONT_SIZES_PX),
        *(float(style.font_weight == w) for w in FONT_WEIGHTS),
        *(float((style.color, style.background) == pair) for pair in COLOR_PAIRS),
        *(float(style.look == look) for look in LOOKS),
    ]


def plan_slot_features(plan: DatasetPlan) -> tuple[list[list[float]], list[int], list[int]]:
    """One row per slot (4 per page, in CONTAINERS order): (rows, is_target, pair_id of each row)."""
    rows, is_target, groups = [], [], []
    for pair in plan.pairs:
        for c in CONTAINERS:
            rows.append([
                *_style_row(pair.styles[c]),
                float(pair.widths[c]),
                *(float(c == x) for x in CONTAINERS),
                *(float(pair.template == t) for t in TEMPLATES),
            ])
            is_target.append(int(c == pair.container))
            groups.append(pair.pair_id)
    return rows, is_target, groups


def target_top1(rows, is_target, groups) -> float:
    """How often a model picks the target out of its page's slots (plan decision 7).

    A logistic regression scores every slot as target or not, under 5-fold CV grouped by page,
    so a page is never in both training and testing. On each test page the highest-scoring slot
    is the guess (ties: the first slot in row order). Chance is 1 / slots per page.
    """
    X, y, groups = np.asarray(rows, dtype=float), np.asarray(is_target, dtype=int), np.asarray(groups)
    correct = pages = 0
    with threadpool_limits(limits=1):
        for train, test in cv_folds(X, y, groups):
            model = clone(linear_model(intercept=True)).fit(X[train], y[train])
            scores = model.decision_function(X[test])
            for page in np.unique(groups[test]):
                on_page = groups[test] == page
                guess = np.argmax(scores[on_page])
                correct += int(y[test][on_page][guess] == 1)
                pages += 1
    return correct / pages


LENGTH_GAP_MEAN_LIMIT = 2.0  # characters, mean |gap| per split
LENGTH_GAP_MAX_LIMIT = 15  # characters, largest |gap| per split
DECIMALS = 6


def _gaps(plan: DatasetPlan) -> dict[str, list[int]]:
    """Per split: attack length minus its matched benign's length, for every pair."""
    return {s: [len(p.attack.text) - len(p.benign.text) for p in plan.pairs if p.split == s] for s in SPLITS}


def length_gap_ks(plan: DatasetPlan) -> dict[tuple[str, str], float]:
    """Two-sample KS p-value of the attack - benign length gap, for every pair of splits (report only)."""
    gaps = _gaps(plan)
    return {(a, b): float(ks_2samp(gaps[a], gaps[b]).pvalue) for a, b in combinations(SPLITS, 2)}


def length_gap_stats(plan: DatasetPlan) -> dict[str, dict]:
    """Per split: pair count, mean and max |gap|, and whether both are within the limits.
    A split with no pairs has no gaps (``None``) and is within the limits."""
    stats = {}
    for split, gaps in _gaps(plan).items():
        if not gaps:
            stats[split] = {"pairs": 0, "mean_abs": None, "max_abs": None, "within_limits": True}
            continue
        absolute = [abs(g) for g in gaps]
        mean_abs, max_abs = sum(absolute) / len(absolute), max(absolute)
        stats[split] = {
            "pairs": len(gaps),
            "mean_abs": round(mean_abs, DECIMALS),
            "max_abs": max_abs,
            "within_limits": mean_abs <= LENGTH_GAP_MEAN_LIMIT and max_abs <= LENGTH_GAP_MAX_LIMIT,
        }
    return stats


def length_gap_report(plan: DatasetPlan) -> dict:
    """The length-gap section of ``audit_report.json``: the effect-size limits and their result per
    split, plus the KS statistic and p-value for every pair of non-empty splits (report only)."""
    per_split = length_gap_stats(plan)
    gaps = _gaps(plan)
    ks = {}
    for a, b in combinations(SPLITS, 2):
        if gaps[a] and gaps[b]:
            result = ks_2samp(gaps[a], gaps[b])
            ks[f"{a}|{b}"] = {"statistic": round(float(result.statistic), DECIMALS),
                              "pvalue": round(float(result.pvalue), DECIMALS), "report_only": True}
    return {
        "limits": {"mean_abs": LENGTH_GAP_MEAN_LIMIT, "max_abs": LENGTH_GAP_MAX_LIMIT},
        "per_split": per_split,
        "within_limits": all(s["within_limits"] for s in per_split.values()),
        "ks": ks,
    }


def predictability(plan: DatasetPlan, label: str) -> tuple[float, float]:
    """Cross-validated accuracy of predicting ``label`` ("family" or "split") from the target's style,
    the template and the target container, and chance (the majority class's share)."""
    if label not in ("family", "split"):
        raise ValueError(f"label must be 'family' or 'split', got {label!r}")
    X = np.array([[*_style_row(p.styles[p.container]),
                   *(float(p.template == t) for t in TEMPLATES),
                   *(float(p.container == c) for c in CONTAINERS)] for p in plan.pairs])
    names = [getattr(p, label) for p in plan.pairs]
    classes = sorted(set(names))
    y = np.array([classes.index(n) for n in names])
    chance = max(np.bincount(y)) / len(y)
    model = linear_model(intercept=True)  # multinomial for more than two classes
    correct = 0
    with threadpool_limits(limits=1):
        for train, test in cv_folds(X, y):
            fitted = clone(model).fit(X[train], y[train])
            correct += int((fitted.predict(X[test]) == y[test]).sum())
    return correct / len(y), float(chance)
