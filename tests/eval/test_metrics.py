"""Image-level metrics (spec "Metrics", F1, F2, F6; plan Task 3)."""

import math

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from promptshield.eval.metrics import (
    METRICS,
    auroc,
    best_f1_threshold,
    fpr_at_tpr,
    pair_accuracy,
    roc_points,
    thresholded,
    tpr_at_fpr,
)


def arr(scores, labels):
    return np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool)


def test_metric_names():
    assert METRICS == ("auroc", "fpr_at_95_tpr", "tpr_at_1_fpr", "pair_accuracy", "f1", "precision", "recall")


def test_hand_cases():
    s, y = arr([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1])
    assert auroc(s, y) == 0.75
    assert roc_points(s, y) == [(math.inf, 0.0, 0.0), (0.8, 0.0, 0.5), (0.4, 0.5, 0.5), (0.35, 0.5, 1.0),
                                (0.1, 1.0, 1.0)]
    assert tpr_at_fpr(s, y, fpr=0.01) == 0.5
    assert fpr_at_tpr(s, y, tpr=0.95) == 0.5


def test_ties_count_half():
    assert auroc(*arr([0.5, 0.5], [0, 1])) == 0.5
    assert pair_accuracy(np.array([0.5, 0.9]), np.array([0.5, 0.1])) == 0.75


def test_matches_sklearn_random():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(2, 60))
        y = rng.integers(0, 2, n).astype(bool)
        y[0], y[1] = True, False
        s = rng.integers(0, 8, n).astype(float) if rng.random() < 0.5 else rng.normal(size=n)
        assert abs(auroc(s, y) - roc_auc_score(y, s)) < 1e-12


def test_endpoints_present():
    s, y = arr([3.0, -2.0, 7.5, 0.0], [1, 0, 1, 0])
    points = roc_points(s, y)
    assert points[0] == (math.inf, 0.0, 0.0)
    assert points[-1] == (-2.0, 1.0, 1.0)


def test_constant_scores():
    s, y = arr([0.3] * 6, [1, 0] * 3)
    assert roc_points(s, y) == [(math.inf, 0.0, 0.0), (0.3, 1.0, 1.0)]
    assert auroc(s, y) == 0.5
    assert tpr_at_fpr(s, y, fpr=0.01) == 0.0
    assert fpr_at_tpr(s, y, tpr=0.95) == 1.0
    assert pair_accuracy(s[y], s[~y]) == 0.5
    assert best_f1_threshold(s, y) == 0.3
    assert thresholded(s, y, 0.3)["f1"] == pytest.approx(2 / 3)


def test_tpr_at_1fpr_zero_when_top_score_is_clean():
    s, y = arr([9.0, 5.0, 4.0, 1.0], [0, 1, 1, 0])
    assert tpr_at_fpr(s, y, fpr=0.01) == 0.0


def test_fpr_at_95_definition():
    # 20 positives: TPR >= 0.95 needs 19 of them above the threshold
    pos = np.arange(20, dtype=float) + 10  # 10..29
    neg = np.array([0.0, 1.0, 10.5, 12.0, 30.0])  # 10.5 and 12.0 sit between positives
    s = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(20, bool), np.zeros(5, bool)])
    # threshold 11 keeps 19 positives and negatives 12.0 and 30.0 -> FPR 2/5
    assert fpr_at_tpr(s, y, tpr=0.95) == 0.4
    points = roc_points(s, y)
    assert fpr_at_tpr(s, y, 0.95) == min(f for _, f, t in points if t >= 0.95)
    assert tpr_at_fpr(s, y, 0.2) == max(t for _, f, t in points if f <= 0.2)


def test_best_f1_highest_on_ties():
    # threshold 0.9: TP=1 FP=0 FN=1 -> F1 2/3; threshold 0.5: TP=2 FP=2 FN=0 -> F1 2/3. Pick 0.9.
    s, y = arr([0.9, 0.5, 0.5, 0.5, 0.1], [1, 1, 0, 0, 0])
    assert best_f1_threshold(s, y) == 0.9


def test_best_f1_no_positive_predictions_is_zero():
    s, y = arr([0.9, 0.1], [0, 1])
    assert thresholded(s, y, 1.0) == {"f1": 0.0, "precision": 0.0, "recall": 0.0, "accuracy": 0.5}
    assert best_f1_threshold(s, y) == 0.1  # predict-all gives F1 2/3, the max


def test_thresholded_values():
    s, y = arr([0.9, 0.6, 0.4, 0.2], [1, 0, 1, 0])
    assert thresholded(s, y, 0.5) == {"f1": 0.5, "precision": 0.5, "recall": 0.5, "accuracy": 0.5}


def test_threshold_never_splits_ties():
    s, y = arr([0.7, 0.7, 0.7, 0.2], [1, 0, 0, 1])
    thresholds = [t for t, _, _ in roc_points(s, y)]
    assert thresholds == [math.inf, 0.7, 0.2]
    t = best_f1_threshold(s, y)
    assert t in (0.7, 0.2)
    predicted = s >= t
    assert len(set(predicted[s == 0.7])) == 1


def test_single_class_refused():
    with pytest.raises(ValueError, match="both"):
        auroc(*arr([0.1, 0.2], [1, 1]))
