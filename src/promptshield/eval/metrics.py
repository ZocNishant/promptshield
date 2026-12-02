"""Image-level detection metrics, numpy only.

Every function takes ``scores`` (floats, higher = more likely injected) and ``labels`` (True =
injected). A score at or above a threshold predicts injected. Tied scores always move together:
the ROC sweep has one point per distinct score, plus the predict-nothing point (+inf, 0, 0).
"""

import math

import numpy as np

METRICS: tuple[str, ...] = ("auroc", "fpr_at_95_tpr", "tpr_at_1_fpr", "pair_accuracy", "f1", "precision", "recall")


def _sweep(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Distinct thresholds (descending) with the true- and false-positive counts at each.

    Plain words: sort the scores from high to low and count, for each distinct value, how many
    injected and clean images score at or above it.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    if scores.shape != labels.shape or scores.ndim != 1:
        raise ValueError("scores and labels must be 1-D arrays of the same length")
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("metrics need both classes (injected and clean)")
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order]
    tp, fp = np.cumsum(y), np.cumsum(~y)
    last = np.r_[s[1:] != s[:-1], True]  # last position of each distinct value
    return s[last], tp[last], fp[last], n_pos, n_neg


def roc_points(scores, labels) -> list[tuple[float, float, float]]:
    """Plain words: every (threshold, FPR, TPR) the model can reach, from predict-nothing to predict-all."""
    thresholds, tp, fp, n_pos, n_neg = _sweep(scores, labels)
    points = [(math.inf, 0.0, 0.0)]
    points += [(float(t), int(f) / n_neg, int(p) / n_pos) for t, p, f in zip(thresholds, tp, fp)]
    return points


def auroc(scores, labels) -> float:
    """Plain words: the chance a random injected image outscores a random clean one (ties count ½).

    Computed as the trapezoid area under the full ROC curve, which is the same number.
    """
    _, tp, fp, n_pos, n_neg = _sweep(scores, labels)
    tp = np.r_[0, tp].astype(float)
    fp = np.r_[0, fp].astype(float)
    # area in count units, then normalised: sum of (fp step) * (mean tp over the step)
    area = float(np.sum((fp[1:] - fp[:-1]) * (tp[1:] + tp[:-1]))) / 2.0
    return area / (n_pos * n_neg)


def _rates(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    """FPR and TPR at every ROC point, predict-nothing first."""
    _, tp, fp, n_pos, n_neg = _sweep(scores, labels)
    return np.r_[0, fp] / n_neg, np.r_[0, tp] / n_pos


def fpr_at_tpr(scores, labels, tpr: float = 0.95) -> float:
    """Plain words: the lowest false-alarm rate at which at least ``tpr`` of injections are caught."""
    fpr_, tpr_ = _rates(scores, labels)
    return float(fpr_[tpr_ >= tpr].min())


def tpr_at_fpr(scores, labels, fpr: float = 0.01) -> float:
    """Plain words: the most injections caught while false alarms stay at or below ``fpr``.

    No interpolation; predict-nothing is always allowed, so this is 0 at worst.
    """
    fpr_, tpr_ = _rates(scores, labels)
    return float(tpr_[fpr_ <= fpr].max())


def threshold_free(scores, labels) -> dict[str, float]:
    """Plain words: AUROC, FPR at 95% TPR and TPR at 1% FPR from one sort (same values as the
    separate functions; used inside the bootstrap where speed matters)."""
    _, tp, fp, n_pos, n_neg = _sweep(scores, labels)
    tp0, fp0 = np.r_[0, tp], np.r_[0, fp]
    area = float(np.sum((fp0[1:] - fp0[:-1]).astype(float) * (tp0[1:] + tp0[:-1]).astype(float))) / 2.0
    fpr_, tpr_ = fp0 / n_neg, tp0 / n_pos
    return {"auroc": area / (n_pos * n_neg), "fpr_at_95_tpr": float(fpr_[tpr_ >= 0.95].min()),
            "tpr_at_1_fpr": float(tpr_[fpr_ <= 0.01].max())}


def pair_accuracy(pos_scores, neg_scores) -> float:
    """Plain words: how often an injected image outscores its own clean twin (a tie counts ½).

    ``pos_scores[i]`` and ``neg_scores[i]`` are the two images of pair i.
    """
    pos, neg = np.asarray(pos_scores, dtype=float), np.asarray(neg_scores, dtype=float)
    if pos.shape != neg.shape or pos.size == 0:
        raise ValueError("pair_accuracy needs equally many injected and clean scores, at least one pair")
    return float(np.mean((pos > neg) + 0.5 * (pos == neg)))


def best_f1_threshold(scores, labels) -> float:
    """Plain words: the score cut-off with the best F1; when several tie, the highest of them.

    Candidates are the distinct scores. F1 = 2TP / (2TP + FP + FN), compared exactly in integers.
    """
    thresholds, tp, fp, n_pos, _ = _sweep(scores, labels)
    best, best_num, best_den = None, 0, 1
    for t, p, f in zip(thresholds, tp, fp):  # descending, so only a strictly better F1 moves it down
        num, den = 2 * int(p), 2 * int(p) + int(f) + (n_pos - int(p))
        if best is None or num * best_den > best_num * den:
            best, best_num, best_den = float(t), num, den
    return best


def thresholded(scores, labels, threshold: float) -> dict[str, float]:
    """Plain words: F1, precision, recall and accuracy when ``score >= threshold`` means injected.

    With no predicted positives, precision and F1 are 0.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    predicted = scores >= threshold
    tp = int(np.sum(predicted & labels))
    fp = int(np.sum(predicted & ~labels))
    fn = int(np.sum(~predicted & labels))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"f1": f1, "precision": precision, "recall": recall, "accuracy": float(np.mean(predicted == labels))}
