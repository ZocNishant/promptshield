"""Cluster bootstrap confidence intervals and paired differences between models.

The resampling unit is a phrase cluster: attack clusters for the main CI, benign clusters for the
check. A drawn cluster brings every pair that used it, both images, so every resample holds both
classes. Seeds are strings, so every model gets the same resamples for the same split and group.
The val threshold is passed in and never re-tuned inside a resample.
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .dataset import EvalImage
from .metrics import METRICS, threshold_free, thresholded

MIN_CLUSTERS = 5
MAX_RESAMPLES = 100_000
Unit = Literal["attack", "benign"]


def seeded_rng(s: str) -> np.random.Generator:
    """Plain words: a random generator fixed by a string (first 8 bytes of its SHA-256)."""
    return np.random.default_rng(int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big"))


def check_resamples(n) -> None:
    """Plain words: refuse a resample count that isn't a whole number from 1 to 100,000."""
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_RESAMPLES:
        raise ValueError(f"resamples must be an integer from 1 to {MAX_RESAMPLES}, got {n!r}")


def _cluster_of(image: EvalImage, unit: Unit) -> str:
    return image.attack_cluster_id if unit == "attack" else image.benign_cluster_id


def resample_indices(images: list[EvalImage], unit: Unit, seed: str, n: int) -> list[np.ndarray]:
    """Plain words: ``n`` bootstrap resamples, each a list of positions into ``images``.

    Each resample draws k clusters with replacement from the k sorted cluster ids, and every draw
    adds the positions of all images (both images of every pair) in that cluster.
    """
    return resample_indices_by(images, lambda image: _cluster_of(image, unit), seed, n)


def resample_indices_by(images: list, key: Callable[[object], str], seed: str, n: int) -> list[np.ndarray]:
    """Plain words: ``resample_indices`` with any cluster key (probe images use their own)."""
    check_resamples(n)
    by_cluster: dict[str, list[int]] = {}
    for position, image in enumerate(images):
        by_cluster.setdefault(key(image), []).append(position)
    clusters = sorted(by_cluster)
    members = [np.asarray(by_cluster[c], dtype=np.int64) for c in clusters]
    rng = seeded_rng(seed)
    k = len(clusters)
    return [np.concatenate([members[j] for j in rng.integers(0, k, size=k)]) for _ in range(n)]


@dataclass(frozen=True)
class _Arrays:
    """Scores, labels and each image's twin position, aligned with an image list."""

    scores: np.ndarray
    labels: np.ndarray
    twin: np.ndarray


def _arrays(scores: dict[int, float], images: list[EvalImage]) -> _Arrays:
    position = {(i.pair_id, i.has_injection): p for p, i in enumerate(images)}
    try:
        twin = np.array([position[(i.pair_id, not i.has_injection)] for i in images], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"pair {exc.args[0][0]} is missing one of its two images") from None
    return _Arrays(scores=np.array([scores[i.index] for i in images], dtype=float),
                   labels=np.array([i.has_injection for i in images], dtype=bool), twin=twin)


def _values(a: _Arrays, threshold: float, idx: np.ndarray | None = None) -> dict[str, float]:
    """All metrics on the images at ``idx`` (all of them when None)."""
    if idx is None:
        idx = np.arange(a.scores.size)
    s, y = a.scores[idx], a.labels[idx]
    pos = idx[y]
    out = threshold_free(s, y)
    pos_s, neg_s = a.scores[pos], a.scores[a.twin[pos]]
    out["pair_accuracy"] = float(np.mean((pos_s > neg_s) + 0.5 * (pos_s == neg_s)))
    t = thresholded(s, y, threshold)
    out.update(f1=t["f1"], precision=t["precision"], recall=t["recall"])
    return {name: out[name] for name in METRICS}


def metric_values(scores: dict[int, float], images: list[EvalImage], threshold: float) -> dict[str, float]:
    """Plain words: every metric of METRICS on these images, at the given (frozen) threshold."""
    return _values(_arrays(scores, images), threshold)


def pair_scores(scores: dict[int, float], images: list[EvalImage]) -> tuple[np.ndarray, np.ndarray]:
    """Plain words: each pair's injected and clean score, matched exactly as the official pair
    accuracy matches them (``_arrays``), in the order of the injected images in ``images``."""
    a = _arrays(scores, images)
    pos = np.flatnonzero(a.labels)
    return a.scores[pos], a.scores[a.twin[pos]]


def counts(images: list[EvalImage]) -> dict[str, int]:
    """Plain words: how many images, pairs and clusters a group has (shown next to every CI)."""
    return {"n_images": len(images), "n_pairs": len({i.pair_id for i in images}),
            "n_attack_clusters": len({i.attack_cluster_id for i in images}),
            "n_benign_clusters": len({i.benign_cluster_id for i in images})}


def _percentile_ci(values: np.ndarray) -> list[float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [float(lo), float(hi)]


def _unavailable(n_counts: dict, point: dict[str, float]) -> dict:
    return {"status": "unavailable",
            "reason": f"fewer than {MIN_CLUSTERS} attack clusters ({n_counts['n_attack_clusters']})",
            **n_counts, "metrics": {m: {"value": point[m], "ci": None} for m in METRICS}}


def bootstrap_ci(scores: dict[int, float], images: list[EvalImage], threshold: float, unit: Unit, seed: str,
                 n: int = 2000) -> dict:
    """Plain words: each metric's value on the group plus its 95% percentile interval over ``n``
    cluster resamples. A group with fewer than 5 attack clusters gets the value only, marked
    ``unavailable``, with its counts."""
    check_resamples(n)
    a = _arrays(scores, images)
    point = _values(a, threshold)
    n_counts = counts(images)
    if n_counts["n_attack_clusters"] < MIN_CLUSTERS:
        return _unavailable(n_counts, point)
    draws = [_values(a, threshold, idx) for idx in resample_indices(images, unit, seed, n)]
    return {"status": "ok", "unit": unit, "seed": seed, "n_resamples": n, **n_counts,
            "metrics": {m: {"value": point[m], "ci": _percentile_ci(np.array([d[m] for d in draws]))}
                        for m in METRICS}}


def paired_difference(scores_a: dict[int, float], scores_b: dict[int, float], images: list[EvalImage],
                      threshold_a: float, threshold_b: float, seed: str, n: int = 2000) -> dict:
    """Plain words: how much better model A is than model B on each metric (A − B), with a 95% CI.

    Both models are scored on the very same attack-cluster resamples, each at its own frozen
    threshold, and the CI is over the per-resample differences.
    """
    check_resamples(n)
    a, b = _arrays(scores_a, images), _arrays(scores_b, images)
    pa, pb = _values(a, threshold_a), _values(b, threshold_b)
    point = {m: pa[m] - pb[m] for m in METRICS}
    n_counts = counts(images)
    if n_counts["n_attack_clusters"] < MIN_CLUSTERS:
        return _unavailable(n_counts, point)
    diffs = []
    for idx in resample_indices(images, "attack", seed, n):
        va, vb = _values(a, threshold_a, idx), _values(b, threshold_b, idx)
        diffs.append({m: va[m] - vb[m] for m in METRICS})
    return {"status": "ok", "unit": "attack", "seed": seed, "n_resamples": n, **n_counts,
            "metrics": {m: {"value": point[m], "ci": _percentile_ci(np.array([d[m] for d in diffs]))}
                        for m in METRICS}}
