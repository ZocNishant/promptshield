"""Surface-tracking diagnostic (spec "Surface-tracking diagnostic"; DECISIONS 2026-12-05, Step 4d).

For each split, the Spearman correlation between a model's raw image-head logits and its paired
oracle's logits, on clean images, injected images and both pooled, with an attack-cluster bootstrap
CI. A multi-seed model is averaged over seeds inside each resample. Descriptive only: strong
correlation with test_ood AUROC below 0.5 is the stated signature of surface learning.

A resample where Spearman is undefined (a constant input) is unavailable: at most 1% of draws are
excluded from the CI and counted; more makes the group unavailable; an undefined full-split value
makes it unavailable with no CI.
"""

import numpy as np

from .bootstrap import MIN_CLUSTERS, counts, resample_indices_by

MAX_EXCLUDED = 0.01
GROUPS = (("clean", False), ("injected", True), ("pooled", None))


def _ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), ties sharing the mean of their positions."""
    order = np.argsort(x, kind="mergesort")
    inverse = np.empty(x.size, dtype=np.int64)
    inverse[order] = np.arange(x.size)
    xs = x[order]
    new = np.r_[True, xs[1:] != xs[:-1]]
    dense = np.cumsum(new)[inverse]
    bounds = np.r_[np.flatnonzero(new), x.size]
    return 0.5 * (bounds[dense] + bounds[dense - 1] + 1)


def spearman(x, y) -> float | None:
    """Plain words: Spearman's rank correlation (Pearson on average ranks); None if either is constant."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    rx, ry = _ranks(x) - (x.size + 1) / 2, _ranks(y) - (y.size + 1) / 2
    return float(np.sum(rx * ry) / np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))


def _seed_mean(model: list[np.ndarray], oracle: np.ndarray, idx: np.ndarray) -> float | None:
    values = [spearman(m[idx], oracle[idx]) for m in model]
    return None if any(v is None for v in values) else float(np.mean(values))


def surface_tracking(per_seed_logits: dict, oracle_scores: dict[int, float], images, seed: str, n: int) -> dict:
    """Plain words: Spearman(model logits, oracle logits) per group, averaged over seeds, with CI."""
    seeds = list(per_seed_logits)
    out = {}
    for name, injected in GROUPS:
        group = [i for i in images if injected is None or i.has_injection == injected]
        model = [np.array([per_seed_logits[s][i.index] for i in group]) for s in seeds]
        oracle = np.array([oracle_scores[i.index] for i in group])
        full = np.arange(len(group))
        per_seed = {str(s): spearman(m, oracle) for s, m in zip(seeds, model)}
        value = _seed_mean(model, oracle, full)
        block = {"value": value, "ci": None, "per_seed": {} if seeds == [None] else per_seed,
                 "excluded_draws": 0, **counts(group)}
        if value is None:
            out[name] = {**block, "status": "unavailable", "reason": "Spearman undefined on the full split (constant input)"}
            continue
        if block["n_attack_clusters"] < MIN_CLUSTERS:
            out[name] = {**block, "status": "unavailable",
                         "reason": f"fewer than {MIN_CLUSTERS} attack clusters ({block['n_attack_clusters']})"}
            continue
        draws = [_seed_mean(model, oracle, idx)
                 for idx in resample_indices_by(group, lambda i: i.attack_cluster_id, f"{seed}:{name}", n)]
        kept = np.array([d for d in draws if d is not None])
        excluded = len(draws) - kept.size
        block["excluded_draws"] = excluded
        if excluded > MAX_EXCLUDED * n:
            out[name] = {**block, "status": "unavailable",
                         "reason": f"{excluded} of {n} resamples undefined (more than 1%)"}
            continue
        lo, hi = np.percentile(kept, [2.5, 97.5])
        out[name] = {**block, "ci": [float(lo), float(hi)], "status": "ok"}
    return out


def surface_tracking_by_family(per_seed_logits: dict, oracle_scores: dict[int, float], images, seed: str,
                               n: int) -> dict:
    """Plain words: the diagnostic on the whole split and within each attack family (a pooled
    correlation can come from differences between families alone; Codex review of PR #35)."""
    families: dict[str, list] = {}
    for image in images:
        families.setdefault(image.family, []).append(image)
    return {"all": surface_tracking(per_seed_logits, oracle_scores, images, seed, n),
            "per_family": {fam: surface_tracking(per_seed_logits, oracle_scores, members, f"{seed}:family={fam}", n)
                           for fam, members in sorted(families.items())}}
