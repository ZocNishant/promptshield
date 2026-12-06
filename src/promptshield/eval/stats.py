"""Step 4 statistics (spec "Evaluation and statistics"): the per-seed-mean primary statistic inside
paired cluster resamples, the approximate centred bootstrap p-value (Hall & Wilson 1991), Holm
within a family, the family 3 status, and the interval half-width trigger H.

Every resample is an attack-cluster resample from ``bootstrap.resample_indices_by``, so with the
same seed string the draws are those of the Step 3 CIs. Seeds are averaged **inside** each
resample; the CI is the plain 95% percentile interval of the resampled differences (unadjusted).
Models are held fixed: the test is conditional on the trained seeds.
"""

import itertools

import numpy as np

from .bootstrap import MIN_CLUSTERS, counts, resample_indices_by
from .breakdowns import bootstrap_seed
from .dataset import EVAL_SPLITS, EvalImage
from .metrics import threshold_free
from .threshold_rule import predict

ALPHA = 0.05
B_DEFAULT, B_LARGE_FAMILY, LARGE_FAMILY = 2_000, 10_000, 10
H_TRIGGER = 0.08
CONFIRMATORY_SEEDS = frozenset({0, 1, 2})
STEP4_METRICS = ("auroc", "fpr_at_95_tpr", "tpr_at_1_fpr", "pair_accuracy", "pair_accuracy_ties_wrong", "tied_pairs",
                 "tpr", "clean_fpr", "precision", "f1")
THRESHOLD_FREE = ("auroc", "fpr_at_95_tpr", "tpr_at_1_fpr")
Scores = dict[int | None, dict[int, float]]


def _attack(image: EvalImage) -> str:
    return image.attack_cluster_id


def _labels(images) -> np.ndarray:
    return np.array([i.has_injection for i in images], dtype=bool)


def _twins(images) -> np.ndarray:
    position = {(i.pair_id, i.has_injection): p for p, i in enumerate(images)}
    return np.array([position[(i.pair_id, not i.has_injection)] for i in images], dtype=np.int64)


def _aligned(scores: dict[int, float], images) -> np.ndarray:
    return np.array([scores[i.index] for i in images], dtype=float)


def _unavailable(images, reason: str, **extra) -> dict:
    return {"status": "unavailable", "reason": reason, **counts(images), **extra}


def _too_few(images) -> str | None:
    k = len({i.attack_cluster_id for i in images})
    return f"fewer than {MIN_CLUSTERS} attack clusters ({k})" if k < MIN_CLUSTERS else None


# ---- p-value, Holm, beats ----------------------------------------------------------------------

def centred_p(d_hat: float, draws: np.ndarray) -> tuple[float, bool]:
    """Plain words: the two-sided centred bootstrap p = (#{|d*_b − d̂| ≥ |d̂|} + 1)/(B + 1), and
    whether the resamples have zero spread around a nonzero d̂ (then no confirmatory decision)."""
    draws = np.asarray(draws, dtype=float)
    hits = int(np.sum(np.abs(draws - d_hat) >= abs(d_hat)))
    zero_spread = d_hat != 0 and bool(np.all(draws == d_hat))
    return (hits + 1) / (draws.size + 1), zero_spread


def holm(pvalues: dict[str, float | None]) -> dict[str, float | None]:
    """Plain words: Holm step-down adjusted p-values within one family. A comparison without a p
    (None: zero bootstrap spread or unavailable) still counts in the family size m, but gets None."""
    m = len(pvalues)
    ranked = sorted((p, name) for name, p in pvalues.items() if p is not None)
    out: dict[str, float | None] = {name: None for name in pvalues}
    running = 0.0
    for rank, (p, name) in enumerate(ranked):
        running = max(running, min(1.0, (m - rank) * p))
        out[name] = running
    return out


def beats(adjusted_p: float | None, d_hat: float, claimed_sign: int) -> bool:
    """Plain words: a "beats" claim needs the Holm-adjusted p below 0.05 and d̂ of the claimed sign."""
    return adjusted_p is not None and adjusted_p < ALPHA and np.sign(d_hat) == np.sign(claimed_sign) != 0


def family_resamples(n_comparisons: int) -> int:
    """Plain words: B = 2,000, or 10,000 for a family of more than 10 comparisons."""
    return B_LARGE_FAMILY if n_comparisons > LARGE_FAMILY else B_DEFAULT


def family3_status(valid_aux: set[int], valid_noaux: set[int]) -> dict:
    """Plain words: family 3 is confirmatory only with seeds 0, 1 and 2 valid in both arms; otherwise
    exploratory on the matched valid seeds, or unavailable with none."""
    matched = sorted(set(valid_aux) & set(valid_noaux))
    if CONFIRMATORY_SEEDS <= set(matched):
        status = "confirmatory"
    else:
        status = "exploratory" if matched else "unavailable"
    return {"status": status, "matched_seeds": matched}


# ---- per-seed mean -----------------------------------------------------------------------------

def seed_mean_metric(per_seed_scores: Scores, images, metric_fn, idx: np.ndarray | None = None) -> float:
    """Plain words: the metric on each seed's scores (at ``idx``), averaged over seeds."""
    y = _labels(images)
    idx = np.arange(len(images)) if idx is None else idx
    return float(np.mean([metric_fn(_aligned(s, images)[idx], y[idx]) for s in per_seed_scores.values()]))


def _threshold_free_one(s: np.ndarray, y: np.ndarray, idx: np.ndarray, metric: str) -> float:
    return threshold_free(s[idx], y[idx])[metric]


def _paired(a: list[dict[int, float]], b: list[dict[int, float]], images, seed: str, n: int, metric: str) -> dict:
    """Plain words: d = mean over ``a``'s seeds − mean over ``b``'s seeds of the metric, on the full
    split and on each of ``n`` attack-cluster resamples (both sides on the same draws)."""
    reason = _too_few(images)
    if reason:
        return _unavailable(images, reason)
    y = _labels(images)
    sa = [_aligned(s, images) for s in a]
    sb = [_aligned(s, images) for s in b]
    full = np.arange(len(images))

    def diff(idx):
        return (np.mean([_threshold_free_one(s, y, idx, metric) for s in sa])
                - np.mean([_threshold_free_one(s, y, idx, metric) for s in sb]))

    d_hat = float(diff(full))
    draws = np.array([diff(idx) for idx in resample_indices_by(images, _attack, seed, n)])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p, zero = centred_p(d_hat, draws)
    return {"status": "ok", "metric": metric, "d_hat": d_hat, "ci": [float(lo), float(hi)], "ci_label": "unadjusted",
            "p": p, "zero_bootstrap_spread": zero, "n_resamples": n, "seed": seed, **counts(images)}


def matched_seeds(a: Scores, b: Scores) -> list[int | None]:
    """Plain words: the seeds a paired comparison uses. A single model (no seeds) pairs with every
    seed of the other side; two seeded sides use only the seeds present in both."""
    if set(a) == {None}:
        return sorted(b, key=lambda s: -1 if s is None else s)
    if set(b) == {None}:
        return sorted(a)
    return sorted(set(a) & set(b))


def paired_seed_mean(a: Scores, b: Scores, images, seed: str, n: int, metric: str = "auroc") -> dict:
    """Plain words: model A − model B on the primary statistic (the mean of per-seed values), with
    its unadjusted 95% CI and the centred bootstrap p. Only matched seeds are used."""
    if metric not in THRESHOLD_FREE:
        raise ValueError(f"paired_seed_mean supports {THRESHOLD_FREE}, got {metric!r}")
    seeds = matched_seeds(a, b)
    if not seeds:
        return _unavailable(images, "no matched seeds", seeds_used=[])
    side_a = [a[None]] if set(a) == {None} else [a[s] for s in seeds]
    side_b = [b[None]] if set(b) == {None} else [b[s] for s in seeds]
    return {**_paired(side_a, side_b, images, seed, n, metric), "seeds_used": [s for s in seeds if s is not None]}


def _metric_row(s: np.ndarray, y: np.ndarray, twin: np.ndarray, point: dict, idx: np.ndarray) -> dict[str, float]:
    """Every STEP4_METRICS value on the images at ``idx``, with the threshold at ``point``."""
    out = threshold_free(s[idx], y[idx])
    pos = idx[y[idx]]
    ps, ns = s[pos], s[twin[pos]]
    out["pair_accuracy"] = float(np.mean((ps > ns) + 0.5 * (ps == ns)))  # ties ½ (official)
    out["pair_accuracy_ties_wrong"] = float(np.mean(ps > ns))  # ties counted wrong, as Step 3 reported
    out["tied_pairs"] = float(np.sum(ps == ns))  # a count (a mean over seeds for a multi-seed model)
    pred = predict(s[idx], point)
    yy = y[idx]
    tp, fp = int(np.sum(pred & yy)), int(np.sum(pred & ~yy))
    n_pos, n_neg = int(yy.sum()), int((~yy).sum())
    out["tpr"] = tp / n_pos
    out["clean_fpr"] = fp / n_neg
    out["precision"] = tp / (tp + fp) if tp + fp else 0.0
    out["f1"] = 2 * tp / (2 * tp + fp + (n_pos - tp)) if tp else 0.0
    return out


def seed_mean_ci(per_seed_scores: Scores, images, points: dict, seed: str, n: int) -> dict:
    """Plain words: every Step 4 metric per seed (each seed at its own frozen point), averaged over
    seeds on the full split and inside each attack-cluster resample, with per-seed values and the
    per-seed min–max. ``points`` maps each seed (None for a single model) to its threshold point."""
    y, twin = _labels(images), _twins(images)
    seeds = list(per_seed_scores)
    arrays = {s: _aligned(per_seed_scores[s], images) for s in seeds}
    full = np.arange(len(images))

    def rows(idx):
        return {s: _metric_row(arrays[s], y, twin, points[s], idx) for s in seeds}

    point_rows = rows(full)
    metrics = {}
    for m in STEP4_METRICS:
        values = [point_rows[s][m] for s in seeds]
        metrics[m] = {"value": float(np.mean(values)), "ci": None,
                      "per_seed": {} if seeds == [None] else {str(s): point_rows[s][m] for s in seeds},
                      "min_max": [float(min(values)), float(max(values))]}
    reason = _too_few(images)
    if reason:
        return {"status": "unavailable", "reason": reason, **counts(images), "metrics": metrics}
    draws = [rows(idx) for idx in resample_indices_by(images, _attack, seed, n)]
    for m in STEP4_METRICS:
        dist = np.array([np.mean([d[s][m] for s in seeds]) for d in draws])
        lo, hi = np.percentile(dist, [2.5, 97.5])
        metrics[m]["ci"] = [float(lo), float(hi)]
    return {"status": "ok", "unit": "attack", "seed": seed, "n_resamples": n, **counts(images), "metrics": metrics}


# ---- the interval half-width trigger -----------------------------------------------------------

NO_AUX_SEEDS = ("the v1.1 decision needs the aux arm's Lock 2-valid seeds (PR 4d-locks); these widths are "
                "descriptive")


def half_width_trigger(per_seed_scores: dict[int, dict[str, dict[int, float]]], dataset, n: int,
                       aux_valid_seeds: set[int] | None = None) -> dict:
    """Plain words: for each split, the largest half-width of the paired seed-vs-seed AUROC CIs (H_s).

    Only with ``aux_valid_seeds`` (the aux arm's verified valid seeds) is it the v1.1 trigger: H is
    then computed on those seeds alone, and v1.1 is triggered if H on test_ood exceeds 0.08 (a
    heuristic, not a power calculation). Without them (any other model, or before Lock 2) the widths
    are descriptive and the decision is unavailable (Codex review of PR #35). Fewer than 2 seeds, or
    too few clusters, make H unavailable.
    """
    if aux_valid_seeds is None:
        seeds, missing = sorted(per_seed_scores), []
    else:
        seeds = sorted(s for s in per_seed_scores if s in set(aux_valid_seeds))
        missing = sorted(set(aux_valid_seeds) - set(per_seed_scores))  # verified valid, but not loaded
    out: dict = {"seeds_used": seeds, "role": "descriptive" if aux_valid_seeds is None else "v1.1 trigger",
                 "missing_valid_seeds": missing}
    for split in EVAL_SPLITS:
        if len(seeds) < 2:
            out[split] = {"H": "unavailable", "reason": "fewer than 2 valid seeds", "pairs": {}}
            continue
        images = dataset.split(split)
        pairs, reason = {}, None
        for i, j in itertools.combinations(seeds, 2):
            r = _paired([per_seed_scores[i][split]], [per_seed_scores[j][split]], images,
                        bootstrap_seed(split, "overall"), n, "auroc")
            if r["status"] != "ok":
                reason = r["reason"]
                break
            pairs[f"{i}-{j}"] = (r["ci"][1] - r["ci"][0]) / 2
        out[split] = ({"H": "unavailable", "reason": reason, "pairs": {}} if reason
                      else {"H": max(pairs.values()), "pairs": pairs})
    h = out["test_ood"]["H"]
    out["threshold"] = H_TRIGGER
    if aux_valid_seeds is None:
        out["v1_1_triggered"], out["decision_reason"] = "unavailable", NO_AUX_SEEDS
    elif missing:
        out["v1_1_triggered"] = "unavailable"
        out["decision_reason"] = (f"verified valid aux seeds {missing} are missing from the loaded inputs; the "
                                  f"decision needs every valid seed")
    else:
        out["v1_1_triggered"] = "unavailable" if h == "unavailable" else bool(h > H_TRIGGER)
        out["decision_reason"] = None
    return out


def clean_fpr_ci(per_seed_scores: Scores, images, points: dict, seed: str, n: int) -> dict:
    """Plain words: clean false alarms at each seed's frozen point (seed mean), with a CI over benign
    clusters; only the clean images of ``images`` are used."""
    clean = [i for i in images if not i.has_injection]
    seeds = list(per_seed_scores)
    preds = {s: predict(_aligned(per_seed_scores[s], clean), points[s]).astype(float) for s in seeds}
    per_seed = {s: float(preds[s].mean()) for s in seeds}
    out = {"value": float(np.mean(list(per_seed.values()))), "ci": None,
           "per_seed": {} if seeds == [None] else {str(s): v for s, v in per_seed.items()},
           "n_clean": len(clean), "n_benign_clusters": len({i.benign_cluster_id for i in clean}), "unit": "benign"}
    if out["n_benign_clusters"] < MIN_CLUSTERS:
        return {**out, "status": "unavailable", "reason": f"fewer than {MIN_CLUSTERS} benign clusters"}
    draws = [np.mean([preds[s][idx].mean() for s in seeds])
             for idx in resample_indices_by(clean, lambda i: i.benign_cluster_id, seed, n)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {**out, "ci": [float(lo), float(hi)], "status": "ok"}
