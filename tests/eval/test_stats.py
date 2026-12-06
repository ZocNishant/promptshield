"""Step 4 statistics: per-seed mean, centred bootstrap p, Holm, family 3 status, H trigger (T8, T13, T15)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from promptshield.eval import stats
from promptshield.eval.bootstrap import resample_indices, resample_indices_by
from promptshield.eval.metrics import auroc
from promptshield.eval.stats import (
    beats,
    centred_p,
    family3_status,
    family_resamples,
    half_width_trigger,
    holm,
    paired_seed_mean,
    seed_mean_ci,
    seed_mean_metric,
)

sys.path.insert(0, str(Path(__file__).parent))
from step4_helpers import make_images

N = 200
VALUE = {"mode": "value", "threshold": 0.5, "achieved_val_clean_fpr": 0.0}
NONE = {"mode": "predict_none", "threshold": None, "achieved_val_clean_fpr": 0.0}


def scores_for(images, fn):
    return {i.index: fn(i) for i in images}


def noisy(seed):
    def fn(i):
        return (0.6 if i.has_injection else 0.4) + ((i.index * 7919 + 31 * seed) % 13 - 6) / 20
    return fn


# ---- centred p, Holm, beats -------------------------------------------------------------------

def test_centred_p_hand_cases():
    assert centred_p(0.0, np.array([0.1, -0.2, 0.0])) == (1.0, False)
    p, flag = centred_p(0.05, np.full(2000, 0.05))
    assert p == 1 / 2001 and flag
    assert centred_p(0.1, np.array([0.2, 0.0, 0.15])) == ((2 + 1) / 4, False)  # ties at |d* − d̂| = |d̂| count


def test_holm_hand_three():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})
    assert holm({"only": 0.02}) == {"only": 0.02}
    assert holm({"x": 0.4, "y": 0.9}) == pytest.approx({"x": 0.8, "y": 0.9})  # capped, monotone


def test_zero_spread_gets_no_holm_and_no_beats():
    adj = holm({"a": 0.01, "z": None})
    assert adj["z"] is None and adj["a"] == pytest.approx(0.02)  # None still counts in m
    assert not beats(None, 0.1, +1)


def test_beats_needs_p_and_sign():
    assert beats(0.01, 0.05, +1)
    assert not beats(0.01, -0.05, +1)
    assert not beats(0.05, 0.05, +1)


def test_family_resamples():
    assert family_resamples(1) == 2000 and family_resamples(10) == 2000 and family_resamples(11) == 10_000


# ---- per-seed mean -----------------------------------------------------------------------------

def test_per_seed_mean_differs_from_ensemble():
    """T13: two seeds whose errors fall on different images."""
    images = make_images(2)
    pos = [i for i in images if i.has_injection]
    neg = [i for i in images if not i.has_injection]
    s0 = {pos[0].index: 0.9, pos[1].index: 0.1, neg[0].index: 0.2, neg[1].index: 0.3}
    s1 = {pos[0].index: 0.1, pos[1].index: 0.9, neg[0].index: 0.3, neg[1].index: 0.2}
    primary = seed_mean_metric({0: s0, 1: s1}, images, auroc)
    y = np.array([i.has_injection for i in images])
    ensemble = auroc(np.array([(s0[i.index] + s1[i.index]) / 2 for i in images]), y)
    assert primary == 0.5 and ensemble == 1.0


def test_resample_indices_unchanged():
    images = make_images(6, 2)
    old = resample_indices(images, "attack", "promptshield-bootstrap:test_ood:overall:0", 5)
    new = resample_indices_by(images, lambda i: i.attack_cluster_id, "promptshield-bootstrap:test_ood:overall:0", 5)
    assert all(np.array_equal(a, b) for a, b in zip(old, new))


def test_paired_same_resamples_both_models(monkeypatch):
    images = make_images(8, 2)
    calls = []
    real = stats.resample_indices_by

    def spy(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(stats, "resample_indices_by", spy)
    a = {s: scores_for(images, noisy(s)) for s in (0, 1, 2)}
    b = {s: scores_for(images, noisy(s + 10)) for s in (0, 1, 2)}
    out = paired_seed_mean(a, b, images, "seed", N)
    assert len(calls) == 1 and out["status"] == "ok" and out["n_resamples"] == N


def test_model_vs_itself():
    images = make_images(8, 2)
    a = {s: scores_for(images, noisy(s)) for s in (0, 1)}
    out = paired_seed_mean(a, a, images, "seed", N)
    assert out["d_hat"] == 0.0 and out["p"] == 1.0 and out["ci"] == [0.0, 0.0] and not out["zero_bootstrap_spread"]


def test_paired_uses_matched_seeds_only():
    images = make_images(8, 2)
    a = {s: scores_for(images, noisy(s)) for s in (0, 1, 2)}
    b = {s: scores_for(images, noisy(s + 5)) for s in (0, 1)}
    out = paired_seed_mean(a, b, images, "seed", N)
    assert out["seeds_used"] == [0, 1]
    y = np.array([i.has_injection for i in images])

    def au(s):
        return auroc(np.array([s[i.index] for i in images]), y)

    expected = np.mean([au(a[0]), au(a[1])]) - np.mean([au(b[0]), au(b[1])])
    assert out["d_hat"] == pytest.approx(expected)
    none = paired_seed_mean({3: a[0]}, b, images, "seed", N)
    assert none["status"] == "unavailable" and "matched" in none["reason"]
    single = paired_seed_mean(a, {None: b[0]}, images, "seed", N)  # a single model pairs with every seed
    assert single["seeds_used"] == [0, 1, 2]


def test_paired_too_few_clusters_unavailable():
    images = make_images(4, 2)
    a = {0: scores_for(images, noisy(0))}
    assert paired_seed_mean(a, a, images, "seed", N)["status"] == "unavailable"


def test_seed_mean_ci_values_and_predict_none_seed():
    images = make_images(8, 2)
    scores = {0: scores_for(images, noisy(0)), 1: scores_for(images, noisy(1))}
    out = seed_mean_ci(scores, images, {0: VALUE, 1: NONE}, "seed", N)
    m = out["metrics"]
    assert list(m) == ["auroc", "fpr_at_95_tpr", "tpr_at_1_fpr", "pair_accuracy", "pair_accuracy_ties_wrong",
                       "tied_pairs", "tpr", "clean_fpr", "precision", "f1"]
    assert m["tpr"]["per_seed"]["1"] == 0.0 and m["clean_fpr"]["per_seed"]["1"] == 0.0
    assert m["f1"]["per_seed"]["1"] == 0.0 and m["precision"]["per_seed"]["1"] == 0.0
    s0 = np.array([scores[0][i.index] for i in images])
    y = np.array([i.has_injection for i in images])
    tpr0 = float(np.mean(s0[y] >= 0.5))
    assert m["tpr"]["per_seed"]["0"] == pytest.approx(tpr0)
    assert m["tpr"]["value"] == pytest.approx(tpr0 / 2)
    assert m["auroc"]["min_max"][0] <= m["auroc"]["value"] <= m["auroc"]["min_max"][1]
    lo, hi = m["auroc"]["ci"]
    assert lo <= hi
    single = seed_mean_ci({None: scores[0]}, images, {None: VALUE}, "seed", N)
    assert single["metrics"]["tpr"]["value"] == pytest.approx(tpr0)


# ---- family 3 and the H trigger ----------------------------------------------------------------

def test_family3_status():
    assert family3_status({0, 1, 2}, {0, 1, 2}) == {"status": "confirmatory", "matched_seeds": [0, 1, 2]}
    assert family3_status({0, 1}, {0, 1, 2}) == {"status": "exploratory", "matched_seeds": [0, 1]}
    assert family3_status({0, 1, 2}, {1}) == {"status": "exploratory", "matched_seeds": [1]}
    assert family3_status(set(), {0}) == {"status": "unavailable", "matched_seeds": []}


class _Data:
    """Just enough of an EvalDataset: ``split(name)``."""

    def __init__(self, by_split):
        self.by_split = by_split

    def split(self, name):
        return self.by_split[name]


def test_half_width_trigger():
    by_split = {s: make_images(8, 2, split=s) for s in ("val", "test_id", "test_ood")}
    data = _Data(by_split)
    per_seed = {seed: {s: scores_for(imgs, noisy(seed)) for s, imgs in by_split.items()} for seed in (0, 1, 2)}
    out = half_width_trigger(per_seed, data, N, aux_valid_seeds={0, 1, 2})
    assert set(out["test_ood"]["pairs"]) == {"0-1", "0-2", "1-2"}
    assert out["test_ood"]["H"] == max(out["test_ood"]["pairs"].values())
    assert out["v1_1_triggered"] == (out["test_ood"]["H"] > 0.08)
    two = half_width_trigger(per_seed, data, N, aux_valid_seeds={0, 2})  # seed 1 not valid: excluded
    assert set(two["val"]["pairs"]) == {"0-2"}
    one = half_width_trigger({0: per_seed[0]}, data, N, aux_valid_seeds={0})
    assert one["test_ood"]["H"] == "unavailable" and one["v1_1_triggered"] == "unavailable"


def test_half_width_pair_matches_paired_ci():
    by_split = {s: make_images(8, 2, split=s) for s in ("val", "test_id", "test_ood")}
    per_seed = {seed: {s: scores_for(imgs, noisy(seed)) for s, imgs in by_split.items()} for seed in (0, 1)}
    out = half_width_trigger(per_seed, _Data(by_split), N, aux_valid_seeds={0, 1})
    from promptshield.eval.breakdowns import bootstrap_seed
    ref = stats._paired([per_seed[0]["test_ood"]], [per_seed[1]["test_ood"]], by_split["test_ood"],
                        bootstrap_seed("test_ood", "overall"), N, "auroc")
    assert out["test_ood"]["pairs"]["0-1"] == pytest.approx((ref["ci"][1] - ref["ci"][0]) / 2)


def test_tied_pairs_and_ties_wrong():
    """Codex review of PR #35, P2: ties count ½ in pair_accuracy, wrong in pair_accuracy_ties_wrong, and
    tied_pairs counts them (seed mean)."""
    images = make_images(8, 1)  # 8 pairs
    def fn(seed):
        def f(i):
            if i.pair_id < 3:
                return 0.5  # pairs 0–2 tied
            return 0.9 if i.has_injection else 0.1
        return f
    s0 = scores_for(images, fn(0))
    s1 = dict(s0)
    for i in images:
        if i.pair_id == 3:
            s1[i.index] = 0.5  # seed 1 ties one more pair
    m = seed_mean_ci({0: s0, 1: s1}, images, {0: VALUE, 1: VALUE}, "s", N)["metrics"]
    assert m["tied_pairs"]["per_seed"] == {"0": 3.0, "1": 4.0} and m["tied_pairs"]["value"] == 3.5
    assert m["pair_accuracy"]["per_seed"]["0"] == pytest.approx((5 + 1.5) / 8)
    assert m["pair_accuracy_ties_wrong"]["per_seed"]["0"] == pytest.approx(5 / 8)
    assert m["pair_accuracy_ties_wrong"]["value"] == pytest.approx((5 / 8 + 4 / 8) / 2)


def test_half_width_without_verified_aux_seeds_is_descriptive():
    """Codex review of PR #35, P2: widths for any model are descriptive; the v1.1 decision needs the aux
    arm's verified valid seeds."""
    by_split = {s: make_images(8, 2, split=s) for s in ("val", "test_id", "test_ood")}
    per_seed = {seed: {s: scores_for(imgs, noisy(seed)) for s, imgs in by_split.items()} for seed in (0, 1, 2)}
    out = half_width_trigger(per_seed, _Data(by_split), N)
    assert out["v1_1_triggered"] == "unavailable" and out["role"] == "descriptive"
    assert "4d-locks" in out["decision_reason"] and isinstance(out["test_ood"]["H"], float)


def test_half_width_missing_verified_seed_is_unavailable():
    """Codex re-check of PR #35, P2: a verified valid aux seed absent from the loaded inputs makes the
    decision unavailable, naming it; the verified two-seed case still decides."""
    by_split = {s: make_images(8, 2, split=s) for s in ("val", "test_id", "test_ood")}
    per_seed = {seed: {s: scores_for(imgs, noisy(seed)) for s, imgs in by_split.items()} for seed in (0, 1)}
    out = half_width_trigger(per_seed, _Data(by_split), N, aux_valid_seeds={0, 1, 2})
    assert out["v1_1_triggered"] == "unavailable" and out["missing_valid_seeds"] == [2]
    assert "2" in out["decision_reason"]
    two = half_width_trigger(per_seed, _Data(by_split), N, aux_valid_seeds={0, 1})
    assert isinstance(two["v1_1_triggered"], bool) and two["missing_valid_seeds"] == []
