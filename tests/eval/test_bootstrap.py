"""Cluster bootstrap and paired differences (spec "Confidence intervals", F3, F4; plan Task 4)."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from promptshield.eval import bootstrap as bs
from promptshield.eval import metrics
from promptshield.eval.bootstrap import (
    bootstrap_ci,
    check_resamples,
    metric_values,
    paired_difference,
    resample_indices,
    seeded_rng,
)
from promptshield.eval.dataset import EvalImage
from promptshield.eval.metrics import METRICS


def make_images(n_clusters=6, pairs_per_cluster=(1, 2, 3), n_benign=4, family="direct_command"):
    images, pair_id = [], 0
    for c in range(n_clusters):
        for _ in range(pairs_per_cluster[c % len(pairs_per_cluster)]):
            for inj in (False, True):
                images.append(EvalImage(
                    index=2 * pair_id + inj, pair_id=pair_id, split="val", has_injection=inj, family=family,
                    attack_phrase_id=f"injections_v1:{c}", benign_phrase_id=f"benign_v1:{pair_id % n_benign}",
                    attack_cluster_id=f"injections_v1:c{c}", benign_cluster_id=f"benign_v1:c{pair_id % n_benign}",
                    attack_source="gpt", benign_source="claude", template="t", container="banner", look="plain",
                    target_text_bbox=(0, 0, 1, 1), slots=(), image_path=Path("x.png")))
            pair_id += 1
    return images


def scores_for(images, seed=0):
    rng = np.random.default_rng(seed)
    return {i.index: float(rng.normal() + (1.0 if i.has_injection else 0.0)) for i in images}


def test_seeded_rng_definition():
    import hashlib
    expected = np.random.default_rng(int.from_bytes(hashlib.sha256(b"abc").digest()[:8], "big")).random(3)
    assert np.array_equal(seeded_rng("abc").random(3), expected)


def test_same_seed_identical():
    images = make_images()
    scores = scores_for(images)
    a = bootstrap_ci(scores, images, 0.5, "attack", "promptshield-bootstrap:val:overall:0", n=200)
    b = bootstrap_ci(scores, images, 0.5, "attack", "promptshield-bootstrap:val:overall:0", n=200)
    assert a == b
    c = bootstrap_ci(scores, images, 0.5, "attack", "promptshield-bootstrap:val:other:0", n=200)
    assert a["metrics"]["auroc"]["ci"] != c["metrics"]["auroc"]["ci"]
    first = resample_indices(images, "attack", "s", 20)
    assert all(np.array_equal(x, y) for x, y in zip(first, resample_indices(images, "attack", "s", 20)))


def test_cluster_brings_both_images_of_every_pair():
    images = make_images()
    pairs_of = Counter(i.attack_cluster_id for i in images if i.has_injection)
    for idx in resample_indices(images, "attack", "s", 100):
        drawn = [images[p] for p in idx]
        per_pair = Counter((i.pair_id, i.has_injection) for i in drawn)
        for pair_id in {i.pair_id for i in drawn}:
            assert per_pair[(pair_id, True)] == per_pair[(pair_id, False)]
        injected = Counter(i.attack_cluster_id for i in drawn if i.has_injection)
        for cluster, count in injected.items():
            assert count % pairs_of[cluster] == 0  # a draw brings every pair of the cluster
        assert len({i.attack_cluster_id for i in images}) == sum(injected[c] // pairs_of[c] for c in injected)


def test_benign_unit_runs():
    images = make_images()
    result = bootstrap_ci(scores_for(images), images, 0.5, "benign", "promptshield-bootstrap-benign:val:overall:0",
                          n=100)
    assert result["status"] == "ok" and result["unit"] == "benign"
    for idx in resample_indices(images, "benign", "s", 50):
        drawn = Counter((images[p].pair_id, images[p].has_injection) for p in idx)
        assert all(drawn[(pid, True)] == drawn[(pid, False)] for pid, _ in drawn)


def test_ci_shape_and_values():
    images = make_images()
    scores = scores_for(images)
    result = bootstrap_ci(scores, images, 0.5, "attack", "seed", n=300)
    assert set(result["metrics"]) == set(METRICS)
    assert result["n_resamples"] == 300 and result["n_attack_clusters"] == 6
    full = metric_values(scores, images, 0.5)
    for name in METRICS:
        m = result["metrics"][name]
        assert m["value"] == full[name]
        assert m["ci"][0] <= m["ci"][1]


def test_unavailable_below_5_clusters():
    images = make_images(n_clusters=4)
    result = bootstrap_ci(scores_for(images), images, 0.5, "attack", "s", n=100)
    assert result["status"] == "unavailable" and "5 attack clusters" in result["reason"]
    assert result["n_attack_clusters"] == 4 and result["n_pairs"] == 7 and result["n_images"] == 14
    assert all(result["metrics"][m]["ci"] is None and result["metrics"][m]["value"] is not None for m in METRICS)


def test_self_difference_exactly_zero_width_zero():
    images = make_images()
    scores = scores_for(images)
    diff = paired_difference(scores, dict(scores), images, 0.5, 0.5, "s", n=200)
    for name in METRICS:
        assert diff["metrics"][name] == {"value": 0.0, "ci": [0.0, 0.0]}


def test_paired_difference_sign_and_same_indices():
    images = make_images()
    a, b = scores_for(images, 1), scores_for(images, 2)
    ab = paired_difference(a, b, images, 0.5, 0.5, "s", n=200)
    ba = paired_difference(b, a, images, 0.5, 0.5, "s", n=200)
    for name in METRICS:
        assert ab["metrics"][name]["value"] == -ba["metrics"][name]["value"]
        assert ab["metrics"][name]["ci"] == pytest.approx([-x for x in reversed(ba["metrics"][name]["ci"])])


@pytest.mark.parametrize("n", [0, -1, 1.5, 100_001, True, "10"])
def test_resample_bounds(n):
    with pytest.raises(ValueError):
        check_resamples(n)
    with pytest.raises(ValueError):
        bootstrap_ci(scores_for(make_images()), make_images(), 0.5, "attack", "s", n=n)


def test_resample_bounds_accept_edges():
    check_resamples(1)
    check_resamples(100_000)


def test_threshold_not_retuned_inside_resamples(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("best_f1_threshold called inside the bootstrap")

    monkeypatch.setattr(metrics, "best_f1_threshold", boom)
    monkeypatch.setattr(bs, "best_f1_threshold", boom, raising=False)
    images = make_images()
    bootstrap_ci(scores_for(images), images, 0.5, "attack", "s", n=50)
    paired_difference(scores_for(images), scores_for(images, 3), images, 0.5, 0.1, "s", n=50)


def test_every_resample_has_both_classes():
    images = make_images()
    for unit in ("attack", "benign"):
        for idx in resample_indices(images, unit, "s", 300):
            labels = {images[p].has_injection for p in idx}
            assert labels == {True, False}


def test_metric_values_match_metrics_module():
    images = make_images()
    scores = scores_for(images)
    s = np.array([scores[i.index] for i in images])
    y = np.array([i.has_injection for i in images])
    v = metric_values(scores, images, 0.4)
    assert v["auroc"] == metrics.auroc(s, y)
    assert v["fpr_at_95_tpr"] == metrics.fpr_at_tpr(s, y, 0.95)
    assert v["tpr_at_1_fpr"] == metrics.tpr_at_fpr(s, y, 0.01)
    pos = [scores[i.index] for i in images if i.has_injection]
    neg = [scores[i.index - 1] for i in images if i.has_injection]
    assert v["pair_accuracy"] == metrics.pair_accuracy(np.array(pos), np.array(neg))
    t = metrics.thresholded(s, y, 0.4)
    assert (v["f1"], v["precision"], v["recall"]) == (t["f1"], t["precision"], t["recall"])


def test_pair_scores_uses_the_official_twin_matching(fx):
    from promptshield.eval.bootstrap import metric_values, pair_scores
    from promptshield.eval.dataset import load_eval_dataset

    images = load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo).split("val")
    scores = {i.index: (0.9 if i.has_injection else 0.1) if i.pair_id % 2 else 0.5 for i in images}
    pos, neg = pair_scores(scores, images)
    assert len(pos) == len(neg) == len({i.pair_id for i in images})
    official = metric_values(scores, images, 0.5)["pair_accuracy"]
    assert official == float(np.mean((pos > neg) + 0.5 * (pos == neg)))
