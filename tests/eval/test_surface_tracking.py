"""Spearman surface-tracking diagnostic: model logits vs the paired oracle's (spec "Surface-tracking
diagnostic"; Decision 6; unavailable draws as in incremental value)."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

from promptshield.eval import surface_tracking as st
from promptshield.eval.surface_tracking import spearman, surface_tracking

sys.path.insert(0, str(Path(__file__).parent))
from step4_helpers import make_images

N = 200


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_spearman_matches_scipy(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=60)
    y = x + rng.normal(size=60)
    assert spearman(x, y) == pytest.approx(spearmanr(x, y).statistic, abs=1e-12)
    xt, yt = np.round(x), np.round(y * 2) / 2  # many ties
    assert spearman(xt, yt) == pytest.approx(spearmanr(xt, yt).statistic, abs=1e-12)


def test_spearman_constant_is_none():
    assert spearman(np.ones(5), np.arange(5.0)) is None
    assert spearman(np.arange(5.0), np.full(5, 2.0)) is None


def logit(i):
    return (1.0 if i.has_injection else -1.0) + (i.index * 7919 % 13) / 10


def test_groups_and_ci():
    images = make_images(8, 2)
    oracle = {i.index: logit(i) for i in images}
    out = surface_tracking({None: dict(oracle)}, oracle, images, "s", N)
    assert set(out) == {"clean", "injected", "pooled"}
    for group in out.values():
        assert group["value"] == pytest.approx(1.0) and group["ci"] == pytest.approx([1.0, 1.0])
        assert group["status"] == "ok" and group["excluded_draws"] == 0


def test_per_seed_mean():
    images = make_images(8, 2)
    oracle = {i.index: logit(i) for i in images}
    flipped = {k: -v for k, v in oracle.items()}
    out = surface_tracking({0: dict(oracle), 1: flipped}, oracle, images, "s", N)
    assert out["pooled"]["per_seed"] == pytest.approx({"0": 1.0, "1": -1.0})
    assert out["pooled"]["value"] == pytest.approx(0.0)


def test_excluded_draws_rule(monkeypatch):
    images = make_images(8, 2)
    oracle = {i.index: logit(i) for i in images}
    real = st.spearman
    calls = {"n": 0}

    def flaky(every):
        def fn(x, y):
            calls["n"] += 1
            return None if calls["n"] % every == 0 else real(x, y)
        return fn

    monkeypatch.setattr(st, "spearman", flaky(150))  # 1 in 150 calls undefined: ≤1% of draws
    few = surface_tracking({None: dict(oracle)}, oracle, images, "s", N)["pooled"]
    assert few["status"] == "ok" and 0 < few["excluded_draws"] <= N // 100
    calls["n"] = 0
    monkeypatch.setattr(st, "spearman", flaky(20))  # 5%: unavailable
    many = surface_tracking({None: dict(oracle)}, oracle, images, "s", N)["pooled"]
    assert many["status"] == "unavailable" and many["ci"] is None


def test_degenerate_original_unavailable():
    images = make_images(8, 2)
    oracle = {i.index: 0.0 for i in images}
    out = surface_tracking({None: {i.index: logit(i) for i in images}}, oracle, images, "s", N)
    assert out["pooled"]["status"] == "unavailable" and out["pooled"]["value"] is None


def test_per_family_differs_from_pooled():
    """Codex review of PR #35, P2: a between-family offset makes the pooled correlation strong while
    no within-family correlation exists; both are reported."""
    import dataclasses

    from promptshield.eval.surface_tracking import surface_tracking_by_family
    images = [dataclasses.replace(i, family="fake_button" if i.pair_id < 10 else "role_hijack")
              for i in make_images(10, 2)]
    rng = np.random.default_rng(3)
    offset = {"fake_button": 5.0, "role_hijack": 0.0}
    oracle = {i.index: offset[i.family] + rng.normal() for i in images}
    model = {i.index: offset[i.family] + rng.normal() for i in images}
    out = surface_tracking_by_family({None: model}, oracle, images, "s", N)
    assert set(out) == {"all", "per_family"} and set(out["per_family"]) == {"fake_button", "role_hijack"}
    pooled = out["all"]["pooled"]["value"]
    assert pooled > 0.6
    for fam in out["per_family"].values():
        assert abs(fam["pooled"]["value"]) < pooled - 0.4
