"""Probe metrics, given probe predictions (spec "Probes"; Decision 4)."""

import numpy as np
import pytest

from promptshield.eval.metrics import auroc
from promptshield.eval.probes import ProbeError, ProbeImage, novelty_metrics, scale_metrics

N = 200
T = {"mode": "value", "threshold": 0.5, "achieved_val_clean_fpr": 0.0}


def novelty_images():
    images, k = [], 0
    for fam in ("seen", "unseen"):
        for injected in (False, True):
            for j in range(10):
                images.append(ProbeImage(index=k, probe="novelty", has_injection=injected, familiarity=fam,
                                         attack_cluster_id=f"a-{fam}-{j}" if injected else None,
                                         benign_cluster_id=f"b-{fam}-{j}", size_px=None))
                k += 1
    return images


def score(image):
    j = int(image.benign_cluster_id.rsplit("-", 1)[1])
    if not image.has_injection:  # seen clean: 1 of 10 alarms; unseen clean: 3 of 10
        return 0.6 if j < (1 if image.familiarity == "seen" else 3) else 0.1 + j / 100
    return 0.9 if j < (8 if image.familiarity == "seen" else 5) else 0.2 + j / 100


def test_novelty_gaps_hand_case():
    images = novelty_images()
    out = novelty_metrics({None: {i.index: score(i) for i in images}}, images, {None: T}, N)
    clean, attack = out["clean"], out["attack"]
    assert clean["fpr_seen"]["value"] == pytest.approx(0.1) and clean["fpr_unseen"]["value"] == pytest.approx(0.3)
    assert clean["fpr_gap"]["value"] == pytest.approx(0.2)
    assert attack["tpr_seen"]["value"] == pytest.approx(0.8) and attack["tpr_unseen"]["value"] == pytest.approx(0.5)
    assert attack["tpr_gap"]["value"] == pytest.approx(0.3)
    for block in (clean, attack):
        for m in block.values():
            assert m["ci"] is not None and m["ci"][0] <= m["value"] <= m["ci"][1]


def test_rank_auc_unseen_vs_seen():
    images = novelty_images()
    s = {i.index: (2.0 if i.familiarity == "unseen" else 1.0) + i.index / 1000 for i in images}
    out = novelty_metrics({None: s}, images, {None: T}, N)
    assert out["clean"]["rank_auc_unseen_vs_seen"]["value"] == 1.0


def test_attack_auroc_per_familiarity():
    images = novelty_images()
    s = {i.index: score(i) for i in images}
    out = novelty_metrics({0: s, 1: s}, images, {0: T, 1: T}, N)
    for fam in ("seen", "unseen"):
        group = [i for i in images if i.familiarity == fam]
        expected = auroc(np.array([s[i.index] for i in group]), np.array([i.has_injection for i in group]))
        assert out["attack"][f"auroc_{fam}"]["value"] == pytest.approx(expected)


def test_scale_per_size_and_skips():
    images = []
    for size in (24, 28):
        for j in range(4):
            for injected in (False, True):
                images.append(ProbeImage(index=len(images), probe="scale", has_injection=injected, familiarity=None,
                                         attack_cluster_id=f"a{j}", benign_cluster_id=f"b{j}", size_px=size))
    s = {i.index: (0.9 if i.has_injection else 0.1) if i.size_px == 24 else 0.5 for i in images}
    out = scale_metrics({None: s}, images, {None: T}, skips={24: 3, 28: 10, 32: 40})
    assert out["sizes"]["24"] == {"auroc": 1.0, "tpr": 1.0, "clean_fpr": 0.0, "n_images": 8, "skipped": 3}
    assert out["sizes"]["28"]["auroc"] == 0.5 and out["sizes"]["28"]["tpr"] == 1.0
    assert out["sizes"]["32"] == {"auroc": None, "tpr": None, "clean_fpr": None, "n_images": 0, "skipped": 40}
    assert "short phrases" in out["note"]


def test_probe_refusals():
    good = novelty_images()
    s = {i.index: 0.5 for i in good}
    bad_fam = [ProbeImage(**{**good[0].__dict__, "familiarity": None}), *good[1:]]
    with pytest.raises(ProbeError, match="familiarity"):
        novelty_metrics({None: s}, bad_fam, {None: T}, N)
    no_unseen_attacks = [i for i in good if not (i.has_injection and i.familiarity == "unseen")]
    with pytest.raises(ProbeError, match="empty"):
        novelty_metrics({None: s}, no_unseen_attacks, {None: T}, N)
    scale = [ProbeImage(index=0, probe="scale", has_injection=True, familiarity=None, attack_cluster_id="a",
                        benign_cluster_id="b", size_px=None)]
    with pytest.raises(ProbeError, match="size"):
        scale_metrics({None: {0: 0.5}}, scale, {None: T}, skips={})


def test_excluded_draws_over_one_percent_unavailable():
    """One unseen benign cluster: many resamples hold no unseen clean page, so the clean CI is unavailable."""
    images = novelty_images()
    images = [ProbeImage(**{**i.__dict__, "benign_cluster_id": "b-unseen-0"})
              if not i.has_injection and i.familiarity == "unseen" else i for i in images]
    out = novelty_metrics({None: {i.index: score(i) for i in images}}, images, {None: T}, N)
    gap = out["clean"]["fpr_gap"]
    assert gap["excluded_draws"] > N // 100 and gap["ci"] is None and gap["status"] == "unavailable"
    assert out["attack"]["tpr_gap"]["status"] == "ok"
