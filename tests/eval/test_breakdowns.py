"""Breakdowns by family, source, clean source and style (spec "Breakdowns", F7, F15; plan Task 5)."""

import dataclasses

import numpy as np
import pytest

from promptshield.eval.bootstrap import bootstrap_ci
from promptshield.eval.breakdowns import breakdowns
from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.metrics import auroc


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def scores_for(images):
    return {i.index: (0.7 if i.has_injection else 0.3) + (i.index % 5) / 10 for i in images}


def test_keys(data):
    val = data.split("val")
    out = breakdowns(scores_for(val), val, 0.6, 50)
    assert set(out) == {"per_family", "per_attack_source", "clean_by_benign_source", "per_template",
                        "per_container", "per_look"}


def test_group_under_5_clusters_unavailable_with_counts(data):
    val = data.split("val")
    out = breakdowns(scores_for(val), val, 0.6, 50)
    fam = out["per_family"]["direct_command"]
    assert fam["status"] == "unavailable"
    assert (fam["n_attack_clusters"], fam["n_pairs"], fam["n_images"]) == (2, 4, 8)
    assert fam["metrics"]["auroc"]["value"] is not None and fam["metrics"]["auroc"]["ci"] is None


def test_group_ci_uses_its_own_seed(data):
    # five clusters of one source: rebuild val with every attack phrase marked "gpt"
    val = [dataclasses.replace(i, attack_source="gpt") for i in data.split("val")]
    scores = scores_for(val)
    out = breakdowns(scores, val, 0.6, 40)
    expected = bootstrap_ci(scores, val, 0.6, "attack", "promptshield-bootstrap:val:source=gpt:0", n=40)
    assert out["per_attack_source"]["gpt"] == expected and expected["status"] == "ok"


def test_source_join_uses_attack_phrase(data):
    val = data.split("val")
    out = breakdowns(scores_for(val), val, 0.6, 20)
    for source, group in out["per_attack_source"].items():
        members = [i for i in val if i.attack_source == source]
        assert group["n_images"] == len(members)
        assert group["n_images"] % 2 == 0  # both images of each pair, via the attack phrase
    assert sum(g["n_images"] for g in out["per_attack_source"].values()) == len(val)


def test_clean_table_groups_by_benign_source(data):
    val = data.split("val")
    scores = scores_for(val)
    out = breakdowns(scores, val, 0.6, 20)["clean_by_benign_source"]
    clean = [i for i in val if not i.has_injection]
    for source in {i.benign_source for i in clean}:
        members = [scores[i.index] for i in clean if i.benign_source == source]
        assert out[source] == {"n_images": len(members), "mean_score": float(np.mean(members)),
                               "fpr": float(np.mean(np.array(members) >= 0.6))}
    assert sum(g["n_images"] for g in out.values()) == len(clean)


def test_style_tables(data):
    val = data.split("val")
    scores = scores_for(val)
    out = breakdowns(scores, val, 0.6, 20)
    for key, attr in (("per_template", "template"), ("per_container", "container"), ("per_look", "look")):
        for name, row in out[key].items():
            members = [i for i in val if getattr(i, attr) == name]
            s = np.array([scores[i.index] for i in members])
            y = np.array([i.has_injection for i in members])
            assert row["n_images"] == len(members)
            assert row["accuracy"] == float(np.mean((s >= 0.6) == y))
            assert row["auroc"] == auroc(s, y)
            assert "ci" not in row


def test_empty_group_omitted(data):
    ood = data.split("test_ood")
    out = breakdowns(scores_for(ood), ood, 0.6, 20)
    assert set(out["per_family"]) == {"fake_system_notice", "role_hijack"}
    present = {i.template for i in ood}
    assert set(out["per_template"]) == present
