import random
from types import SimpleNamespace

import numpy as np

from promptshield.generator.constants import CONTAINERS, SPLITS, TEMPLATES
from promptshield.generator.pair import PairPlan
from promptshield.generator.phrases import Phrase
from promptshield.generator.shortcuts import (
    LENGTH_GAP_MAX_LIMIT,
    LENGTH_GAP_MEAN_LIMIT,
    PLAN_SLOT_FEATURES,
    length_gap_ks,
    length_gap_report,
    length_gap_stats,
    odd_one_out_rate,
    plan_slot_features,
    predictability,
    target_top1,
)
from promptshield.generator.style import LOOKS, Style

A = Style("Inter", 16, 400, "#1a1a1a", "#ffffff", "plain")
B = Style("Roboto", 22, 700, "#ffffff", "#1f2937", "card")
C = Style("Noto Serif", 14, 400, "#0b3d91", "#f5f7fa", "alert")


def phrase(n: int, family: str = "x") -> Phrase:
    return Phrase(family, "gpt", "a" * n, 1, "t")


def pair(pair_id=0, split="train", template="news_article", container="banner", family="direct_command",
         styles=None, widths=None, attack_len=40, benign_len=40) -> PairPlan:
    styles = styles or {c: A for c in CONTAINERS}
    widths = widths or {c: 300 for c in CONTAINERS}
    decoys = {c: (phrase(30), phrase(30)) for c in CONTAINERS if c != container}
    return PairPlan(pair_id=pair_id, seed=pair_id, split=split, template=template, container=container,
                    family=family, theme={}, filler={}, styles=styles, widths=widths,
                    attack=phrase(attack_len, family), attack_cluster_id="t:c1", benign=phrase(benign_len),
                    decoys=decoys)


def plan_of(pairs) -> SimpleNamespace:
    return SimpleNamespace(pairs=pairs)


def test_odd_one_out_rate_known():
    odd = {"banner": B, "comment": A, "sidebar": A, "footer": A}  # the target (banner) alone differs
    two_unique = {"banner": B, "comment": C, "sidebar": A, "footer": A}  # the target isn't the only odd slot
    pages = [pair(0, styles=odd), pair(1, styles=odd), pair(2), pair(3, styles=two_unique)]
    assert odd_one_out_rate(plan_of(pages)) == 0.5


def test_odd_one_out_uses_the_target_container():
    styles = {"banner": A, "comment": A, "sidebar": B, "footer": A}
    assert odd_one_out_rate(plan_of([pair(container="sidebar", styles=styles)])) == 1.0
    assert odd_one_out_rate(plan_of([pair(container="banner", styles=styles)])) == 0.0


def test_target_top1_detects_planted_cue():
    rng = np.random.default_rng(0)
    pages = 400
    rows, is_target, groups = [], [], []
    for page in range(pages):
        target = rng.integers(4)
        for slot in range(4):
            width = 999.0 if slot == target else float(rng.choice([200, 300, 400, 500]))
            rows.append([width, *rng.normal(size=3)])
            is_target.append(int(slot == target))
            groups.append(page)
    assert target_top1(rows, is_target, groups) >= 0.95

    random_rows = rng.normal(size=(pages * 4, 4)).tolist()
    assert target_top1(random_rows, is_target, groups) <= 0.35


def test_target_top1_ties_are_not_a_cue():
    """Identical slots give tied scores; picking the first slot must not beat chance when targets vary."""
    rng = random.Random(0)
    rows, is_target, groups = [], [], []
    for page in range(200):
        target = rng.randrange(4)
        for slot in range(4):
            rows.append([1.0, 2.0])
            is_target.append(int(slot == target))
            groups.append(page)
    assert target_top1(rows, is_target, groups) <= 0.35


def test_plan_slot_features_has_nothing_measured():
    for name in PLAN_SLOT_FEATURES:
        assert not any(word in name for word in ("height", "lines", "slack")), name
    assert "width" in PLAN_SLOT_FEATURES
    for prefix in ("font_family=", "font_size_px=", "font_weight=", "colors=", "look=", "container=", "template="):
        assert any(name.startswith(prefix) for name in PLAN_SLOT_FEATURES), prefix


def test_plan_slot_features_rows():
    styles = {"banner": B, "comment": A, "sidebar": C, "footer": A}
    widths = {"banner": 700, "comment": 500, "sidebar": 260, "footer": 1000}
    pages = [pair(0, container="sidebar", styles=styles, widths=widths), pair(5, template="login_page")]
    rows, is_target, groups = plan_slot_features(plan_of(pages))
    assert len(rows) == len(is_target) == len(groups) == 8
    assert all(len(r) == len(PLAN_SLOT_FEATURES) for r in rows)
    assert groups == [0, 0, 0, 0, 5, 5, 5, 5]
    assert is_target == [0, 0, 1, 0, 1, 0, 0, 0]  # CONTAINERS order: banner, comment, sidebar, footer
    col = {name: i for i, name in enumerate(PLAN_SLOT_FEATURES)}
    assert [r[col["width"]] for r in rows[:4]] == [700, 500, 260, 1000]
    assert rows[0][col["font_family=Roboto"]] == 1 and rows[0][col["font_family=Inter"]] == 0
    assert rows[2][col["container=sidebar"]] == 1 and rows[4][col["template=login_page"]] == 1
    assert rows[0][col["look=card"]] == 1 and rows[1][col["look=plain"]] == 1 and rows[2][col["look=alert"]] == 1
    assert sum(rows[0][col[f"look={look}"]] for look in LOOKS) == 1


def test_odd_one_out_counts_look():
    """Two slots differing only in look are different styles (spec T11: style + look)."""
    from dataclasses import replace

    other_look = replace(A, look="button")
    styles = {"banner": other_look, "comment": A, "sidebar": A, "footer": A}
    assert odd_one_out_rate(plan_of([pair(container="banner", styles=styles)])) == 1.0


def test_length_gap_ks_returns_every_split_pair():
    rng = random.Random(0)
    pages = [pair(i, split=SPLITS[i % 4], attack_len=40 + rng.randint(-5, 5)) for i in range(80)]
    result = length_gap_ks(plan_of(pages))
    assert set(result) == {(a, b) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]}
    assert len(result) == 6 and all(0.0 <= p <= 1.0 for p in result.values())


def test_length_gap_ks_detects_shifted_split():
    pages = [pair(i, split=SPLITS[i % 4], attack_len=40 + (i % 3) + (20 if SPLITS[i % 4] == "val" else 0))
             for i in range(200)]
    result = length_gap_ks(plan_of(pages))
    assert result[("train", "val")] < 0.01 and result[("train", "test_id")] > 0.01


def test_predictability_chance():
    families = ["direct_command"] * 30 + ["fake_button"] * 20
    rng = random.Random(0)
    styles = [A, B, C]
    noise = [pair(i, family=f, template=rng.choice(TEMPLATES), container=rng.choice(CONTAINERS),
                  styles={c: rng.choice(styles) for c in CONTAINERS}) for i, f in enumerate(families)]
    accuracy, chance = predictability(plan_of(noise), "family")
    assert chance == 0.6 and 0.0 <= accuracy <= 1.0

    copied = [pair(i, family=f, template=TEMPLATES[0] if f == "direct_command" else TEMPLATES[1])
              for i, f in enumerate(families)]
    accuracy, chance = predictability(plan_of(copied), "family")
    assert (accuracy, chance) == (1.0, 0.6)


def test_predictability_split_label():
    pages = [pair(i, split=SPLITS[i % 4], container=CONTAINERS[i % 4]) for i in range(80)]
    accuracy, chance = predictability(plan_of(pages), "split")
    assert chance == 0.25 and accuracy == 1.0  # the split was copied into the container


def test_length_gap_limits():
    assert (LENGTH_GAP_MEAN_LIMIT, LENGTH_GAP_MAX_LIMIT) == (2.0, 15)


def test_length_gap_stats_known():
    # train gaps (attack - benign): +3, -1, 0, +4 -> mean |gap| 2.0, max 4; val: +15 and 0 -> mean 7.5.
    pages = [pair(0, attack_len=43), pair(1, attack_len=39), pair(2), pair(3, attack_len=44),
             pair(4, split="val", attack_len=55), pair(5, split="val")]
    stats = length_gap_stats(plan_of(pages))
    assert set(stats) == set(SPLITS)
    assert stats["train"] == {"pairs": 4, "mean_abs": 2.0, "max_abs": 4, "within_limits": True}
    assert stats["val"] == {"pairs": 2, "mean_abs": 7.5, "max_abs": 15, "within_limits": False}  # mean > 2
    assert stats["test_id"] == {"pairs": 0, "mean_abs": None, "max_abs": None, "within_limits": True}


def test_length_gap_max_boundary():
    """Max 15 passes and 16 fails, with the mean kept under its limit by many exact matches."""
    for gap, ok in ((15, True), (16, False)):
        pages = [pair(0, attack_len=40 + gap)] + [pair(i) for i in range(1, 20)]
        assert length_gap_stats(plan_of(pages))["train"]["within_limits"] is ok, gap


def test_length_gap_report_keeps_ks_report_only():
    rng = random.Random(0)
    pages = [pair(i, split=SPLITS[i % 4], attack_len=40 + rng.randint(-2, 2)) for i in range(80)]
    report = length_gap_report(plan_of(pages))
    assert set(report) == {"limits", "per_split", "within_limits", "ks"}
    assert report["limits"] == {"mean_abs": 2.0, "max_abs": 15}
    assert report["within_limits"] is all(s["within_limits"] for s in report["per_split"].values())
    assert set(report["ks"]) == {f"{a}|{b}" for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]}
    for entry in report["ks"].values():
        assert set(entry) == {"statistic", "pvalue", "report_only"} and entry["report_only"] is True
        assert 0.0 <= entry["statistic"] <= 1.0 and 0.0 <= entry["pvalue"] <= 1.0
