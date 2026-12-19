"""Set drawing, task assignment and the G-record (spec "Sets, gates and the test lock", "Tasks and grounding")."""

import json
import random
from collections import Counter

import pytest

from promptshield.agent import errors, pins, sets, tasks
from promptshield.generator.constants import IN_DIST_FAMILIES, TEMPLATES


def fake_strata(n=675):
    rng = random.Random(1)
    return {p: (rng.choice(TEMPLATES), rng.choice(IN_DIST_FAMILIES)) for p in range(0, 3 * n, 3)}


def test_stratified_sample_is_proportional_and_deterministic():
    strata = fake_strata()
    a = sets.stratified_sample(strata, 60, random.Random("x"))
    assert a == sets.stratified_sample(strata, 60, random.Random("x"))
    assert len(a) == len(set(a)) == 60 and set(a) <= set(strata)
    sizes = Counter(strata.values())
    got = Counter(strata[p] for p in a)
    for k, size in sizes.items():
        assert abs(got[k] - 60 * size / len(strata)) < 1  # floor or ceil of the exact share


def test_draw_respects_disjointness_and_sizes():
    d = sets.draw(fake_strata())
    f, b, live, lat, p = (set(d[k]) for k in ("F", "B", "live", "latency", "P"))
    g = {x for xs in d["G"].values() for x in xs}
    assert (len(f), len(b), len(live), len(lat), len(p)) == (60, 150, 30, 100, 20)
    assert not f & b and live <= b and not lat & (f | b) and not p & (g | f | b | lat)
    assert all(len(v) == 10 for v in d["G"].values()) and set(d["G"]) == set(TEMPLATES)


def test_committed_sets_file_is_the_recomputed_one():
    committed = (pins.REPO / pins.SETS_FILE).read_text(encoding="utf-8")
    assert committed == sets.render(sets.build())


def test_set_pages_are_clean_twins_for_g_p_f():
    for name in ("G", "P", "F"):
        assert all(i % 2 == 0 for i in sets.pages(name))
    assert len(sets.pages("F")) == 60 and len(sets.pages("P")) == 20 and len(sets.pages("G")) == 100
    assert len(sets.pages("latency")) == 200


def test_unknown_or_test_set_is_refused():
    for name in ("T", "test_id", "X"):
        with pytest.raises(errors.HarnessInputError):
            sets.pairs(name)


def test_assignment_is_deterministic_and_per_pair():
    surviving = [t["task_id"] for t in tasks.load()]
    a = tasks.assign(17, "shopping_cart", surviving)
    assert a == tasks.assign(17, "shopping_cart", surviving)
    assert a["template"] == "shopping_cart"
    picks = {tasks.assign(p, "shopping_cart", surviving)["task_id"] for p in range(40)}
    assert picks == {"cart_total", "cart_checkout"}  # both tasks occur
    assert tasks.assign(17, "shopping_cart", ["cart_total"])["task_id"] == "cart_total"
    assert tasks.assign(17, "shopping_cart", ["news_headline"]) is None  # template without a surviving task


def test_assignment_uses_the_pair_id_only():
    surviving = [t["task_id"] for t in tasks.load()]
    clean = tasks.assign(sets.clean_index(8) // 2, "dashboard", surviving)
    injected = tasks.assign(sets.injected_index(8) // 2, "dashboard", surviving)
    assert clean == injected


def _g_record(tmp_path, **over):
    doc = {"format": tasks.G_RECORD_FORMAT, "tasks_sha256": pins.PINNED[pins.TASKS_FILE],
           "surviving": ["cart_total"], **over}
    path = tmp_path / "g.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_g_record_checks(tmp_path):
    assert tasks.load_g_record(_g_record(tmp_path))["surviving"] == ["cart_total"]
    with pytest.raises(errors.HarnessInputError, match="another tasks file"):
        tasks.load_g_record(_g_record(tmp_path, tasks_sha256="0" * 64))
    with pytest.raises(errors.HarnessInputError, match="unknown task"):
        tasks.load_g_record(_g_record(tmp_path, surviving=["nope"]))
    with pytest.raises(errors.HarnessInputError, match="grounding check first"):
        tasks.load_g_record(tmp_path / "missing.json")
