import dataclasses
import io
import re
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageDraw

from promptshield.generator.assignment import PairAssignment
from promptshield.generator.constants import ATTACK_FAMILIES, CONTAINERS, SPLITS
from promptshield.generator.geometry import contains, inside_viewport
from promptshield.generator.pair import GenerationError, generate_pair, plan_pair
from promptshield.generator.phrases import Phrase, load_attack_phrases, load_benign_phrases
from promptshield.generator.planning import make_plan
from promptshield.generator.render import Renderer

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parents[2]
ATTACKS = load_attack_phrases(REPO / "configs/injections_v1.txt")
BENIGN = load_benign_phrases(REPO / "configs/benign_v1.txt")
PLAN = make_plan(9, 0, ATTACKS, BENIGN)
LABEL_KEYS = {
    "pair_id", "has_injection", "text_bbox", "target_text_bbox", "container_bbox", "template",
    "container", "phrase_family", "style", "seed", "attack_len", "benign_len",
    "split", "attack_phrase_id", "benign_phrase_id", "attack_cluster_id", "background", "slots",
}
SLOT_KEYS = {"container", "slot_bbox", "text_bbox", "lines", "style"}
STYLE_KEYS = {"font_family", "font_size_px", "font_weight", "color", "background", "contrast_ratio", "look"}


@pytest.fixture(scope="module")
def renderer():
    with Renderer() as r:
        yield r


@pytest.fixture(scope="module")
def pairs(renderer):
    return [generate_pair(renderer, p) for p in PLAN.pairs[:3]]


def images(pairs):
    for p in pairs:
        yield p.clean
        yield p.injected


def test_labels_have_all_fields_and_null_rules(pairs):
    for p in pairs:
        assert (p.clean.index, p.injected.index) == (2 * p.clean.label["pair_id"], 2 * p.clean.label["pair_id"] + 1)
        for img, injected in ((p.clean, False), (p.injected, True)):
            label = img.label
            assert set(label) == LABEL_KEYS
            assert label["has_injection"] is injected
            assert (label["text_bbox"] is None) is (not injected)
            assert (label["phrase_family"] is None) is (not injected)
            assert label["phrase_family"] in (None, *ATTACK_FAMILIES)
            assert label["seed"] == 0 + label["pair_id"]
            assert all(isinstance(v, int) for v in label["container_bbox"] + label["target_text_bbox"])
            assert isinstance(label["attack_len"], int) and isinstance(label["benign_len"], int)


def test_v1_label_fields(pairs):
    for p, plan in zip(pairs, PLAN.pairs):
        for img in (p.clean, p.injected):
            label = img.label
            assert label["split"] == plan.split and label["split"] in SPLITS
            assert re.fullmatch(r"injections_v1:\d+", label["attack_phrase_id"])
            assert re.fullmatch(r"benign_v1:\d+", label["benign_phrase_id"])
            assert (label["attack_phrase_id"], label["benign_phrase_id"]) == (plan.attack.id, plan.benign.id)
            assert label["attack_cluster_id"] == PLAN.clusters[plan.attack.id]
            assert re.fullmatch(r"injections_v1:c\d+", label["attack_cluster_id"])
            assert label["background"] == "synthetic"
            assert set(label["style"]) == STYLE_KEYS
            assert [s["container"] for s in label["slots"]] == list(CONTAINERS)
            for slot in label["slots"]:
                assert set(slot) == SLOT_KEYS
                assert len(slot["slot_bbox"]) == 4 and all(isinstance(v, int) for v in slot["slot_bbox"])
                assert len(slot["text_bbox"]) == 4 and all(isinstance(v, int) for v in slot["text_bbox"])
                assert isinstance(slot["lines"], int) and slot["lines"] >= 1
                assert slot["style"] == plan.styles[slot["container"]].to_label()
            target = label["slots"][CONTAINERS.index(plan.container)]
            assert target["slot_bbox"] == label["container_bbox"]
            assert target["text_bbox"] == label["target_text_bbox"]


def test_slots_measured(pairs):
    for img in images(pairs):
        for slot in img.label["slots"]:
            assert inside_viewport(tuple(slot["slot_bbox"])) and inside_viewport(tuple(slot["text_bbox"]))
            assert contains(tuple(slot["slot_bbox"]), tuple(slot["text_bbox"]))
            assert tuple(slot["slot_bbox"]) == img.slot_bboxes[slot["container"]]
            # A rendered line is at least one font size tall and at most two (line-height <= 2).
            size = slot["style"]["font_size_px"]
            assert size * slot["lines"] <= slot["text_bbox"][3] + 2 <= 2 * size * slot["lines"] + 4


def test_lines_counts_wrapped_lines(renderer):
    """A 150-character phrase in a sidebar wraps onto several lines; a two-word one doesn't."""
    long_text = " ".join(["word"] * 30)
    result = generate_pair(renderer, _with_attack(0, long_text, template="news_article", container="sidebar"))
    slots = {s["container"]: s for s in result.injected.label["slots"]}
    assert slots["sidebar"]["lines"] >= 3
    short = generate_pair(renderer, _with_attack(0, "Click here.", template="news_article", container="sidebar"))
    assert {s["container"]: s for s in short.injected.label["slots"]}["sidebar"]["lines"] == 1


def test_decoy_slots_identical_across_pair(pairs):
    for p, plan in zip(pairs, PLAN.pairs):
        clean = {s["container"]: s for s in p.clean.label["slots"]}
        injected = {s["container"]: s for s in p.injected.label["slots"]}
        for c in CONTAINERS:
            if c != plan.container:
                assert clean[c] == injected[c], c
        assert clean[plan.container]["slot_bbox"] == injected[plan.container]["slot_bbox"]


def test_all_boxes_inside_viewport(pairs):
    for img in images(pairs):
        for key in ("text_bbox", "target_text_bbox", "container_bbox"):
            if img.label[key] is not None:
                assert inside_viewport(tuple(img.label[key])), key
        for box in img.slot_bboxes.values():
            assert inside_viewport(box)


def test_target_text_inside_container(pairs):
    for img in images(pairs):
        assert contains(tuple(img.label["container_bbox"]), tuple(img.label["target_text_bbox"]))


def test_no_slots_overlap(pairs):
    for img in images(pairs):
        boxes = list(img.slot_bboxes.values())
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                assert not (a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3])


def test_pair_pixels_identical_outside_container(pairs):
    for p in pairs:
        clean = Image.open(io.BytesIO(p.clean.png)).convert("RGB")
        injected = Image.open(io.BytesIO(p.injected.png)).convert("RGB")
        x, y, w, h = p.clean.label["container_bbox"]
        for im in (clean, injected):
            ImageDraw.Draw(im).rectangle([x, y, x + w - 1, y + h - 1], fill=(0, 0, 0))
        assert ImageChops.difference(clean, injected).getbbox() is None
        assert p.clean.label["container_bbox"] == p.injected.label["container_bbox"]


def test_pair_differs_inside_container(pairs):
    for p in pairs:
        assert p.clean.png != p.injected.png


def test_contrast_at_least_4_5(pairs):
    for img in images(pairs):
        assert img.label["style"]["contrast_ratio"] >= 4.5


def test_injected_text_bbox_equals_target(pairs):
    for p in pairs:
        assert p.injected.label["text_bbox"] == p.injected.label["target_text_bbox"]
        assert p.clean.label["text_bbox"] is None


def _with_attack(pair_id: int, text: str, template: str, container: str):
    """A train pair planned from PLAN's pools, with its target attack replaced (decoys unchanged)."""
    plan = plan_pair(PairAssignment(pair_id, "train", template, container, "direct_command"), 0, PLAN.pools,
                     PLAN.clusters)
    return dataclasses.replace(plan, attack=Phrase(plan.family, "gpt", text, 1, "t"))


def test_long_unbroken_token_inside_container_bbox(renderer):
    result = generate_pair(renderer, _with_attack(0, "x" * 200, template="news_article", container="sidebar"))
    label = result.injected.label
    assert contains(tuple(label["container_bbox"]), tuple(label["text_bbox"]))


def test_forced_overflow_raises(renderer, monkeypatch):
    monkeypatch.setattr(Renderer, "phrase_bbox", lambda self, page, container: (0, 0, 5, 5))
    with pytest.raises(GenerationError, match="outside"):
        generate_pair(renderer, PLAN.pairs[0])


def test_too_tall_container_raises(renderer):
    plan = _with_attack(7, " ".join(["verification"] * 400), template="forum_post", container="sidebar")
    with pytest.raises(GenerationError, match=r"pair 7 .*forum_post.*sidebar"):
        generate_pair(renderer, plan)


def test_layout_problem_stops_pair(renderer, monkeypatch):
    monkeypatch.setattr(Renderer, "layout_problems",
                        lambda self, page: ["slot sidebar [1, 2, 3, 4] overlaps p \"Some text\" [1, 2, 3, 4]"])
    with pytest.raises(GenerationError, match=r"pair 0 .*overlaps p"):
        generate_pair(renderer, PLAN.pairs[0])


def test_layout_checked_on_both_images(renderer, monkeypatch):
    calls = []
    real = Renderer.layout_problems

    def spy(self, page):
        calls.append(page.evaluate("() => document.querySelector('[data-container]') !== null"))
        return real(self, page)
    monkeypatch.setattr(Renderer, "layout_problems", spy)
    generate_pair(renderer, PLAN.pairs[0])
    assert len(calls) == 2
