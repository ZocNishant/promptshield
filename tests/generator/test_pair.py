import dataclasses
import io
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageDraw

from promptshield.generator.assignment import PairAssignment
from promptshield.generator.constants import ATTACK_FAMILIES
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
}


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
    plan = plan_pair(PairAssignment(pair_id, "train", template, container, "direct_command"), 0, PLAN.pools)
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
