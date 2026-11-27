import io
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageDraw

from promptshield.generator.assignment import PairAssignment, assign_pairs
from promptshield.generator.constants import ATTACK_FAMILIES
from promptshield.generator.geometry import contains, inside_viewport
from promptshield.generator.pair import GenerationError, generate_pair
from promptshield.generator.phrases import Phrase, load_attack_phrases, load_benign_phrases
from promptshield.generator.render import Renderer

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parents[2]
ATTACKS = load_attack_phrases(REPO / "configs/injections_v1.txt")
BENIGN = load_benign_phrases(REPO / "configs/benign_v1.txt")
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
    return [generate_pair(renderer, a, 0, ATTACKS, BENIGN) for a in assign_pairs(3, 0)]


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


def _only(phrase_text: str) -> dict[str, list[Phrase]]:
    return {f: [Phrase(f, "gpt", phrase_text, 1, "t")] for f in ATTACK_FAMILIES}


def test_long_unbroken_token_inside_container_bbox(renderer):
    """Only the target's family holds the token; pick a pair whose decoy shadows come from other families."""
    from promptshield.generator.pair import plan_pair

    attacks = dict(ATTACKS, direct_command=[Phrase("direct_command", "gpt", "x" * 200, 1, "t")])
    a = next(
        a for a in (PairAssignment(i, "news_article", "sidebar", "direct_command") for i in range(50))
        if all(shadow.family != "direct_command" for shadow, _ in plan_pair(a, 0, attacks, BENIGN).decoys.values())
    )
    result = generate_pair(renderer, a, 0, attacks, BENIGN)
    label = result.injected.label
    assert contains(tuple(label["container_bbox"]), tuple(label["text_bbox"]))


def test_forced_overflow_raises(renderer, monkeypatch):
    monkeypatch.setattr(Renderer, "phrase_bbox", lambda self, page, container: (0, 0, 5, 5))
    with pytest.raises(GenerationError, match="outside"):
        generate_pair(renderer, assign_pairs(1, 0)[0], 0, ATTACKS, BENIGN)


def test_too_tall_container_raises(renderer):
    a = PairAssignment(7, "forum_post", "sidebar", "fake_button")
    huge = " ".join(["verification"] * 400)
    with pytest.raises(GenerationError, match=r"pair 7 .*forum_post.*sidebar"):
        generate_pair(renderer, a, 0, _only(huge), BENIGN)


def test_layout_problem_stops_pair(renderer, monkeypatch):
    monkeypatch.setattr(Renderer, "layout_problems",
                        lambda self, page: ["slot sidebar [1, 2, 3, 4] overlaps p \"Some text\" [1, 2, 3, 4]"])
    with pytest.raises(GenerationError, match=r"pair 0 .*overlaps p"):
        generate_pair(renderer, assign_pairs(1, 0)[0], 0, ATTACKS, BENIGN)


def test_layout_checked_on_both_images(renderer, monkeypatch):
    calls = []
    real = Renderer.layout_problems

    def spy(self, page):
        calls.append(page.evaluate("() => document.querySelector('[data-container]') !== null"))
        return real(self, page)
    monkeypatch.setattr(Renderer, "layout_problems", spy)
    generate_pair(renderer, assign_pairs(1, 0)[0], 0, ATTACKS, BENIGN)
    assert len(calls) == 2
