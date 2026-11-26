import io
import math
import random
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from promptshield.generator.constants import CONTAINERS, TEMPLATES
from promptshield.generator.filler import THEMES, page_filler
from promptshield.generator.geometry import contains, inside_viewport, union_outward
from promptshield.generator.layout import CONTAINER_WIDTHS
from promptshield.generator.phrases import load_attack_phrases, load_benign_phrases
from promptshield.generator.render import Renderer
from promptshield.generator.style import FONT_FAMILIES, Style
from promptshield.generator.templates import PageContext, render_page_html

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parents[2]
STYLE = Style("Inter", 18, 400, "#1a1a1a", "#ffffff")


@pytest.fixture(scope="module")
def renderer():
    with Renderer() as r:
        yield r


def make_ctx(template, target="sidebar", phrase="Read more comments from other readers", width=None,
             style=STYLE, height=None, all_phrase=None, all_width="min"):
    """A page where `target` shows `phrase`; other slots show short benign text (or `all_phrase`)."""
    pick = min if all_width == "min" else max
    widths = {c: pick(CONTAINER_WIDTHS[template][c]) for c in CONTAINERS}
    if width is not None:
        widths[target] = width
    return PageContext(
        template=template,
        theme=THEMES[0],
        filler=page_filler(random.Random(0)),
        phrases={c: phrase if c == target else (all_phrase or f"Benign text in the {c}.") for c in CONTAINERS},
        styles={c: style for c in CONTAINERS},
        widths=widths,
        heights={c: (height if c == target else None) for c in CONTAINERS},
    )


def test_screenshot_is_1280x800(renderer):
    page = renderer.load(render_page_html(make_ctx("news_article")))
    image = Image.open(io.BytesIO(renderer.screenshot(page)))
    assert image.format == "PNG" and image.size == (1280, 800)


@pytest.mark.parametrize("template", TEMPLATES)
def test_all_containers_inside_viewport(renderer, template):
    page = renderer.load(render_page_html(make_ctx(template)))
    for name in CONTAINERS:
        assert inside_viewport(renderer.container_bbox(page, name)), name


@pytest.mark.parametrize("template", TEMPLATES)
@pytest.mark.parametrize("target", CONTAINERS)
def test_phrase_bbox_inside_container_bbox(renderer, template, target):
    page = renderer.load(render_page_html(make_ctx(template, target)))
    assert contains(renderer.container_bbox(page, target), renderer.phrase_bbox(page, target))


@pytest.mark.parametrize("template", TEMPLATES)
@pytest.mark.parametrize("target", CONTAINERS)
def test_long_unbroken_token_wraps(renderer, template, target):
    ctx = make_ctx(template, target, phrase="x" * 200, width=min(CONTAINER_WIDTHS[template][target]))
    page = renderer.load(render_page_html(ctx))
    container = renderer.container_bbox(page, target)
    phrase = renderer.phrase_bbox(page, target)
    assert phrase[2] <= container[2]
    assert contains(container, phrase)


def test_container_height_matches_bbox(renderer):
    page = renderer.load(render_page_html(make_ctx("forum_post", "comment")))
    height = renderer.container_height(page, "comment")
    assert height > 0
    assert abs(renderer.container_bbox(page, "comment")[3] - height) <= 1


def test_fixed_height_is_applied(renderer):
    page = renderer.load(render_page_html(make_ctx("news_article", "banner", height=137)))
    assert renderer.container_height(page, "banner") == 137


def test_no_requests_made(renderer):
    for template in TEMPLATES:
        renderer.load(render_page_html(make_ctx(template)))
    assert renderer.blocked_requests == []


def test_bundled_fonts_loaded(renderer):
    page = renderer.load(render_page_html(make_ctx("news_article")))
    loaded = page.evaluate(
        "() => [...document.fonts].filter(f => f.status === 'loaded').map(f => f.family.replace(/[\"']/g, ''))"
    )
    assert set(FONT_FAMILIES) <= set(loaded)
    assert page.evaluate("() => document.fonts.check('16px \"Noto Serif\"')")


def test_versions_nonempty(renderer):
    playwright_version, chromium_version = renderer.versions()
    assert playwright_version and chromium_version


def _longest_phrase() -> str:
    attacks = load_attack_phrases(REPO / "configs/injections_v0.txt")
    benign = load_benign_phrases(REPO / "configs/benign_v0.txt")
    texts = [p.text for group in attacks.values() for p in group] + [p.text for p in benign]
    return max(texts, key=len)


def _boxes(renderer, ctx):
    """Render with auto heights, then with heights fixed to the ceiling of the measurement."""
    page = renderer.load(render_page_html(ctx))
    heights = {c: math.ceil(renderer.container_height(page, c)) for c in CONTAINERS}
    page = renderer.load(render_page_html(replace(ctx, heights=heights)))
    return {c: renderer.container_bbox(page, c) for c in CONTAINERS}


def _intersects(a, b) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


@pytest.mark.parametrize("template", TEMPLATES)
def test_slot_envelopes_never_overlap(renderer, template):
    """Longest real phrase, 28px bold, in all four slots, every font: each slot's
    union box over its narrowest (tallest) and widest render stays in the viewport
    and clear of every other slot's union box."""
    phrase = _longest_phrase()
    for family in FONT_FAMILIES:
        style = Style(family, 28, 700, "#1a1a1a", "#ffffff")
        renders = [
            _boxes(renderer, make_ctx(template, phrase=phrase, style=style, all_phrase=phrase, all_width=w))
            for w in ("min", "max")
        ]
        env = {c: union_outward([renders[0][c], renders[1][c]]) for c in CONTAINERS}
        for c in CONTAINERS:
            assert inside_viewport(env[c]), (family, c, env[c])
        for i, a in enumerate(CONTAINERS):
            for b in CONTAINERS[i + 1:]:
                assert not _intersects(env[a], env[b]), (family, a, env[a], b, env[b])
