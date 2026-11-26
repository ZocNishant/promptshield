import io
import math
import random
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from promptshield.generator.constants import CONTAINERS, TEMPLATES
from promptshield.generator.filler import THEMES, page_filler
from promptshield.generator.geometry import contains, inside_viewport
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


def make_ctx(template, target="sidebar", phrase="Read more comments from other readers", **kw):
    ctx = PageContext(
        template=template,
        theme=THEMES[0],
        filler=page_filler(random.Random(0)),
        phrases={c: (phrase if c == target else f"Benign text in the {c}.") for c in CONTAINERS},
        target=target,
        style=STYLE,
        target_width_px=CONTAINER_WIDTHS[template][target][0],
        target_height_px=None,
    )
    return replace(ctx, **kw)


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
    ctx = make_ctx(template, target, phrase="x" * 200, target_width_px=min(CONTAINER_WIDTHS[template][target]))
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
    page = renderer.load(render_page_html(make_ctx("news_article", "banner", target_height_px=137)))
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


@pytest.mark.parametrize("template", TEMPLATES)
@pytest.mark.parametrize("target", CONTAINERS)
def test_worst_case_target_fits_viewport(renderer, template, target):
    """Longest real phrase, 28px bold, narrowest width, every font: still fits."""
    phrase = _longest_phrase()
    width = min(CONTAINER_WIDTHS[template][target])
    for family in FONT_FAMILIES:
        style = Style(family, 28, 700, "#1a1a1a", "#ffffff")
        ctx = make_ctx(template, target, phrase=phrase, style=style, target_width_px=width)
        height = math.ceil(renderer.container_height(renderer.load(render_page_html(ctx)), target))
        page = renderer.load(render_page_html(replace(ctx, target_height_px=height)))
        container = renderer.container_bbox(page, target)
        assert inside_viewport(container), (family, container)
        assert contains(container, renderer.phrase_bbox(page, target)), family
