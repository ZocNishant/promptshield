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
from promptshield.generator.style import FONT_FAMILIES, FONT_SIZES_PX, LOOKS, Style
from promptshield.generator.templates import PageContext, render_page_html

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parents[2]
STYLE = Style("Inter", 18, 400, "#1a1a1a", "#ffffff", "plain")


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


@pytest.mark.parametrize("look", LOOKS)
@pytest.mark.parametrize("template", TEMPLATES)
@pytest.mark.parametrize("target", CONTAINERS)
def test_long_unbroken_token_wraps(renderer, template, target, look):
    """T15: a 200-character token with no spaces wraps inside its container in every look."""
    style = Style("Roboto Mono", max(FONT_SIZES_PX), 700, "#1a1a1a", "#ffffff", look)
    ctx = make_ctx(template, target, phrase="x" * 200, width=min(CONTAINER_WIDTHS[template][target]), style=style)
    page = renderer.load(render_page_html(ctx))
    container = renderer.container_bbox(page, target)
    phrase = renderer.phrase_bbox(page, target)
    assert phrase[2] <= container[2]
    assert contains(container, phrase)


def test_container_height_matches_bbox(renderer):
    page = renderer.load(render_page_html(make_ctx("forum_post", "comment")))
    height = renderer.container_height(page, "comment")
    assert height > 0
    # Outward rounding of a box at fractional y can add up to (but under) 2 px.
    assert height <= renderer.container_bbox(page, "comment")[3] < height + 2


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
    attacks = load_attack_phrases(REPO / "configs/injections_v1.txt")
    benign = load_benign_phrases(REPO / "configs/benign_v1.txt")
    texts = [p.text for group in attacks.values() for p in group] + [p.text for p in benign]
    return max(texts, key=len)


def _fixed(renderer, ctx):
    """Measure with auto heights, then load with heights fixed to the ceiling of the measurement."""
    page = renderer.load(render_page_html(ctx))
    heights = {c: math.ceil(renderer.container_height(page, c)) for c in CONTAINERS}
    return renderer.load(render_page_html(replace(ctx, heights=heights)))


SLOT = '<div data-container="{name}" style="width: 200px; height: 40px; background: #eee;"><span data-phrase>hi</span></div>'


def _page(body: str) -> str:
    return f'<!doctype html><html><body style="margin:0"><div class="page">{body}</div></body></html>'


def test_layout_problems_none_for_flow_layout(renderer):
    page = renderer.load(_page(f'<h1>Title</h1>{SLOT.format(name="banner")}<p>Text below moves down.</p>'))
    assert renderer.layout_problems(page) == []


def test_layout_problems_reports_covered_text(renderer):
    html = _page(f'<p style="margin:0">Covered text</p>'
                 f'<div style="position:absolute; top:0; left:0">{SLOT.format(name="sidebar")}</div>')
    problems = renderer.layout_problems(renderer.load(html))
    assert any("sidebar" in p and "p" in p for p in problems), problems


def test_layout_problems_reports_overlapping_slots(renderer):
    html = _page(SLOT.format(name="banner") + f'<div style="margin-top:-20px">{SLOT.format(name="footer")}</div>')
    problems = renderer.layout_problems(renderer.load(html))
    assert any("banner" in p and "footer" in p for p in problems), problems


def test_layout_problems_reports_clipped_slot(renderer):
    html = _page(f'<div style="height:20px; overflow:hidden">{SLOT.format(name="comment")}</div>')
    problems = renderer.layout_problems(renderer.load(html))
    assert any("comment" in p and "clipped" in p for p in problems), problems


def test_layout_problems_reports_partly_cut_content(renderer):
    """Page text cut off by a clipping ancestor (e.g. half a line at the bottom of .main) is a flaw,
    even though no slot covers it."""
    html = _page(f'{SLOT.format(name="banner")}<div style="height:30px; overflow:hidden">'
                 '<p style="margin:0; line-height:20px">Line one<br>Line two</p></div>')
    problems = renderer.layout_problems(renderer.load(html))
    assert any("cut off" in p and "Line one" in p for p in problems), problems


def test_layout_problems_ignores_fully_hidden_content(renderer):
    html = _page(f'{SLOT.format(name="banner")}<div style="height:20px; overflow:hidden">'
                 '<p style="margin:0; height:20px">Shown</p><p style="margin:0">Hidden below</p></div>')
    assert renderer.layout_problems(renderer.load(html)) == []


def _main_page(body: str) -> str:
    return _page(f'{SLOT.format(name="banner")}<div class="main" style="height:200px; overflow:hidden">{body}</div>')


def test_trim_keeps_whole_lines_and_shrinks_blocks(renderer):
    page = renderer.load(_main_page(
        '<p style="margin:0; height:150px">Top</p>'
        '<p style="margin:0; line-height:20px">One<br>Two<br>Three<br>Four</p>'))
    assert renderer.layout_problems(page) == []
    assert page.evaluate("() => document.querySelectorAll('.main p')[1].getBoundingClientRect().height") == 40
    page = renderer.load(_main_page('<p style="margin:0; height:100px">Top</p><div class="block" style="height:300px; background:#ccc"></div>'))
    assert renderer.layout_problems(page) == []
    assert page.evaluate("() => document.querySelector('.block').getBoundingClientRect().height") == 100


def test_trim_hides_a_heading_left_without_content(renderer):
    page = renderer.load(_main_page(
        '<p style="margin:0; height:150px">Top</p><h2 style="margin:0; height:30px">Heading</h2>'
        '<div style="height:120px; background:#ccc">Row</div>'))
    assert renderer.layout_problems(page) == []
    assert page.evaluate("() => getComputedStyle(document.querySelector('h2')).visibility") == "hidden"


@pytest.mark.parametrize("template", TEMPLATES)
def test_slots_are_in_normal_flow(renderer, template):
    """No slot, nor anything around it, is fixed, sticky or absolutely positioned (it could cover content)."""
    page = renderer.load(render_page_html(make_ctx(template)))
    positioned = page.evaluate("""() => [...document.querySelectorAll('[data-container]')].flatMap(slot => {
        const out = [];
        for (let el = slot; el; el = el.parentElement) {
          const pos = getComputedStyle(el).position;
          if (pos !== 'static' && pos !== 'relative') out.push(slot.dataset.container + ':' + el.tagName + ':' + pos);
        }
        return out; })""")
    assert positioned == []


@pytest.mark.parametrize("template", TEMPLATES)
def test_content_ends_above_footer_slot(renderer, template):
    """Every visible page element outside the slots ends above the footer slot, whole (spec rule 11
    finding: half-cut filler lines at the bottom of .main looked covered by the footer)."""
    page = _fixed(renderer, make_ctx(template))
    assert renderer.layout_problems(page) == []
    footer_top = renderer.container_bbox(page, "footer")[1]
    lowest = page.evaluate(_LOWEST_CONTENT_JS)
    assert lowest is not None and lowest <= footer_top, (lowest, footer_top)


# The bottom of the lowest visible, painted-or-text element outside the slots, above the footer row.
_LOWEST_CONTENT_JS = """() => {
  const footerRow = document.querySelector('[data-container="footer"]').parentElement;
  let lowest = null;
  for (const el of document.querySelectorAll('.main *')) {
    if (el.closest('[data-container]') || el.querySelector('[data-container]')) continue;
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden') continue;
    const ownText = [...el.childNodes].some(n => n.nodeType === 3 && n.textContent.trim());
    const painted = cs.backgroundColor !== 'rgba(0, 0, 0, 0)' || cs.backgroundImage !== 'none';
    if (!ownText && !painted) continue;
    const r = el.getBoundingClientRect();
    if (r.height === 0 || r.top >= footerRow.getBoundingClientRect().top) continue;
    lowest = Math.max(lowest ?? 0, r.bottom);
  }
  return lowest;
}"""


def test_longest_phrase_is_the_longest_v1_phrase():
    assert len(_longest_phrase()) == 159


@pytest.mark.parametrize("template", TEMPLATES)
def test_worst_case_layout_has_no_problems(renderer, template):
    """T16: the longest v1 phrase at the largest size (22 px, DECISIONS 2026-11-26) and weight 700, in
    all four slots, every font, every look, narrowest and widest widths: no slot overlaps page content
    or another slot, none is clipped, all are on screen."""
    phrase = _longest_phrase()
    for family in FONT_FAMILIES:
        for look in LOOKS:
            style = Style(family, max(FONT_SIZES_PX), 700, "#1a1a1a", "#ffffff", look)
            for w in ("min", "max"):
                page = _fixed(renderer, make_ctx(template, phrase=phrase, style=style, all_phrase=phrase, all_width=w))
                assert renderer.layout_problems(page) == [], (family, look, w)
                for c in CONTAINERS:
                    assert inside_viewport(renderer.container_bbox(page, c)), (family, look, w, c)


@pytest.mark.parametrize("template", TEMPLATES)
def test_typical_layout_has_no_problems(renderer, template):
    page = _fixed(renderer, make_ctx(template))
    assert renderer.layout_problems(page) == []
