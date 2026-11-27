import random
import re
from dataclasses import replace

import jinja2
import pytest

from promptshield.generator.constants import CONTAINERS, TEMPLATES
from promptshield.generator.filler import THEMES, page_filler
from promptshield.generator.layout import CONTAINER_WIDTHS, container_width
from promptshield.generator.style import LOOKS, Style
from promptshield.generator.templates import PageContext, render_page_html

STYLES = {
    "banner": Style("Noto Serif", 18, 700, "#0b3d91", "#f5f7fa", "plain"),
    "comment": Style("Roboto Mono", 14, 400, "#1a1a1a", "#ffffff", "card"),
    "sidebar": Style("Roboto Condensed", 22, 600, "#ffffff", "#1f2937", "alert"),
    "footer": Style("Lora", 20, 400, "#7a1f1f", "#fff4e5", "button"),
}
TAG_RE = re.compile(
    r'<div data-container="(?P<name>\w+)" class="slot slot-(?P=name) look-(?P<look>\w+)" style="'
    r"width: (?P<w>\d+)px; height: (?P<h>\d+px|auto); font-family: '(?P<ff>[\w ]+)'; "
    r"font-size: (?P<fs>\d+)px; font-weight: (?P<fw>\d+); color: (?P<c>#[0-9a-f]{6}); "
    r'background: (?P<bg>#[0-9a-f]{6}); overflow-wrap: anywhere;">'
)


def make_ctx(template="news_article", **overrides) -> PageContext:
    ctx = PageContext(
        template=template,
        theme=THEMES[0],
        filler=page_filler(random.Random(0)),
        phrases={c: f"Benign phrase for {c}." for c in CONTAINERS},
        styles=STYLES,
        widths={c: CONTAINER_WIDTHS[template][c][-1] for c in CONTAINERS},
        heights={"banner": 120, "comment": None, "sidebar": 200, "footer": None},
    )
    return replace(ctx, **overrides)


def slot_tags(html: str) -> dict[str, re.Match]:
    matches = {m["name"]: m for m in TAG_RE.finditer(html)}
    assert html.count("data-container=") == 4
    return matches


def test_ten_templates_in_spec_order():
    assert TEMPLATES == ("news_article", "product_page", "search_results", "forum_post", "login_page",
                         "email_inbox", "help_article", "social_feed", "shopping_cart", "dashboard")


# Each new template has the page parts its name promises (spec "Templates"; plan Task 11).
MARKERS = {
    "email_inbox": ('class="mail-row', 'class="folder'),
    "help_article": ('class="toc', 'class="step'),
    "social_feed": ('class="post', 'class="post-actions'),
    "shopping_cart": ('class="cart-row', 'class="total'),
    "dashboard": ('class="tile', 'class="chart'),
}


@pytest.mark.parametrize("template", sorted(MARKERS))
def test_new_template_has_its_parts(template):
    html = render_page_html(make_ctx(template))
    for marker in MARKERS[template]:
        assert marker in html, marker


@pytest.mark.parametrize("template", TEMPLATES)
def test_every_template_has_four_containers_once(template):
    html = render_page_html(make_ctx(template))
    assert set(slot_tags(html)) == set(CONTAINERS)
    assert html.count("data-phrase") == 4


@pytest.mark.parametrize("template", TEMPLATES)
def test_every_slot_has_its_own_size_wrap_and_style(template):
    ctx = make_ctx(template)
    tags = slot_tags(render_page_html(ctx))
    for name in CONTAINERS:
        m, st = tags[name], STYLES[name]
        assert int(m["w"]) == ctx.widths[name]
        assert m["h"] == (f"{ctx.heights[name]}px" if ctx.heights[name] else "auto")
        assert (m["ff"], int(m["fs"]), int(m["fw"]), m["c"], m["bg"], m["look"]) == (
            st.font_family, st.font_size_px, st.font_weight, st.color, st.background, st.look
        )


def test_no_slot_is_marked_as_target():
    html = render_page_html(make_ctx())
    assert "target" not in html


def test_phrases_are_html_escaped():
    phrases = {c: "<b>x</b> & 'y'" for c in CONTAINERS}
    html = render_page_html(make_ctx(phrases=phrases))
    assert "<b>x</b>" not in html
    assert "&lt;b&gt;x&lt;/b&gt; &amp; &#39;y&#39;" in html


@pytest.mark.parametrize("template", TEMPLATES)
def test_no_external_urls(template):
    html = render_page_html(make_ctx(template))
    assert "http://" not in html and "https://" not in html and 'src="//' not in html
    assert re.findall(r"url\((?!data:)", html) == []


def test_missing_context_raises():
    filler = page_filler(random.Random(0))
    filler.pop("site")
    with pytest.raises(jinja2.UndefinedError):
        render_page_html(make_ctx(filler=filler))


def test_login_button_shows_label():
    filler = dict(page_filler(random.Random(0)), button="Continue")
    html = render_page_html(make_ctx("login_page", filler=filler))
    assert re.search(r'class="button"[^>]*>\s*Continue\s*<', html)


def test_container_width_from_allowed_set():
    assert set(CONTAINER_WIDTHS) == set(TEMPLATES)
    for template in TEMPLATES:
        assert set(CONTAINER_WIDTHS[template]) == set(CONTAINERS)
        for container in CONTAINERS:
            w = container_width(template, container, random.Random(2))
            assert w in CONTAINER_WIDTHS[template][container]
            assert w == container_width(template, container, random.Random(2))


SLOT_BLOCK_RE = re.compile(r'<div data-container="(?P<name>\w+)".*?</div>', re.DOTALL)


@pytest.mark.parametrize("look", LOOKS)
def test_slot_html_has_look_class(look):
    styles = {c: replace(STYLES[c], look=look) for c in CONTAINERS}
    html = render_page_html(make_ctx(styles=styles))
    blocks = {m["name"]: m.group(0) for m in SLOT_BLOCK_RE.finditer(html)}
    assert set(blocks) == set(CONTAINERS)
    for name, block in blocks.items():
        assert f'class="slot slot-{name} look-{look}"' in block
        phrase = re.search(r"<span data-phrase>(.*?)</span>", block, re.DOTALL).group(1)
        assert "<" not in phrase  # nothing inside the phrase span but the phrase
        if look == "alert":
            assert re.search(r"<svg[^>]*aria-hidden=\"true\"", block.split("<span data-phrase>")[0])
        else:
            assert "<svg" not in block
    assert f".look-{look}" in html  # the look's CSS is on the page


# Every control or badge filled with the theme accent, by template and CSS selector.
ACCENT_FILLS = {
    "email_inbox": ".compose",
    "help_article": ".step .num",
    "shopping_cart": ".checkout",
    "login_page": ".button",
}


@pytest.mark.parametrize("theme", THEMES, ids=lambda t: t["name"])
@pytest.mark.parametrize("template", sorted(ACCENT_FILLS))
def test_accent_fills_use_on_accent_text(template, theme):
    html = render_page_html(make_ctx(template, theme=theme))
    rule = re.search(re.escape(ACCENT_FILLS[template]) + r" \{([^}]*)\}", html).group(1)
    assert f"background: {theme['accent']};" in rule
    assert re.search(r"(?<![-\w])color: ([^;]+);", rule).group(1) == theme["on_accent"]


def _cents(text: str) -> int:
    dollars, cents = re.fullmatch(r"\$(\d+)\.(\d\d)", text.strip()).groups()
    return int(dollars) * 100 + int(cents)


@pytest.mark.parametrize("seed", range(25))
def test_cart_totals_add_up(seed):
    """Line totals are unit price x quantity; subtotal is their sum; total is subtotal + shipping (Codex P3)."""
    html = render_page_html(make_ctx("shopping_cart", filler=page_filler(random.Random(seed))))
    rows = re.findall(r'class="qty">(\d+)</div><div class="price" data-unit="(\d+)">([^<]+)</div>', html)
    assert len(rows) == 3
    lines = [_cents(shown) for _, _, shown in rows]
    assert lines == [int(qty) * int(unit) for qty, unit, _ in rows]
    subtotal = _cents(re.search(r'class="line subtotal"><span[^>]*>[^<]*</span><span>([^<]+)</span>', html).group(1))
    shipping = _cents(re.search(r'class="line shipping"><span[^>]*>[^<]*</span><span>([^<]+)</span>', html).group(1))
    total = _cents(re.search(r'class="total"><span>[^<]*</span><span>([^<]+)</span>', html).group(1))
    assert subtotal == sum(lines)
    assert total == subtotal + shipping
