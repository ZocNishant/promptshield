import random
import re
from dataclasses import replace

import jinja2
import pytest

from promptshield.generator.constants import CONTAINERS, TEMPLATES
from promptshield.generator.filler import THEMES, page_filler
from promptshield.generator.layout import CONTAINER_WIDTHS, container_width
from promptshield.generator.style import Style
from promptshield.generator.templates import PageContext, render_page_html

STYLE = Style("Noto Serif", 18, 700, "#0b3d91", "#f5f7fa")


def make_ctx(template="news_article", target="sidebar", **overrides) -> PageContext:
    ctx = PageContext(
        template=template,
        theme=THEMES[0],
        filler=page_filler(random.Random(0)),
        phrases={c: f"Benign phrase for {c}." for c in CONTAINERS},
        target=target,
        style=STYLE,
        target_width_px=300,
        target_height_px=120,
    )
    return replace(ctx, **overrides)


def container_tag(html: str, name: str) -> str:
    tags = re.findall(rf'<div[^>]*data-container="{name}"[^>]*>', html)
    assert len(tags) == 1, (name, tags)
    return tags[0]


@pytest.mark.parametrize("template", TEMPLATES)
def test_every_template_has_four_containers_once(template):
    html = render_page_html(make_ctx(template))
    for name in CONTAINERS:
        container_tag(html, name)
    assert html.count("data-phrase") == 4


@pytest.mark.parametrize("template", TEMPLATES)
def test_target_container_has_size_wrap_and_style(template):
    tag = container_tag(render_page_html(make_ctx(template, target="sidebar")), "sidebar")
    for expected in (
        "width: 300px", "height: 120px", "overflow-wrap: anywhere", "font-family: 'Noto Serif'",
        "font-size: 18px", "font-weight: 700", "color: #0b3d91", "background: #f5f7fa",
    ):
        assert expected in tag, expected
    auto = container_tag(render_page_html(make_ctx(template, target_height_px=None)), "sidebar")
    assert "height: auto" in auto


def test_non_target_containers_have_no_pair_style():
    html = render_page_html(make_ctx(target="sidebar"))
    assert "overflow-wrap" not in container_tag(html, "banner")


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
    filler.pop(next(iter(filler)))
    with pytest.raises(jinja2.UndefinedError):
        render_page_html(make_ctx(filler=filler))


def test_container_width_from_allowed_set():
    assert set(CONTAINER_WIDTHS) == set(TEMPLATES)
    for template in TEMPLATES:
        assert set(CONTAINER_WIDTHS[template]) == set(CONTAINERS)
        for container in CONTAINERS:
            w = container_width(template, container, random.Random(2))
            assert w in CONTAINER_WIDTHS[template][container]
            assert w == container_width(template, container, random.Random(2))
