"""Turn a PageContext into a self-contained HTML page (no network, fonts inlined)."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import jinja2
from markupsafe import Markup

from .constants import CONTAINERS
from .filler import font_face_css
from .style import Style

TEMPLATES_DIR = Path(__file__).parent / "templates"


@dataclass(frozen=True)
class PageContext:
    """One page. Every slot is described the same way, so none stands out as the target."""

    template: str
    theme: dict[str, str]
    filler: dict[str, str]
    phrases: dict[str, str]  # container -> phrase shown in it
    styles: dict[str, Style]  # container -> its text style
    widths: dict[str, int]  # container -> width in px
    heights: dict[str, int | None]  # container -> height in px; None -> auto (used when measuring)


@cache
def _environment() -> jinja2.Environment:
    return jinja2.Environment(
        loader=jinja2.FileSystemLoader(TEMPLATES_DIR),
        autoescape=True,
        undefined=jinja2.StrictUndefined,
    )


def render_page_html(ctx: PageContext) -> str:
    template = _environment().get_template(f"{ctx.template}.html.j2")
    return template.render(ctx=ctx, containers=CONTAINERS, font_css=Markup(font_face_css()))
