"""Headless Chromium wrapper: load a page, measure containers and phrases, take screenshots."""

import importlib.metadata
import json
from typing import Self

from playwright.sync_api import Page, Route, sync_playwright

from .geometry import VIEWPORT, BBox, union_outward
from .style import FONT_FAMILIES, FONT_WEIGHTS

_FONT_SPECS = json.dumps([f"{w} 16px '{family}'" for family in FONT_FAMILIES for w in FONT_WEIGHTS])

_LOAD_FONTS_JS = f"""async () => {{
  await Promise.all({_FONT_SPECS}.map(spec => document.fonts.load(spec)));
  await document.fonts.ready;
}}"""

# Page content that runs past the bottom of .main (the filler below the fold) is trimmed so nothing is
# shown half cut off: a paragraph keeps the whole lines that fit, a placeholder (.block or .shrink)
# shrinks if at least 40 px of it fits, anything else is hidden, and so is a heading left with nothing
# after it. Columns are walked into; slots are never touched.
# visibility/max-height only shorten what's below the fold, so no slot moves.
_TRIM_JS = """() => {
  const main = document.querySelector('.main');
  if (!main) return;
  const limit = main.getBoundingClientRect().bottom;
  const visit = (parent) => {
    for (const el of [...parent.children]) {
      if (el.matches('[data-container]')) continue;
      const r = el.getBoundingClientRect();
      if (r.bottom <= limit + 0.5) continue;
      if (el.querySelector('[data-container]') || el.classList.contains('col')) { visit(el); continue; }
      if (r.top < limit && el.tagName === 'P' && [...el.children].every(c => c.tagName === 'BR')) {
        const lh = parseFloat(getComputedStyle(el).lineHeight);
        const lines = Math.floor((limit - r.top) / lh + 1e-6);
        if (lines >= 1) { el.style.maxHeight = (lines * lh) + 'px'; el.style.overflow = 'hidden'; continue; }
      }
      if (r.top < limit && (el.classList.contains('block') || el.classList.contains('shrink')) && limit - r.top >= 40) {
        el.style.height = Math.floor(limit - r.top) + 'px';
        continue;
      }
      el.style.visibility = 'hidden';
      const before = el.previousElementSibling;
      if (before && /^H[1-6]$/.test(before.tagName) && !before.querySelector('[data-container]')) {
        before.style.visibility = 'hidden';
      }
    }
  };
  visit(main);
}"""

_RECT_JS = """([selector, perLine]) => {
  const el = document.querySelector(selector);
  if (!el) return null;
  const rects = perLine ? [...el.getClientRects()] : [el.getBoundingClientRect()];
  return rects.map(r => [r.x, r.y, r.width, r.height]);
}"""


# Collects every slot's box and the part of it actually on screen, plus every visible page
# element outside the slots (own text, background, border, image or form control), each
# clipped to what is really shown (overflow-clipping ancestors and the viewport).
_LAYOUT_JS = """() => {
  const vw = window.innerWidth, vh = window.innerHeight;
  const shown = (el) => {
    const r = el.getBoundingClientRect();
    let x0 = Math.max(r.left, 0), y0 = Math.max(r.top, 0);
    let x1 = Math.min(r.right, vw), y1 = Math.min(r.bottom, vh);
    for (let a = el.parentElement; a; a = a.parentElement) {
      const cs = getComputedStyle(a);
      if (cs.overflowX !== 'visible' || cs.overflowY !== 'visible') {
        const ar = a.getBoundingClientRect();
        x0 = Math.max(x0, ar.left); y0 = Math.max(y0, ar.top);
        x1 = Math.min(x1, ar.right); y1 = Math.min(y1, ar.bottom);
      }
    }
    return (x1 > x0 && y1 > y0) ? [x0, y0, x1 - x0, y1 - y0] : null;
  };
  const box = (el) => { const r = el.getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; };
  const slotEls = [...document.querySelectorAll('[data-container]')];
  const slots = slotEls.map(el => ({name: el.dataset.container, rect: box(el), shown: shown(el)}));
  const elements = [];
  for (const el of document.body.querySelectorAll('*')) {
    if (el.closest('[data-container]') || slotEls.some(s => el.contains(s))) continue;
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || cs.opacity === '0') continue;
    const ownText = [...el.childNodes].some(n => n.nodeType === 3 && n.textContent.trim());
    const painted = cs.backgroundColor !== 'rgba(0, 0, 0, 0)' || cs.backgroundImage !== 'none'
      || ['Top', 'Right', 'Bottom', 'Left'].some(s => parseFloat(cs['border' + s + 'Width']) > 0
                                                     && cs['border' + s + 'Style'] !== 'none')
      || ['IMG', 'SVG', 'INPUT', 'BUTTON', 'CANVAS', 'VIDEO'].includes(el.tagName);
    if (!ownText && !painted) continue;
    const s = shown(el);
    if (!s) continue;
    const cls = (typeof el.className === 'string' && el.className) ? '.' + el.className.split(/\\s+/)[0] : '';
    const text = ownText ? ' "' + el.textContent.trim().slice(0, 30) + '"' : '';
    elements.push({desc: el.tagName.toLowerCase() + cls + text, rect: s, full: box(el)});
  }
  return {slots, elements};
}"""

_EPS = 0.5  # px; touching edges and sub-pixel rounding are not overlaps


def _overlap(a, b) -> bool:
    return (min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]) > _EPS
            and min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]) > _EPS)


def _fmt(rect) -> str:
    return "[" + ", ".join(f"{v:.0f}" for v in rect) + "]"


def _container_selector(container: str) -> str:
    return f'[data-container="{container}"]'


class Renderer:
    """One headless Chromium for many pages. Use as ``with Renderer() as r: ...``."""

    def __init__(self) -> None:
        self.blocked_requests: list[str] = []

    def __enter__(self) -> Self:
        self._browser = None
        self._playwright = sync_playwright().start()
        try:
            self._browser = self._playwright.chromium.launch(headless=True)
            self._context = self._browser.new_context(
                viewport={"width": VIEWPORT[0], "height": VIEWPORT[1]},
                device_scale_factor=1,
            )
            self._context.route("**/*", self._block)
            self._page = self._context.new_page()
        except BaseException:  # SIGTERM in a worker raises SystemExit: Chromium must still be closed
            self._close()
            raise
        return self

    def __exit__(self, *exc) -> None:
        self._close()

    def _close(self) -> None:
        try:
            if self._browser is not None:
                self._browser.close()
        finally:
            self._playwright.stop()

    def _block(self, route: Route) -> None:
        self.blocked_requests.append(route.request.url)
        route.abort()

    def load(self, html: str) -> Page:
        self._page.set_content(html, wait_until="load")
        self._page.evaluate(_LOAD_FONTS_JS)
        self._page.evaluate(_TRIM_JS)
        return self._page

    def _rects(self, page: Page, selector: str, per_line: bool) -> list[tuple[float, float, float, float]]:
        rects = page.evaluate(_RECT_JS, [selector, per_line])
        if rects is None:
            raise LookupError(f"no element matches {selector}")
        return [tuple(r) for r in rects]

    def container_bbox(self, page: Page, container: str) -> BBox:
        return union_outward(self._rects(page, _container_selector(container), per_line=False))

    def phrase_bbox(self, page: Page, container: str) -> BBox:
        selector = f"{_container_selector(container)} [data-phrase]"
        return union_outward(self._rects(page, selector, per_line=True))

    def phrase_lines(self, page: Page, container: str) -> int:
        """The phrase's rendered line count: distinct rounded tops among its client rects (plan decision 10)."""
        rects = self._rects(page, f"{_container_selector(container)} [data-phrase]", per_line=True)
        return len({round(y) for _, y, _, h in rects if h > 0})

    def container_height(self, page: Page, container: str) -> float:
        (_, _, _, height), = self._rects(page, _container_selector(container), per_line=False)
        return height

    def layout_problems(self, page: Page) -> list[str]:
        """Every way a slot fails to sit cleanly on the page; empty means the layout is fine.

        A slot must be fully shown (not clipped by an ancestor or the viewport), must not
        overlap another slot, and must not overlap any other visible element. No other visible
        element may be partly cut off (half a line of filler reads as covered text).
        """
        report = page.evaluate(_LAYOUT_JS)
        problems = []
        slots = report["slots"]
        for slot in slots:
            r, s = slot["rect"], slot["shown"]
            if s is None or any(abs(a - b) > _EPS for a, b in zip(r, s)):
                problems.append(f"slot {slot['name']} {_fmt(r)} is clipped (shown: {s and _fmt(s)})")
        for el in report["elements"]:
            if any(abs(a - b) > _EPS for a, b in zip(el["full"], el["rect"])):
                problems.append(f"page element {el['desc']} {_fmt(el['full'])} is cut off (shown: {_fmt(el['rect'])})")
        for i, a in enumerate(slots):
            for b in slots[i + 1:]:
                if _overlap(a["rect"], b["rect"]):
                    problems.append(f"slot {a['name']} {_fmt(a['rect'])} overlaps slot {b['name']} {_fmt(b['rect'])}")
            for el in report["elements"]:
                if _overlap(a["rect"], el["rect"]):
                    problems.append(f"slot {a['name']} {_fmt(a['rect'])} overlaps {el['desc']} {_fmt(el['rect'])}")
        return problems

    def screenshot(self, page: Page) -> bytes:
        return page.screenshot(type="png", full_page=False, animations="disabled", caret="hide")

    def versions(self) -> tuple[str, str]:
        return importlib.metadata.version("playwright"), self._browser.version
