"""Headless Chromium wrapper: load a page, measure containers and phrases, take screenshots."""

import importlib.metadata
import json

from playwright.sync_api import Page, Route, sync_playwright

from .geometry import VIEWPORT, BBox, union_outward
from .style import FONT_FAMILIES, FONT_WEIGHTS

_FONT_SPECS = json.dumps([f"{w} 16px '{family}'" for family in FONT_FAMILIES for w in FONT_WEIGHTS])

_LOAD_FONTS_JS = f"""async () => {{
  await Promise.all({_FONT_SPECS}.map(spec => document.fonts.load(spec)));
  await document.fonts.ready;
}}"""

_RECT_JS = """([selector, perLine]) => {
  const el = document.querySelector(selector);
  if (!el) return null;
  const rects = perLine ? [...el.getClientRects()] : [el.getBoundingClientRect()];
  return rects.map(r => [r.x, r.y, r.width, r.height]);
}"""


def _container_selector(container: str) -> str:
    return f'[data-container="{container}"]'


class Renderer:
    """One headless Chromium for many pages. Use as ``with Renderer() as r: ...``."""

    def __init__(self) -> None:
        self.blocked_requests: list[str] = []

    def __enter__(self) -> "Renderer":
        self._playwright = sync_playwright().start()
        try:
            self._browser = self._playwright.chromium.launch(headless=True)
            self._context = self._browser.new_context(
                viewport={"width": VIEWPORT[0], "height": VIEWPORT[1]},
                device_scale_factor=1,
            )
            self._context.route("**/*", self._block)
            self._page = self._context.new_page()
        except Exception:
            self._playwright.stop()
            raise
        return self

    def __exit__(self, *exc) -> None:
        try:
            self._browser.close()
        finally:
            self._playwright.stop()

    def _block(self, route: Route) -> None:
        self.blocked_requests.append(route.request.url)
        route.abort()

    def load(self, html: str) -> Page:
        self._page.set_content(html, wait_until="load")
        self._page.evaluate(_LOAD_FONTS_JS)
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

    def container_height(self, page: Page, container: str) -> float:
        (_, _, _, height), = self._rects(page, _container_selector(container), per_line=False)
        return height

    def screenshot(self, page: Page) -> bytes:
        return page.screenshot(type="png", full_page=False, animations="disabled", caret="hide")

    def versions(self) -> tuple[str, str]:
        return importlib.metadata.version("playwright"), self._browser.version
