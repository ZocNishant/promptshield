"""Real clean set: capture (Phase 2 spec, "Real clean set"; follow-up issue 3). Run by the human on the Mac.

Per domain (``capture_domain``), in this order:
1. ``robots.txt`` of the start host is fetched and must allow ``/``.
2. The homepage ``https://<domain>/`` is loaded. Home cell: this load is the capture. Inner cell: discovery only,
   nothing saved; the host it lands on is the landing host.
3. Inner cell: every ``a[href]`` in the rendered DOM, resolved; kept if http(s), on the landing host exactly, not
   the root path, not a login/cart/download link (``LOGIN_RE``, ``CART_RE``, ``DOWNLOAD_RE``) and allowed by the
   landing host's robots; fragments removed, de-duplicated, sorted, one picked with a seed derived from
   (seed, domain). None: ``no-eligible-inner-link``.
4. Inner cell: the chosen URL is loaded in a fresh browser context. This load is the capture.

Every main-frame navigation request, each redirect hop and client-side navigation included, passes ``Guard``
**before it is sent**: outside the registered domain is ``off-domain redirect``; otherwise the target host's
robots.txt (fetched once per host) must be available (``robots-unavailable``) and allow the path
(``robots-disallowed``). The Playwright loader sends each main-frame request itself without following redirects
(``route.fetch(max_redirects=0)``), so the browser's next hop comes back through the guard.

Drops: the above, ``http-error`` (status >= 400), ``timeout`` (30 s load), ``network-error`` (after one retry),
``near-blank`` (> 98% of pixels within 8 levels of the most common colour), ``bot-wall`` (``BOT_WALL_WORDS`` in
the title), ``capture-error`` (any unexpected exception while capturing that one domain: its type and first line
are recorded; issue #103). A dropped domain's cell passes to the next unused reserve domain of its stratum
(``assignment``). Only problems with our own files or the assignment (conflicts, hash mismatches, disk) stop the run.

Outputs (each file atomic; a domain is done when its record parses and its files' hashes match):
- dev and dropped records and dev pages in ``--dev-out`` (default ``data/phase2/real_clean``);
- final pages and records **only** in ``--final-dir`` (written straight there; never the repo);
- at the end: ``manifest.json`` in both folders (last), ``sites.csv`` and ``capture.json`` in the repo,
  ``sites_final.csv`` in the final folder.

When ``run`` stops on a conflict or a hash mismatch, follow ``docs/phase2-real-clean-recovery.md`` (exact steps
that never move a domain between cells; a stopped run has written nothing).

Usage:
    uv run python -m promptshield.phase2.real_clean_capture run --tranco ... --blocklist ... --final-dir ... \\
        [--dev-out data/phase2/real_clean] [--workers 4]
    uv run python -m promptshield.phase2.real_clean_capture one --domain example.com --kind inner --out <folder>
    uv run python -m promptshield.phase2.real_clean_capture sheet --dev-out data/phase2/real_clean --out <png>
    uv run python -m promptshield.phase2.real_clean_capture reserves --from <quarantine> ... --full-out <final path>
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import queue
import random
import re
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, suppress
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Protocol
from urllib.parse import urljoin, urlsplit, urlunsplit

from promptshield.phase2 import psl
from promptshield.phase2 import real_clean_sample as rs
from promptshield.phase2.fetch import REPO_ROOT, now
from promptshield.phase2.manifest import ManifestError, file_entry, manifest_bytes, sha256_file
from promptshield.phase2.robots import USER_AGENT as ROBOTS_USER_AGENT
from promptshield.phase2.robots import Robots, RobotsResponse, fetch_robots, interpret

DEV_OUT = REPO_ROOT / "data" / "phase2" / "real_clean"
SITES = "sites.csv"
SITES_FINAL = "sites_final.csv"
CAPTURE_JSON = "capture.json"
RUN_JSON = "run.json"
MANIFEST = "manifest.json"
RECOVERY_DOC = "docs/phase2-real-clean-recovery.md"

VIEWPORT = {"width": 1280, "height": 800}
LOAD_TIMEOUT_MS = 30_000
IDLE_TIMEOUT_MS = 10_000
SETTLE_MS = 2_000
SETTINGS = {"viewport": VIEWPORT, "device_scale_factor": 1, "locale": "en-US", "timezone": "UTC",
            "wait": "load, then up to 10 s network idle, then 2 s", "load_timeout_s": 30, "screenshot": "viewport png",
            "html": "page.content()", "retries": "1 on network error", "service_workers": "block"}

CAPTURE_ERROR = "capture-error"
DROP_REASONS = ("robots-unavailable", "robots-disallowed", "off-domain redirect", "no-eligible-inner-link",
                "http-error", "timeout", "network-error", "near-blank", "bot-wall", CAPTURE_ERROR)
CAPTURE_ERROR_DETAIL_CHARS = 200  # the recorded message: its first line, at most this long
CAPTURE_ERROR_REVIEW_SHARE = 0.01  # capture.json flags the run for review above this share of attempts

LOGIN_RE = re.compile(r"(^|[/._-])(log-?in|log-?on|log-?out|sign-?in|sign-?up|sign-?out|signin|signup|register|"
                      r"registration|my-?account|account|auth|oauth|sso|password|wp-admin|wp-login)([/._-]|$)",
                      re.IGNORECASE)
CART_RE = re.compile(r"(^|[/._-])(cart|basket|checkout|bag|shopping-?cart)([/._-]|$)", re.IGNORECASE)
DOWNLOAD_RE = re.compile(r"((^|[/._-])downloads?([/._-]|$))|\.(pdf|zip|rar|7z|gz|tgz|tar|bz2|xz|exe|msi|dmg|pkg|"
                         r"apk|ipa|deb|rpm|iso|bin|docx?|xlsx?|pptx?|odt|ods|csv|txt|xml|json|rss|atom|mp3|mp4|m4a|"
                         r"wav|avi|mov|mkv|webm|jpe?g|png|gif|svg|webp|ico|woff2?|ttf|css|js)$", re.IGNORECASE)
BOT_WALL_WORDS = ("captcha", "just a moment", "attention required", "are you a robot", "are you human",
                  "verify you are human", "human verification", "security check", "bot verification",
                  "checking your browser", "ddos protection", "pardon our interruption", "access denied",
                  "request blocked", "robot check", "unusual traffic")
BLANK_SHARE = 0.98
BLANK_LEVELS = 8


# --- rules -------------------------------------------------------------------------------------------------


def host_of(url: str) -> str:
    """The IDNA host of ``url``, or "" for anything that is not a parseable URL with a valid host."""
    if not isinstance(url, str):
        return ""
    try:
        return psl.to_ascii(urlsplit(url).hostname or "")
    except (psl.PSLError, ValueError):
        return ""


def eligible_links(hrefs: list[str], landing_url: str, robots: Robots) -> list[str]:
    """Step 3's rule: resolved, http(s), on the landing host exactly, not the root, not login/cart/download,
    robots-allowed; fragments removed, de-duplicated and sorted. Anything that is not a string, or does not parse
    as a URL, is skipped (issue #101: a page's links are site input and must never raise)."""
    landing = host_of(landing_url)
    out = set()
    for href in hrefs:
        if not isinstance(href, str):
            continue
        try:
            parts = urlsplit(urljoin(landing_url, href.strip()))
            if parts.scheme not in ("http", "https") or not parts.hostname:
                continue
            if host_of(parts.geturl()) != landing or parts.username or parts.password:
                continue
            parts.port  # noqa: B018 - raises ValueError on a port that is not 0-65535 or not a number
        except ValueError:
            continue
        path = parts.path or "/"
        if path == "/":
            continue
        if LOGIN_RE.search(path) or CART_RE.search(path) or DOWNLOAD_RE.search(path):
            continue
        url = urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))
        if robots.allowed(url):
            out.add(url)
    return sorted(out)


def choose_link(links: list[str], seed: int, domain: str) -> str:
    return random.Random(rs.derive(seed, "inner-link", domain)).choice(sorted(links))


def near_blank(png: bytes) -> bool:
    """More than 98% of pixels within 8 levels (each channel) of the most common colour."""
    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(png)) as im:
        a = np.asarray(im.convert("RGB")).reshape(-1, 3).astype(np.int16)
    if a.size == 0:
        return True
    colours, counts = np.unique(a, axis=0, return_counts=True)
    mode = colours[counts.argmax()]
    close = (np.abs(a - mode) <= BLANK_LEVELS).all(axis=1)
    return close.mean() > BLANK_SHARE


def bot_wall(title: str) -> bool:
    t = (title or "").lower()
    return any(w in t for w in BOT_WALL_WORDS)


class Guard:
    """The rule every main-frame navigation request passes before it is sent (see module doc)."""

    def __init__(self, domain: str, robots_fetch: Callable[[str], RobotsResponse]):
        self.domain = domain
        self.robots_fetch = robots_fetch
        self.cache: dict[str, tuple[Robots | None, RobotsResponse]] = {}
        self.unavailable: tuple[str, RobotsResponse] | None = None
        self.lock = threading.Lock()

    def robots(self, host: str) -> tuple[Robots | None, RobotsResponse]:
        with self.lock:
            if host not in self.cache:
                response = self.robots_fetch(host)
                self.cache[host] = interpret(response), response
            return self.cache[host]

    def check(self, url: str) -> str | None:
        """None if ``url`` may be requested, else the drop reason. A URL that does not parse cannot be shown to be
        on the registered domain, so it is ``off-domain redirect``."""
        try:
            parts = urlsplit(url)
        except (TypeError, ValueError, AttributeError):
            return "off-domain redirect"
        host = host_of(url)
        if parts.scheme not in ("http", "https") or not host:
            return "off-domain redirect"
        try:
            if psl.registered_domain(host) != self.domain:
                return "off-domain redirect"
        except psl.PSLError:
            return "off-domain redirect"
        robots, response = self.robots(host)
        if robots is None:
            self.unavailable = self.unavailable or (host, response)
            return "robots-unavailable"
        if not robots.allowed(url):
            return "robots-disallowed"
        return None


@dataclass
class LoadResult:
    """One page load in a fresh context. ``blocked``: the guard's reason; ``error``: "timeout" or "network"."""
    requested: list[str] = field(default_factory=list)  # main-frame URLs sent, in order (each hop)
    final_url: str = ""
    status: int | None = None
    blocked: str | None = None
    error: str | None = None
    detail: str = ""
    title: str = ""
    lang: str = ""
    links: list[str] = field(default_factory=list)
    html: str | None = None
    png: bytes | None = None


class Loader(Protocol):
    def load(self, url: str, guard: Callable[[str], str | None], capture: bool) -> LoadResult: ...


@dataclass
class Outcome:
    domain: str
    kind: str
    reason: str | None  # None = kept
    detail: str = ""
    start_url: str = ""
    landing_host: str = ""
    inner_link: str = ""
    final_url: str = ""
    redirect_hosts: list[str] = field(default_factory=list)
    http_status: int | None = None
    title: str = ""
    language: str = ""
    loads: int = 0
    captured_at: str = ""
    html: str | None = None
    png: bytes | None = None
    robots_host: str = ""
    robots_status: int | None = None
    robots_exception_type: str = ""


def load_once_retried(loader: Loader, url: str, guard: Guard, capture: bool, out: Outcome) -> tuple[LoadResult,
                                                                                                    str | None]:
    """A load, retried once on a network error. Returns (result, drop reason or None)."""
    for attempt in (1, 2):
        res = loader.load(url, guard.check, capture)
        out.loads += 1
        if res.blocked:
            return res, res.blocked
        if res.error == "network" and attempt == 1:
            continue
        if res.error == "network":
            return res, "network-error"
        if res.error == "timeout":
            return res, "timeout"
        if res.status is None or res.status >= 400:
            return res, "http-error"
        return res, None
    raise AssertionError("unreachable")


def capture_domain(domain: str, kind: str, loader: Loader, robots_fetch: Callable[[str], RobotsResponse],
                   seed: int) -> Outcome:
    """The capture order for one domain (module doc). Never raises for a site's behaviour."""
    if kind not in rs.KINDS:
        raise ValueError(f"unknown page kind {kind!r}")
    out = Outcome(domain, kind, None, start_url=f"https://{domain}/")
    guard = Guard(domain, robots_fetch)

    def drop(reason: str, res: LoadResult | None = None) -> Outcome:
        out.reason = reason
        if res is not None:
            out.detail = res.detail or out.detail
            out.http_status = res.status if out.http_status is None else out.http_status
            out.redirect_hosts = [host_of(u) for u in res.requested]
            if reason == "http-error":
                out.title = res.title
                out.detail = res.detail or (f"HTTP {res.status}" if res.status is not None else "No HTTP status")
        if reason == "robots-unavailable" and guard.unavailable is not None:
            out.robots_host, response = guard.unavailable
            out.robots_status, out.robots_exception_type = response.status, response.exception_type
            out.detail = response.error
        out.captured_at = now()
        return out

    reason = guard.check(out.start_url)  # step 1: robots of the start host, "/"
    if reason:
        return drop(reason)
    home, reason = load_once_retried(loader, out.start_url, guard, kind == "home", out)  # step 2
    if reason:
        return drop(reason, home)
    out.landing_host = host_of(home.final_url)
    page = home
    if kind == "inner":
        robots, _ = guard.robots(out.landing_host)
        links = eligible_links(home.links, home.final_url, robots) if robots is not None else []
        if not links:
            return drop("no-eligible-inner-link")
        out.inner_link = choose_link(links, seed, domain)  # step 3
        page, reason = load_once_retried(loader, out.inner_link, guard, True, out)  # step 4, fresh context
        if reason:
            return drop(reason, page)
    out.final_url, out.http_status = page.final_url, page.status
    out.redirect_hosts = [host_of(u) for u in page.requested]
    out.title, out.language = page.title, (page.lang or "").strip().lower()
    out.captured_at = now()
    if page.png is None or page.html is None:
        return drop("network-error", page)
    if near_blank(page.png):
        return drop("near-blank")
    if bot_wall(page.title):
        return drop("bot-wall")
    out.html, out.png = page.html, page.png
    return out


# --- Playwright --------------------------------------------------------------------------------------------


MAX_HOPS = 10
# Every a[href], as a string. Not ``a.href``: on an SVG <a> that is an SVGAnimatedString (serialised as a dict;
# issue #101), and on other non-HTML elements it is undefined. The attribute is resolved against the document's
# base URL, as ``a.href`` does for HTML links; one the browser's URL parser rejects is dropped (Codex P3 on #102).
# Plain loops and a try around everything: the page's own scripts share this world and may have replaced
# ``Array.from`` or ``filter`` (issue #103: ``evaluate`` returned null). Python checks the result's type anyway.
LINKS_JS = """() => {
  const out = [];
  try {
    const nodes = document.querySelectorAll('a[href]');
    for (let i = 0; i < nodes.length; i++) {
      try {
        const raw = nodes[i].getAttribute('href');
        if (typeof raw !== 'string') continue;
        const href = new URL(raw, document.baseURI).href;
        if (typeof href === 'string') out.push(href);
      } catch (e) {}
    }
  } catch (e) {}
  return out;
}"""
LANG_JS = "() => document.documentElement.getAttribute('lang') || ''"


def route_send(route, timeout_ms: float):
    """Send a main-frame request ourselves, never following a redirect. Returns (status, headers, fulfill)."""
    resp = route.fetch(max_redirects=0, timeout=timeout_ms)
    return resp.status, resp.headers, lambda: route.fulfill(response=resp)


def route_pass(route) -> None:
    route.continue_()


class PlaywrightLoader:
    """A fresh context per load. Every main-frame navigation request (each redirect hop and client-side
    navigation included) is checked by the guard and then sent by ``send`` without following redirects.

    A redirect is never handed to the browser: Chromium follows a fulfilled 3xx itself, without routing the next
    hop (seen with Playwright 1.65.2). So on a 3xx the handler checks the target, aborts, and the loader
    navigates to the target, whose request comes back through the handler. ``send`` and ``passthrough`` (for
    subresources and iframes) are replaceable for tests, so no test touches the network."""

    def __init__(self, browser, send=route_send, passthrough=route_pass):
        self.browser = browser
        self.send = send
        self.passthrough = passthrough

    def load(self, url: str, guard: Callable[[str], str | None], capture: bool) -> LoadResult:
        from playwright.sync_api import Error as PwError
        from playwright.sync_api import TimeoutError as PwTimeout

        res = LoadResult()
        state: dict = {"next": None, "status": None}
        context = self.browser.new_context(viewport=VIEWPORT, device_scale_factor=1, locale="en-US",
                                           timezone_id="UTC", service_workers="block", accept_downloads=False)
        deadline = time.monotonic() + LOAD_TIMEOUT_MS / 1000

        def left_ms() -> float:
            return max(1.0, (deadline - time.monotonic()) * 1000)

        try:
            page = context.new_page()

            def handle(route, request):
                """Any unexpected exception here would leave the request unanswered (and surface as a
                misleading timeout): it is kept, the request aborted, and ``load`` re-raises it (#103)."""
                try:
                    return route_decide(route, request)
                except Exception as exc:  # noqa: BLE001 - re-raised by load for the per-domain boundary
                    state["exc"] = state.get("exc") or exc
                    with suppress(Exception):
                        route.abort("failed")

            def route_decide(route, request):
                if not request.is_navigation_request():
                    return self.passthrough(route)  # subresources (CDNs, images) are not page URLs
                where = frame_kind(request, page)
                if where == "child":
                    return self.passthrough(route)  # an iframe of the page, not a page navigation
                if where == "other":
                    return route.abort("blockedbyclient")  # a pop-up or detached frame: never followed
                reason = guard(request.url)
                if reason:
                    res.blocked = res.blocked or reason
                    return route.abort("blockedbyclient")
                res.requested.append(request.url)
                try:
                    status, headers, fulfill = self.send(route, left_ms())
                except PwError as exc:
                    res.detail = first_line(exc)
                    if "Timeout" in str(exc) or "timeout" in str(exc):
                        res.error = "timeout"
                    return route.abort("failed")
                location = {k.lower(): v for k, v in headers.items()}.get("location")
                if 300 <= status < 400 and location:
                    try:
                        target = urljoin(request.url, location)
                    except ValueError:  # an unparseable Location: the hop cannot be followed
                        res.error, res.detail = "network", f"invalid redirect location {location[:200]!r}"
                        return route.abort("failed")
                    reason = guard(target)  # checked before the hop is ever requested
                    if reason:
                        res.blocked = res.blocked or reason
                    else:
                        state["next"] = target
                    return route.abort("aborted")
                state["status"] = status
                return fulfill()

            context.route("**/*", handle)
            target, hops = url, 0
            while True:
                state["next"] = None
                try:
                    page.goto(target, wait_until="load", timeout=left_ms())
                    loaded = True
                except PwTimeout as exc:
                    reraise(state)
                    if res.blocked:
                        return res
                    res.error, res.detail = "timeout", first_line(exc)
                    return res
                except PwError as exc:
                    reraise(state)
                    loaded = False
                    if res.blocked:
                        return res
                    if state["next"] is None:
                        res.error = res.error or "network"
                        res.detail = res.detail or first_line(exc)
                        return res
                if loaded:
                    try:
                        page.wait_for_load_state("networkidle", timeout=IDLE_TIMEOUT_MS)
                    except PwError:  # includes the idle timeout, which is not a failure
                        pass
                    page.wait_for_timeout(SETTLE_MS)
                    reraise(state)
                    if res.blocked:  # a client-side navigation was refused while settling
                        return res
                if state["next"] is None:
                    break
                hops += 1
                if hops > MAX_HOPS:
                    res.error, res.detail = "network", f"more than {MAX_HOPS} redirects"
                    return res
                target = state["next"]
            res.status = state["status"]
            collect(page, capture, res, state)
            return res
        finally:
            context.close()


def collect(page, capture: bool, res: LoadResult, state: dict) -> None:
    """``read_page``, then the saved route exception is checked again: Playwright can run route callbacks during
    the title, ``evaluate``, HTML and screenshot calls, and a failure there must not be returned as a success
    (Codex P2 on #104). A Playwright error during the read is a network error unless a route callback failed."""
    from playwright.sync_api import Error as PwError

    if res.status is not None and res.status >= 400:
        # Keep a confirmed HTTP failure even if the document closes before we can read it.
        res.detail = f"HTTP {res.status}"
        with suppress(PwError):
            title = page.title()
            if isinstance(title, str):
                res.title = title.strip()[:300]
            text = page.evaluate("() => document.body?.innerText.trim().split(/\\r?\\n/, 1)[0]")
            if isinstance(text, str) and text.strip():
                res.detail = text.splitlines()[0].strip()[:300] or res.detail
        reraise(state)
        return
    try:
        read_page(page, capture, res)
    except PwError as exc:
        reraise(state)
        res.error, res.detail = "network", first_line(exc)
    reraise(state)


def first_line(exc: BaseException, limit: int = 300) -> str:
    """The first line of an exception's message, stripped, at most ``limit`` characters; the exception's type
    name if the message is empty (never raises)."""
    lines = str(exc).splitlines()
    return (lines[0].strip() if lines else "")[:limit] or type(exc).__name__


def reraise(state: dict) -> None:
    if state.get("exc") is not None:
        raise state["exc"]


def read_page(page, capture: bool, res: LoadResult) -> None:
    """Read the loaded page into ``res``. Page scripts can make ``title`` and ``evaluate`` return anything, so
    odd values become empty (no title, no language, no links). The URL, HTML and screenshot have no sensible
    empty value: an odd type raises ``TypeError``, which the per-domain boundary records as ``capture-error``."""
    url = page.url
    if not isinstance(url, str):
        raise TypeError(f"page.url is {type(url).__name__}")
    res.final_url = url
    title = page.title()
    res.title = title if isinstance(title, str) else ""
    lang = page.evaluate(LANG_JS)
    res.lang = lang if isinstance(lang, str) else ""
    links = page.evaluate(LINKS_JS)
    res.links = [h for h in links if isinstance(h, str)] if isinstance(links, list) else []
    if capture:
        html = page.content()
        png = page.screenshot(full_page=False, type="png")
        if not isinstance(html, str) or not isinstance(png, bytes):
            raise TypeError(f"page.content() is {type(html).__name__}, screenshot is {type(png).__name__}")
        res.html, res.png = html, png


def frame_kind(request, page) -> str:
    """"main" (the page's main frame), "child" (an iframe of the page) or "other" (anything else)."""
    try:
        frame = request.frame
        if frame.page != page:
            return "other"
        return "main" if frame.parent_frame is None else "child"
    except Exception:  # noqa: BLE001 - a detached frame or service worker: refuse
        return "other"


def browser_versions() -> dict:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            ua = browser.new_page().evaluate("() => navigator.userAgent")
            return {"playwright_version": importlib.metadata.version("playwright"),
                    "chromium_version": browser.version, "page_user_agent": ua}
        finally:
            browser.close()


# --- the run -----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Slot:
    """A domain with a cell: from the initial sample, or a reserve domain that inherited ``replaces``' cell."""
    candidate: rs.Candidate
    cell: rs.Cell
    replaces: str = ""


def assignment(plan: rs.Plan, decided: dict[str, bool]) -> list[Slot]:
    """Every domain that currently has a cell. ``decided``: domain -> kept. Per stratum, slots are walked in
    queue order; a dropped slot passes its cell to the next unused reserve domain, appended to the walk. No
    replacement is assigned past the first undecided slot, so the result does not depend on the order in which
    an interrupted run finished its domains. Raises if a stratum's reserve runs out, naming the cell."""
    out = []
    for stratum, _, _ in rs.STRATA:
        order = plan.order[stratum]
        walk = [Slot(c, cell) for c, cell in plan.initial(stratum)]
        next_reserve = len(walk)
        frontier = False
        i = 0
        while i < len(walk):
            slot = walk[i]
            kept = decided.get(slot.candidate.domain)
            if kept is None:
                frontier = True
            elif kept is False and not frontier:
                if next_reserve >= len(order):
                    raise ManifestError(f"cell {slot.cell.name()}: reserve of stratum {stratum} ran out")
                walk.append(Slot(order[next_reserve], slot.cell, slot.candidate.domain))
                next_reserve += 1
            i += 1
        out += walk
    return out


def _atomic(path: Path, data: bytes) -> None:
    """Temp file, fsync, rename (replacing a leftover from an unfinished attempt at the same item)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def record_path(root: Path, domain: str) -> Path:
    return root / "records" / f"{domain}.json"


def page_paths(root: Path, domain: str) -> tuple[Path, Path]:
    return root / "pages" / f"{domain}.png", root / "pages" / f"{domain}.html"


def write_outcome(slot: Slot, out: Outcome, dev_out: Path, final_dir: Path) -> dict:
    """Kept final pages go to the final folder only; dev pages and every dropped record to ``dev_out``."""
    kept = out.reason is None
    root = final_dir if kept and slot.cell.portion == "final" else dev_out
    rec = {"domain": slot.candidate.domain, "rank": slot.candidate.rank, "stratum": slot.cell.stratum,
           "position": slot.candidate.position, "page_kind": slot.cell.kind, "portion": slot.cell.portion,
           "replaces": slot.replaces, "status": "kept" if kept else out.reason, "detail": out.detail,
           "start_url": out.start_url, "landing_host": out.landing_host, "inner_link": out.inner_link,
           "url": out.final_url, "redirect_hosts": out.redirect_hosts, "http_status": out.http_status,
           "title": out.title, "language": out.language, "loads": out.loads, "captured_at": out.captured_at,
           "screenshot_sha256": "", "html_sha256": ""}
    # Page scripts and exception messages can supply lone surrogates even before truncation.
    for key in ("title", "detail"):
        rec[key] = re.sub(r"[\ud800-\udfff]", "\ufffd", rec[key])
    if out.reason == "robots-unavailable":
        rec.update(robots_host=out.robots_host, robots_status=out.robots_status,
                   robots_exception_type=out.robots_exception_type)
    # Encode everything before writing so a bad field cannot leave files for a dropped page.
    if kept:
        html = out.html.encode("utf-8")
        rec["screenshot_sha256"] = hashlib.sha256(out.png).hexdigest()
        rec["html_sha256"] = hashlib.sha256(html).hexdigest()
    record = (json.dumps(rec, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    if kept:
        png_path, html_path = page_paths(root, slot.candidate.domain)
        _atomic(png_path, out.png)
        _atomic(html_path, html)
    _atomic(record_path(root, slot.candidate.domain), record)
    return rec


def read_records(dev_out: Path, final_dir: Path) -> dict[str, dict]:
    """Records from both folders. Records are written atomically and last (after their page files), so any
    record that does not parse, is in the wrong folder for its portion and status, or whose page files do not
    match its hashes means something changed outside the run: the capture stops rather than redo it, because a
    redo can change which reserve domain holds which cell. Page files with no record (an interrupted write) are
    simply redone."""
    out: dict[str, dict] = {}
    for root in (dev_out, final_dir):
        rec_dir = root / "records"
        if not rec_dir.is_dir():
            continue
        for path in sorted(rec_dir.glob("*.json")):
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ManifestError(f"{path}: unreadable record ({exc}); resolve by hand") from exc
            domain = rec.get("domain")
            if domain != path.stem:
                raise ManifestError(f"{path}: record names domain {domain!r}")
            kept = rec.get("status") == "kept"
            want_root = final_dir if kept and rec.get("portion") == "final" else dev_out
            if root != want_root:
                raise ManifestError(f"{path}: a {rec.get('portion')} {rec.get('status')} record in the wrong folder")
            if kept:
                png, html = page_paths(root, domain)
                if not (png.is_file() and html.is_file() and sha256_file(png) == rec["screenshot_sha256"]
                        and sha256_file(html) == rec["html_sha256"]):
                    raise ManifestError(f"{domain}: page files differ from its record; the capture stops so a "
                                        "recorded page is never silently replaced (resolve by hand)")
            if domain in out:
                raise ManifestError(f"{domain}: records in both folders")
            out[domain] = rec
    return out


SLOT_FIELDS = ("stratum", "position", "rank", "page_kind", "portion", "replaces")


def slot_fields(slot: Slot) -> dict:
    return {"stratum": slot.cell.stratum, "position": slot.candidate.position, "rank": slot.candidate.rank,
            "page_kind": slot.cell.kind, "portion": slot.cell.portion, "replaces": slot.replaces}


def check_records(slots: list[Slot], records: dict[str, dict]) -> None:
    """Every record must belong to a slot of the current assignment, with the same cell and replacement lineage.
    Any conflict stops the run (naming the domain and field), so a final capture can never count toward another
    cell."""
    by_domain = {s.candidate.domain: s for s in slots}
    for domain in sorted(records):
        slot = by_domain.get(domain)
        if slot is None:
            raise ManifestError(f"{domain}: recorded, but has no slot in the current assignment; stop")
        want = slot_fields(slot)
        for key in SLOT_FIELDS:
            if records[domain].get(key) != want[key]:
                raise ManifestError(f"{domain}: record {key}={records[domain].get(key)!r}, but its slot has "
                                    f"{want[key]!r}; stop")


def check_dev_out(dev_out: Path, final_dir: Path) -> Path:
    dev_out = Path(dev_out).expanduser().resolve()
    if any("final" in part.lower() for part in dev_out.parts):
        raise ManifestError(f"the dev output folder may not have 'final' in its path: {dev_out}")
    if dev_out == final_dir or final_dir in dev_out.parents or dev_out in final_dir.parents:
        raise ManifestError("dev and final folders overlap")
    return dev_out


def run_identity(sample_body: dict, sample_sha: str, versions: dict, git: dict) -> dict:
    return {"sample_json_sha256": sample_sha, "seed": sample_body["seed"], "settings": SETTINGS,
            "drop_reasons": list(DROP_REASONS), "user_agent_robots": ROBOTS_USER_AGENT,
            "git_commit": git["commit"], **versions,
            "robots_trust_store": {"name": "certifi", "version": importlib.metadata.version("certifi")}}


def check_identity(folder: Path, identity: dict) -> None:
    """Write ``run.json`` on a first run; on a resume it must be identical (naming the first field that is not)."""
    path = folder / RUN_JSON
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        for key in sorted(set(old) | set(identity)):
            if old.get(key) != identity.get(key):
                raise ManifestError(f"{path}: resume refused, '{key}' differs from the interrupted run")
        return
    folder.mkdir(parents=True, exist_ok=True)
    rs.write_once(path, (json.dumps(identity, indent=1) + "\n").encode("utf-8"))


def verify_sample(final_dir: Path, config_dir: Path, tranco: Path, blocklist: Path) -> tuple[rs.Plan, dict, str]:
    """Recompute the plan from the inputs; it must reproduce both committed assignment files exactly."""
    sample_path = config_dir / rs.SAMPLE_JSON
    if not sample_path.is_file():
        raise ManifestError(f"{sample_path} not found: run real_clean_sample first")
    body = json.loads(sample_path.read_text(encoding="utf-8"))
    for key, path in (("tranco_sha256", tranco), ("blocklist_sha256", blocklist)):
        if sha256_file(Path(path)) != body[key]:
            raise ManifestError(f"{path}: SHA-256 differs from {rs.SAMPLE_JSON} ({key})")
    if body["psl_sha256"] != psl.PSL_SHA256:
        raise ManifestError("the pinned Public Suffix List differs from the one the sample used")
    plan, _ = rs.load_plan(tranco, blocklist, body["seed"], body["size"], rs.parse_share(body["final_share"]))
    for name, folder, portion, key in ((rs.ASSIGN_DEV, config_dir, "dev", "assignment_dev_sha256"),
                                       (rs.ASSIGN_FINAL, final_dir, "final", "assignment_final_sha256")):
        on_disk = folder / name
        if not on_disk.is_file() or sha256_file(on_disk) != body[key]:
            raise ManifestError(f"{on_disk}: missing or differs from {rs.SAMPLE_JSON}")
        if hashlib.sha256(rs.csv_bytes(plan.rows(portion), rs.ASSIGN_COLUMNS)).hexdigest() != body[key]:
            raise ManifestError(f"the recomputed {portion} assignment differs from {name}")
    return plan, body, sha256_file(sample_path)


SITES_COLUMNS = ["rank", "domain", "stratum", "position", "page_kind", "portion", "replaces", "url",
                 "redirect_hosts", "http_status", "captured_at", "status", "language", "screenshot_sha256",
                 "html_sha256", "capture_error"]


def site_row(rec: dict) -> dict:
    row = {k: rec.get(k, "") for k in SITES_COLUMNS}
    row["redirect_hosts"] = " ".join(rec.get("redirect_hosts") or [])
    row["http_status"] = "" if rec.get("http_status") is None else rec["http_status"]
    row["capture_error"] = rec.get("detail", "") if rec.get("status") == CAPTURE_ERROR else ""
    return row


def capture_error_summary(rows: list[dict]) -> dict:
    """Capture errors among all attempts (every decided domain); over 1% flags the capture for review."""
    count = sum(1 for r in rows if r["status"] == CAPTURE_ERROR)
    share = count / len(rows) if rows else 0.0
    return {"count": count, "attempts": len(rows), "share": share, "review_threshold": CAPTURE_ERROR_REVIEW_SHARE,
            "flag_for_review": share > CAPTURE_ERROR_REVIEW_SHARE}


def put_once(path: Path, data: bytes) -> str:
    """Write ``data``, or accept an existing file with exactly these bytes (a resumed finish); refuse any other."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        if path.is_symlink() or path.read_bytes() != data:
            raise ManifestError(f"{path} exists and differs from what this capture would write; resolve by hand")
        return hashlib.sha256(data).hexdigest()
    return rs.write_once(path, data)


def manifest_entries(root: Path, recs: list[dict], extra: list[str]) -> list[dict]:
    """Entries for ``root``: the given top-level files plus each record and its page files (checked against the
    record's hashes). Never a folder scan, so a leftover file can never enter a manifest."""
    expected: dict[str, str | None] = dict.fromkeys(extra)
    for rec in recs:
        expected[record_path(Path("."), rec["domain"]).as_posix()] = None
        if rec["status"] == "kept":
            png, html = page_paths(Path("."), rec["domain"])
            expected[png.as_posix()] = rec["screenshot_sha256"]
            expected[html.as_posix()] = rec["html_sha256"]
    entries = []
    for rel in sorted(expected):
        entry = file_entry(root, root / rel)
        if expected[rel] is not None and entry["sha256"] != expected[rel]:
            raise ManifestError(f"{root / rel}: differs from its record")
        entries.append(entry)
    return entries


def finish(plan: rs.Plan, slots: list[Slot], records: dict[str, dict], dev_out: Path, final_dir: Path,
           config_dir: Path, sample_body: dict, sample_sha: str, identity: dict, git: dict) -> dict:
    """Check the records against their slots and every cell's quota, then write the lists, the manifests and,
    last, ``capture.json`` (the completion marker). Resumable: outputs that already exist with the same bytes are
    accepted and the missing ones written."""
    check_records(slots, records)
    if set(records) != {s.candidate.domain for s in slots}:
        raise ManifestError("not every slot is decided")
    kept = Counter()
    drops: dict[str, Counter] = {}
    for s in slots:
        rec = records[s.candidate.domain]
        if rec["status"] == "kept":
            kept[s.cell] += 1
        else:
            drops.setdefault(rec["status"], Counter())[s.cell.name()] += 1
    for cell, quota in plan.quotas.items():
        if kept[cell] != quota:
            raise ManifestError(f"cell {cell.name()}: {kept[cell]} kept, quota {quota}")
    rows = [records[s.candidate.domain] for s in slots]
    key = lambda r: (r["stratum"], r["position"])
    dev_rows = sorted((r for r in rows if not (r["status"] == "kept" and r["portion"] == "final")), key=key)
    final_rows = sorted((r for r in rows if r["status"] == "kept" and r["portion"] == "final"), key=key)
    sites_final_sha = put_once(final_dir / SITES_FINAL, rs.csv_bytes([site_row(r) for r in final_rows],
                                                                    SITES_COLUMNS))
    sites_sha = put_once(config_dir / SITES, rs.csv_bytes([site_row(r) for r in dev_rows], SITES_COLUMNS))
    header = {"set": "real_clean_v1", "sample_json_sha256": sample_sha, "prefixes": None}
    dev_manifest = put_once(dev_out / MANIFEST, manifest_bytes(
        {**header, "portion": "dev"}, manifest_entries(dev_out, dev_rows, [RUN_JSON])))
    final_manifest = put_once(final_dir / MANIFEST, manifest_bytes(
        {**header, "portion": "final"},
        manifest_entries(final_dir, final_rows, [RUN_JSON, rs.ASSIGN_FINAL, SITES_FINAL])))
    times = sorted(r["captured_at"] for r in rows if r["captured_at"])
    body = {
        "set": "real_clean_v1",
        **{k: sample_body[k] for k in ("tranco_list_id", "tranco_date", "tranco_sha256", "blocklist",
                                       "blocklist_version", "blocklist_sha256", "psl_version", "psl_sha256", "seed",
                                       "size", "final_share")},
        "playwright_version": identity["playwright_version"], "chromium_version": identity["chromium_version"],
        "page_user_agent": identity["page_user_agent"], "robots_user_agent": identity["user_agent_robots"],
        "robots_trust_store": identity["robots_trust_store"],
        "os": platform.platform(), "git_commit": git["commit"], "git_dirty": git["dirty"],
        "capture_window": {"first": times[0] if times else None, "last": times[-1] if times else None},
        "settings": SETTINGS,
        "kept": {c.name(): kept[c] for c in plan.quotas}, "drops": {k: dict(v) for k, v in sorted(drops.items())},
        "capture_errors": capture_error_summary(rows),
        "sample_json_sha256": sample_sha, "assignment_dev_sha256": sample_body["assignment_dev_sha256"],
        "assignment_final_sha256": sample_body["assignment_final_sha256"], "sites_csv_sha256": sites_sha,
        "sites_final_csv_sha256": sites_final_sha, "dev_manifest_sha256": dev_manifest,
        "final_manifest_sha256": final_manifest, "written_at": now(),
    }
    rs.write_once(config_dir / CAPTURE_JSON, (json.dumps(body, indent=1) + "\n").encode("utf-8"))
    return body


def check_finished(config_dir: Path, dev_out: Path, final_dir: Path) -> dict | None:
    """None if ``capture.json`` is absent (not finished). If present, it must validate: every output it names
    hashes to its recorded value. Returns its body."""
    path = Path(config_dir) / CAPTURE_JSON
    if not path.exists():
        return None
    body = json.loads(path.read_text(encoding="utf-8"))
    for key, file in (("sites_csv_sha256", Path(config_dir) / SITES), ("sites_final_csv_sha256", final_dir / SITES_FINAL),
                      ("dev_manifest_sha256", dev_out / MANIFEST), ("final_manifest_sha256", final_dir / MANIFEST)):
        if not file.is_file() or sha256_file(file) != body.get(key):
            raise ManifestError(f"{path} exists but {file} does not match its {key}; resolve by hand")
    return body


Capturer = Callable[[str, str], Outcome]  # (domain, kind) -> outcome
CapturerFactory = Callable[[], AbstractContextManager[Capturer]]


def run(plan: rs.Plan, factory: CapturerFactory, dev_out: Path, final_dir: Path, workers: int = 1,
        log: Callable[[str], None] = print) -> tuple[list[Slot], dict[str, dict]]:
    """Capture until every slot is decided and no replacement is pending (waves); resumable.

    Each worker thread enters ``factory()`` itself and leaves it on the same thread, so a browser is started and
    stopped by the thread that owns it (Playwright's sync API cannot switch threads)."""
    if workers < 1:
        raise ManifestError("workers must be at least 1")
    while True:
        records = read_records(dev_out, final_dir)
        slots = assignment(plan, {d: r["status"] == "kept" for d, r in records.items()})
        check_records(slots, records)
        pending = [s for s in slots if s.candidate.domain not in records]
        if not pending:
            return slots, records
        log(f"wave: {len(pending)} domains to capture ({len(records)} done)")
        run_wave(pending, factory, dev_out, final_dir, workers, log)


def capture_guarded(capture: Capturer, domain: str, kind: str) -> Outcome:
    """The per-domain error boundary (issue #103). Any exception while capturing this one domain, or a capturer
    result that is not an ``Outcome`` for it, is the drop ``capture-error`` with the exception's type and first
    line. Interrupts, file I/O and assignment errors still stop the run."""
    try:
        out = capture(domain, kind)
        if not isinstance(out, Outcome) or out.domain != domain:
            raise TypeError(f"the capturer returned {type(out).__name__}, not an Outcome for {domain}")
        return out
    except Exception as exc:  # noqa: BLE001 - this is the boundary
        return capture_error(domain, kind, exc)


def capture_error(domain: str, kind: str, exc: Exception) -> Outcome:
    name, msg = type(exc).__name__, first_line(exc, CAPTURE_ERROR_DETAIL_CHARS)
    return Outcome(domain, kind, CAPTURE_ERROR, detail=name if msg == name else f"{name}: {msg}",
                   start_url=f"https://{domain}/", captured_at=now())


def run_wave(pending: list[Slot], factory: CapturerFactory, dev_out: Path, final_dir: Path, workers: int,
             log: Callable[[str], None]) -> None:
    """Capture ``pending`` with up to ``workers`` threads; the first error stops the others and is re-raised."""
    todo: queue.SimpleQueue[Slot] = queue.SimpleQueue()
    for slot in pending:
        todo.put(slot)
    errors: list[BaseException] = []
    stop = threading.Event()

    def take() -> Slot | None:
        try:
            return todo.get_nowait()
        except queue.Empty:
            return None

    def work() -> None:
        """A slot is claimed before a capturer starts, so a browser is started only for a waiting domain (Codex P2
        on #104): after a capture error the next slot is claimed first, then a fresh browser started for it. A
        capturer that fails to start while work remains stops the run."""
        try:
            slot = take()
            while slot is not None and not stop.is_set():
                with factory() as capture:
                    while slot is not None and not stop.is_set():
                        out = capture_guarded(capture, slot.candidate.domain, slot.cell.kind)
                        try:
                            rec = write_outcome(slot, out, dev_out, final_dir)
                        except UnicodeEncodeError as exc:  # bad page text only; disk errors remain fatal
                            failure = capture_error(slot.candidate.domain, slot.cell.kind, exc)
                            rec = write_outcome(slot, failure, dev_out, final_dir)
                        failed = rec["status"] == CAPTURE_ERROR
                        log(f"{slot.cell.name()} {slot.candidate.domain}: {rec['status']}"
                            + (f" ({rec['detail']})" if failed else ""))
                        slot = take()
                        if failed:
                            break  # the next slot, if any, gets a fresh capturer
        except BaseException as exc:  # noqa: BLE001 - re-raised on the main thread below
            stop.set()
            errors.append(exc)

    threads = [threading.Thread(target=work, name=f"capture-{i}") for i in range(min(workers, len(pending)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


@contextmanager
def playwright_capturer(seed: int, send=route_send, passthrough=route_pass,
                        robots_fetch: Callable[[str], RobotsResponse] = fetch_robots) -> Iterator[Capturer]:
    """One Playwright and Chromium, started and stopped on the calling thread."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            loader = PlaywrightLoader(browser, send=send, passthrough=passthrough)
            yield lambda domain, kind: capture_domain(domain, kind, loader, robots_fetch, seed)
        finally:
            with suppress(Exception):  # a browser that crashed (a capture error) may not close cleanly
                browser.close()


OWN_OUTPUTS = (rs.SAMPLE_JSON, rs.ASSIGN_DEV, SITES, CAPTURE_JSON)  # in the config folder


def capture_git_state(repo_root: Path, config_dir: Path, allow_dirty: bool) -> dict:
    """The commit, and whether the tree is clean apart from the capture's own outputs.

    ``sample.json``, ``assignment_dev.csv``, ``sites.csv`` and ``capture.json`` are written by the sample and the
    capture themselves and are committed only after the capture, so they may be **untracked**: their contents are
    checked elsewhere (``verify_sample``, ``finish``, ``check_finished``). Any other change, a tracked copy of these
    files modified included, is refused unless ``allow_dirty`` (then recorded as dirty)."""
    from promptshield.phase2.fetch import git

    repo_root = Path(repo_root).resolve()
    commit = git("rev-parse", "HEAD", cwd=repo_root).strip()
    try:
        rel = Path(config_dir).resolve().relative_to(repo_root)
        own = {(rel / name).as_posix() for name in OWN_OUTPUTS}
    except ValueError:
        own = set()
    lines = git("status", "--porcelain=v1", "--untracked-files=all", cwd=repo_root).splitlines()
    others = [line for line in lines if not (line.startswith("?? ") and line[3:] in own)]
    if others and not allow_dirty:
        shown = "\n  ".join(others[:10]) + ("\n  ..." if len(others) > 10 else "")
        raise ManifestError(f"working tree has changes other than the capture's own outputs (commit or remove "
                            f"them, or pass --allow-dirty for a development run):\n  {shown}")
    return {"commit": commit, "dirty": bool(others),
            "untracked_own_outputs": sorted(line[3:] for line in lines if line not in others)}


def capture_run(tranco: Path, blocklist: Path, final_dir: Path, dev_out: Path = DEV_OUT, workers: int = 4,
                allow_dirty: bool = False, config_dir: Path = rs.CONFIG_DIR, repo_root: Path = REPO_ROOT,
                factory: Callable[[int], AbstractContextManager[Capturer]] | None = None,
                versions: dict | None = None) -> dict:
    """The whole capture, resumable. ``factory`` (seed -> capturer context) and ``versions`` are for tests."""
    final_dir = rs.check_final_dir(final_dir, repo_root)
    dev_out = check_dev_out(dev_out, final_dir)
    config_dir = Path(config_dir)
    if check_finished(config_dir, dev_out, final_dir) is not None:
        raise ManifestError("this capture is finished (capture.json validates); a re-capture is a new set version")
    plan, body, sample_sha = verify_sample(final_dir, config_dir, tranco, blocklist)
    git = capture_git_state(repo_root, config_dir, allow_dirty)
    identity = run_identity(body, sample_sha, versions or browser_versions(), git)
    check_identity(dev_out, identity)
    check_identity(final_dir, identity)
    factory = factory or partial(playwright_capturer)
    slots, records = run(plan, partial(factory, body["seed"]), dev_out, final_dir, workers)
    return finish(plan, slots, records, dev_out, final_dir, config_dir, body, sample_sha, identity, git)


# --- contact sheet (spec test 12, dev pages only) ----------------------------------------------------------


SHEET_TILE = (320, 200)
SHEET_CAP = 40


def contact_sheet(dev_out: Path, out: Path, n: int = 100, seed: int = rs.SEED, cols: int = 5) -> list[str]:
    """``n`` seeded dev pages from ``dev_out`` (refused if its path says "final"), captioned with domain, kind,
    stratum and language. Returns the domains shown."""
    from PIL import Image, ImageDraw

    dev_out = Path(dev_out).expanduser().resolve()
    if any("final" in part.lower() for part in dev_out.parts):
        raise ManifestError(f"the contact sheet reads dev pages only: {dev_out}")
    out = Path(out)
    if out.exists():
        raise ManifestError(f"refusing to overwrite {out}")
    recs = []
    for path in sorted((dev_out / "records").glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec["status"] == "kept":
            if rec["portion"] != "dev":
                raise ManifestError(f"{path}: a kept {rec['portion']} page in the dev folder")
            recs.append(rec)
    if not recs:
        raise ManifestError(f"no kept dev pages in {dev_out}")
    picked = sorted(random.Random(rs.derive(seed, "sheet")).sample(recs, min(n, len(recs))),
                    key=lambda r: r["domain"])
    w, h = SHEET_TILE
    rows = -(-len(picked) // cols)
    sheet = Image.new("RGB", (cols * (w + 4), rows * (h + SHEET_CAP + 4)), (200, 200, 200))
    probe = ImageDraw.Draw(sheet)
    for i, rec in enumerate(picked):
        tile = Image.new("RGB", (w, h + SHEET_CAP), "white")
        with Image.open(page_paths(dev_out, rec["domain"])[0]) as im:
            shot = im.convert("RGB")
            shot.thumbnail((w, h))
            tile.paste(shot, (0, SHEET_CAP))
        lines = [rec["domain"], f"{rec['page_kind']} {rec['stratum']} lang={rec['language'] or '-'}"]
        wrapped: list[str] = []
        for line in lines:  # wrap, never clip
            while probe.textlength(line) > w - 4:
                cut = max(k for k in range(1, len(line)) if probe.textlength(line[:k]) <= w - 4)
                wrapped.append(line[:cut])
                line = line[cut:]
            wrapped.append(line)
        if len(wrapped) > 3:
            raise ManifestError(f"caption for {rec['domain']} does not fit the tile")
        d = ImageDraw.Draw(tile)
        for k, line in enumerate(wrapped):
            d.text((2, 1 + 12 * k), line, fill="black")
        sheet.paste(tile, ((i % cols) * (w + 4), (i // cols) * (h + SHEET_CAP + 4)))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return [r["domain"] for r in picked]


# --- restart: reserve assignments of a discarded partial run -----------------------------------------------


RESERVE_COLUMNS = ["domain", "cell", "portion", "status", "replaces"]
WITHHELD = "(withheld: final)"


def reserve_assignments(folders: list[Path]) -> list[dict]:
    """Every record in ``folders`` (``*.json``, searched recursively) that holds a reserve assignment, i.e. whose
    ``replaces`` is set: domain, cell, portion, status and the domain it replaced. Sorted by cell, then domain."""
    rows = []
    for folder in folders:
        folder = Path(folder)
        if not folder.is_dir():
            raise ManifestError(f"not a folder: {folder}")
        for path in sorted(folder.rglob("*.json")):
            if path.name in (RUN_JSON, MANIFEST):
                continue
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ManifestError(f"{path}: unreadable record ({exc})") from exc
            if not isinstance(rec, dict) or "domain" not in rec:
                raise ManifestError(f"{path}: not a capture record")
            if rec.get("replaces"):
                cell = rs.Cell(rec["stratum"], rec["page_kind"], rec["portion"])
                rows.append({"domain": rec["domain"], "cell": cell.name(), "portion": rec["portion"],
                             "status": rec["status"], "replaces": rec["replaces"]})
    return sorted(rows, key=lambda r: (r["cell"], r["domain"]))


def list_reserves(folders: list[Path], full_out: Path, repo_root: Path = REPO_ROOT) -> str:
    """Write the full list to ``full_out`` (final area only: outside the repo, "final" in its path) and return the
    repo-safe text for DECISIONS: a kept final page's domain is withheld, since the repo never holds final domains
    (dropped domains of either portion are listed in ``sites.csv`` anyway)."""
    rows = reserve_assignments(folders)
    out = Path(full_out).expanduser()
    rs.check_final_dir(out.parent, repo_root)
    put_once(out, rs.csv_bytes(rows, RESERVE_COLUMNS))
    safe = [{**r, "domain": WITHHELD if r["status"] == "kept" and r["portion"] == "final" else r["domain"]}
            for r in rows]
    return rs.csv_bytes(safe, RESERVE_COLUMNS).decode("utf-8")


# --- CLI ---------------------------------------------------------------------------------------------------


def capture_one(domain: str, kind: str, out: Path, seed: int = rs.SEED) -> Outcome:
    """A smoke test on one domain, outside the run (nothing is added to the set)."""
    from playwright.sync_api import sync_playwright

    out = Path(out).expanduser()
    if out.exists():
        raise ManifestError(f"refusing to overwrite {out}")
    domain = psl.to_ascii(domain)
    if psl.registered_domain(domain) != domain:
        raise ManifestError(f"{domain} is not a registered domain")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            o = capture_domain(domain, kind, PlaywrightLoader(browser), fetch_robots, seed)
        finally:
            browser.close()
    out.mkdir(parents=True)
    meta = {k: v for k, v in asdict(o).items() if k not in ("html", "png")}
    (out / "outcome.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    if o.png is not None:
        (out / "page.png").write_bytes(o.png)
        (out / "page.html").write_text(o.html, encoding="utf-8")
    return o


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tranco", type=Path, required=True)
    r.add_argument("--blocklist", type=Path, required=True)
    r.add_argument("--final-dir", type=Path, required=True)
    r.add_argument("--dev-out", type=Path, default=DEV_OUT)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--allow-dirty", action="store_true", help="development only; recorded in capture.json")
    o = sub.add_parser("one")
    o.add_argument("--domain", required=True)
    o.add_argument("--kind", choices=rs.KINDS, required=True)
    o.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--dev-out", type=Path, default=DEV_OUT)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--n", type=int, default=100)
    v = sub.add_parser("reserves", help="list reserve assignments of a discarded partial run (restart guide)")
    v.add_argument("--from", dest="folders", type=Path, action="append", required=True,
                   help="a folder of quarantined records (repeatable; searched recursively)")
    v.add_argument("--full-out", type=Path, required=True,
                   help="the full list (final domains included), written in the final area")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "run":
            if args.workers < 1:
                raise ManifestError("--workers must be at least 1")
            body = capture_run(args.tranco, args.blocklist, args.final_dir, args.dev_out, args.workers,
                               args.allow_dirty)
            print(f"capture finished: kept {body['kept']}; drops {body['drops']}")
            ce = body["capture_errors"]
            if ce["flag_for_review"]:
                print(f"REVIEW: {ce['count']} capture errors in {ce['attempts']} attempts ({ce['share']:.1%}, over "
                      f"{ce['review_threshold']:.0%}); see the capture_error column of {SITES}", file=sys.stderr)
        elif args.cmd == "reserves":
            print(list_reserves(args.folders, args.full_out), end="")
        elif args.cmd == "one":
            res = capture_one(args.domain, args.kind, args.out)
            print(f"{args.domain}: {'kept' if res.reason is None else res.reason} {res.final_url}")
        else:
            if args.n <= 0:
                raise ManifestError("--n must be positive")
            shown = contact_sheet(args.dev_out, args.out, args.n)
            print(f"{args.out}: {len(shown)} dev pages")
    except (ManifestError, psl.PSLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        if args.cmd == "run":
            print(f"how to recover: {RECOVERY_DOC}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
