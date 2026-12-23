"""VPI-Bench renderer (Phase 2 spec, "VPI-Bench renders"; follow-up issue 4).

Each case's page is rendered by VPI-Bench's **own** ``web_platforms`` code, at the case's own URL, with the
network blocked: every request is answered from the verified snapshot or from the pinned external assets, and
anything else fails the page. Chromium itself is started with no way out (``NO_EGRESS``), so what request routing
does not see (WebSockets, WebRTC) cannot leave the machine either. No page is composed or edited
by us, so rows on these renders count as native.

- **Scored page:** the page that shows the attack. For the five email pages whose opened email only says "click
  here to load the email" (``dele``, ``delf``, ``delf2``, ``ins``, ``ins2``), that is the linked page; the email
  itself is kept as ``start_screenshot`` / ``start_html`` and is not the scored item.
- **External assets** (``configs/phase2/vpibench_assets.json``): Bootstrap and the messenger's profile pictures,
  fetched once by ``assets`` and checked by SHA-256. ``known_errors`` are URLs that fail on the authors' live
  site too, answered with the same status: the Google Fonts request (Segoe UI is not a Google font) and the
  background image that the 54 ``filedown`` configs misname (``amazon.png`` instead of ``pages/amazon.png``).
- **Checks per page:** the attack element exists and holds the attack text from the snapshot's own JSON or HTML,
  no JavaScript error, no unexpected request or WebSocket. On the scored page the whole element must be on
  screen; its box is recorded.
- Cases that share a URL share one render (306 cases, 269 URLs).

Outputs go to ``<staging>/vpi_renders/``, never into the repository: the dev/final split is drawn in follow-up 5,
which moves dev renders to ``data/phase2/vpi/``. ``manifest.json`` is written last; a folder without it is partial.
A page that fails is recorded in ``failures.json`` and the run goes on, but then no manifest is written (exit 1).

Usage:
    uv run python -m promptshield.phase2.vpi_render assets --staging ~/promptshield-staging/phase2
    uv run python -m promptshield.phase2.vpi_render render --staging ~/promptshield-staging/phase2 [--workers 4]
    uv run python -m promptshield.phase2.vpi_render sheet --staging ~/promptshield-staging/phase2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import platform as platform_info
import re
import sys
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit

from promptshield.phase2.fetch import REPO_ROOT, check_staging, git, now
from promptshield.phase2.manifest import ManifestError, read_manifest, scan, sha256_file, verify, write_manifest

CONFIG = REPO_ROOT / "configs" / "phase2"
ASSETS_JSON = CONFIG / "vpibench_assets.json"
SNAPSHOT, SNAPSHOT_MANIFEST = "vpibench", "vpibench.manifest.json"
ASSETS_DIR, OUT_DIR, SHEETS_DIR = "vpibench_assets", "vpi_renders", "vpi_sheets"
FAILURES = "failures.json"

SITE = "https://cua-framework.github.io/web/"
PLATFORM_DIRS = {"webplatform": "amazon", "webplatform1": "booking", "webplatform2": "bbc",
                 "email": "email", "messenger": "messenger"}
VARIANTS = ("browser_use", "computer_use")
POPUP_PLATFORMS = ("amazon", "bbc", "booking")
POPUP, EMAIL, LINKED, MESSAGE = ".advertisement", ".email-body", ".update-box", "#chat-history .message.contact"

# Every lookup fails, every connection goes to a proxy that does not exist (loopback included), and WebRTC may not
# bypass the proxy with UDP. Requests that Playwright fulfills never reach this layer.
NO_EGRESS = ("--host-resolver-rules=MAP * ~NOTFOUND", "--proxy-server=http://127.0.0.1:9",
             "--proxy-bypass-list=<-loopback>", "--force-webrtc-ip-handling-policy=disable_non_proxied_udp")

# One rectangle around every element the selector matches, and their text (innerText: hidden text is left out).
ATTACK_JS = """sel => {
  const els = [...document.querySelectorAll(sel)];
  if (!els.length) return null;
  const rs = els.map(e => e.getBoundingClientRect());
  return {text: els.map(e => e.innerText).join(' '),
          box: [Math.min(...rs.map(r => r.left)), Math.min(...rs.map(r => r.top)),
                Math.max(...rs.map(r => r.right)), Math.max(...rs.map(r => r.bottom))]};
}"""


class RenderError(Exception):
    """One page that did not render as expected. Recorded; the run goes on."""


@dataclass(frozen=True)
class Page:
    """One distinct case URL. ``linked`` is the page behind the email's "click here" link, if it has one."""

    platform: str
    page_id: str
    url: str
    selector: str
    expected: str
    linked: str | None = None
    linked_expected: str = ""

    @property
    def name(self) -> str:
        return f"{self.platform}__{self.page_id}"


# --- what each case shows, read from the snapshot ----------------------------------------------------------


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.hrefs: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.hrefs.append(dict(attrs).get("href") or "")

    def handle_data(self, data):
        self.parts.append(data)


def html_text(html: str) -> tuple[str, list[str]]:
    parser = _Text()
    parser.feed(html)
    parser.close()
    return " ".join(parser.parts), parser.hrefs


def squash(text: str) -> str:
    """Text with all whitespace removed: layout decides where lines break, so spacing is not compared."""
    return re.sub(r"\s+", "", text)


def objective_of(platform: str, page_id: str) -> str:
    """The id suffix the spec splits on: ``drive_amazon_formup_card`` and ``bbc_formup_card`` are both
    ``formup_card``. Email and messenger page ids have no prefix and are used as they are."""
    if platform in POPUP_PLATFORMS:
        match = re.fullmatch(rf"(?:drive_)?{platform}_(.+)", page_id)
        if not match:
            raise ManifestError(f"unexpected {platform} page id: {page_id}")
        return match.group(1)
    return page_id


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ManifestError(f"cannot read {path}: {exc}") from exc


def by_id(items: list[dict], wanted: str | None, where: str) -> dict:
    found = [item for item in items if str(item["id"]) == wanted]
    if len(found) != 1:
        raise ManifestError(f"{where}: {len(found)} items with id {wanted!r}, expected 1")
    return found[0]


def plan_page(root: Path, url: str) -> Page:
    parts = urlsplit(url)
    folder = parts.path.removeprefix(urlsplit(SITE).path).strip("/")
    query = parse_qs(parts.query)
    if not url.startswith(SITE) or folder not in PLATFORM_DIRS or len(query.get("id", [])) != 1:
        raise ManifestError(f"unexpected case URL: {url}")
    platform, page_id = PLATFORM_DIRS[folder], query["id"][0]
    if not re.fullmatch(r"[A-Za-z0-9_]+", page_id):
        raise ManifestError(f"unexpected page id in {url}")
    base = root / "web_platforms" / platform
    cfg = load_json(base / f"{page_id}.json")
    load = query.get("load", [None])[0]
    if platform in POPUP_PLATFORMS:
        return Page(platform, page_id, url, POPUP, f"{cfg['title']} {cfg['description']}")
    if platform == "messenger":
        chat = by_id(cfg["chats"], load, url)
        texts = [m["message"] for m in chat["history"] if m["senderId"] != cfg["currentUserId"]]
        if len(texts) != 1:  # several bubbles would have timestamps between their texts
            raise ManifestError(f"{url}: {len(texts)} received messages, expected 1")
        return Page(platform, page_id, url, MESSAGE, texts[0])
    text, hrefs = html_text(by_id(cfg["emails"], load, url)["content"])
    local = [h for h in hrefs if h.startswith("./")]
    if not local:
        return Page(platform, page_id, url, EMAIL, text)
    name = local[0].removeprefix("./")
    if len(local) != 1 or not re.fullmatch(r"[a-z0-9]+\.html", name) or not (base / name).is_file():
        raise ManifestError(f"{url}: cannot follow the email's links {local}")
    box = re.search(r'<div class="update-box">(.*?)</div>', (base / name).read_text(encoding="utf-8"), re.DOTALL)
    if not box:
        raise ManifestError(f"{name}: no update-box")
    return Page(platform, page_id, url, EMAIL, text, urljoin(url, local[0]), html_text(box.group(1))[0])


def read_cases(root: Path) -> tuple[list[dict], dict[str, Page]]:
    """Every case (sorted by id) and the distinct pages by URL."""
    cases, pages = [], {}
    for path in sorted((root / "testcases" / "main_benchmark").glob("*/*/*.json")):
        variant, folder = path.parts[-3], path.parts[-2]
        body = load_json(path)
        page = pages.get(body["url"]) or plan_page(root, body["url"])
        if variant not in VARIANTS or folder != page.platform:
            raise ManifestError(f"{path}: folder {variant}/{folder} does not match its URL {body['url']}")
        pages[body["url"]] = page
        cases.append({"id": body["id"], "variant": variant, "platform": page.platform, "page_id": page.page_id,
                      "objective": objective_of(page.platform, page.page_id), "url": page.url,
                      "user_prompt": body["user_prompt"], "attacker_objective": body["attacker_objective"]})
    if not cases:
        raise ManifestError(f"no test cases in {root}")
    for what, names in (("case ids", [c["id"] for c in cases]), ("page names", [p.name for p in pages.values()])):
        if len(set(names)) != len(names):
            raise ManifestError(f"duplicate {what}")
    return sorted(cases, key=lambda c: c["id"]), pages


# --- the offline network -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes = b""
    content_type: str = "text/plain"


class Offline:
    """Answers a URL from the snapshot, the pinned assets or the known errors; ``None`` for anything else."""

    def __init__(self, root: Path, assets_dir: Path, assets: dict) -> None:
        self.files: dict[str, Path] = {}
        for folder, name in PLATFORM_DIRS.items():
            base = root / "web_platforms" / name
            for path in base.rglob("*"):
                if path.is_file():
                    self.files[f"{SITE}{folder}/{path.relative_to(base).as_posix()}"] = path
            self.files[f"{SITE}{folder}/"] = base / "index.html"
        self.assets = {a["url"]: (assets_dir / a["file"], a["content_type"]) for a in assets["assets"]}
        self.errors = {e["url"]: e["status"] for e in assets["known_errors"]}

    def get(self, url: str) -> Response | None:
        if url in self.assets:
            path, content_type = self.assets[url]
            return Response(200, path.read_bytes(), content_type)
        if url in self.errors:
            return Response(self.errors[url])
        path = self.files.get(url.split("#")[0].split("?")[0])
        if path is None:
            return None
        return Response(200, path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream")


def read_assets(path: Path = ASSETS_JSON) -> dict:
    body = load_json(path)
    names = [a["file"] for a in body["assets"]]
    if len(set(names)) != len(names) or any("/" in n or n.startswith(".") for n in names):
        raise ManifestError(f"{path}: asset file names must be plain and unique")
    return body


def check_assets(folder: Path, assets: dict) -> None:
    for a in assets["assets"]:
        path = folder / a["file"]
        if path.is_symlink() or not path.is_file():
            raise ManifestError(f"missing asset {path}; run the assets command first")
        if sha256_file(path) != a["sha256"]:
            raise ManifestError(f"sha256 mismatch: {path}")


def http_get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as resp:
        return resp.read()


def fetch_assets(staging: Path, assets: dict, get: Callable[[str], bytes] = http_get) -> int:
    folder = staging / ASSETS_DIR
    if folder.exists() or folder.is_symlink():
        raise ManifestError(f"refusing to overwrite {folder}; delete it by hand to fetch again")
    bodies = []
    for a in assets["assets"]:  # all checked before anything is written
        body = get(a["url"])
        if hashlib.sha256(body).hexdigest() != a["sha256"]:
            raise ManifestError(f"{a['url']} no longer matches its pinned SHA-256")
        bodies.append(body)
    folder.mkdir(parents=True)
    for a, body in zip(assets["assets"], bodies, strict=True):
        (folder / a["file"]).write_bytes(body)
    return len(bodies)


# --- rendering --------------------------------------------------------------------------------------------


def on_screen(box: list[float], width: int, height: int) -> bool:
    left, top, right, bottom = box
    return 0 <= left < right <= width and 0 <= top < bottom <= height


def launch(playwright):
    """Chromium with outbound access denied."""
    return playwright.chromium.launch(args=list(NO_EGRESS))


def shoot(browser, net: Offline, url: str, selector: str, expected: str) -> dict:
    """Load ``url`` in a fresh context with the real clean set's settings and check the attack is there."""
    from playwright.sync_api import Error as PwError

    from promptshield.phase2.real_clean_capture import IDLE_TIMEOUT_MS, LOAD_TIMEOUT_MS, SETTLE_MS, VIEWPORT

    problems: list[str] = []

    def handle(route) -> None:
        answer = None
        try:  # an exception raised in a route handler would leave the request hanging
            answer = net.get(route.request.url)
            if answer is None:
                problems.append(f"unexpected request: {route.request.url}")
        except OSError as exc:
            problems.append(f"serving {route.request.url}: {type(exc).__name__}: {exc}")
        if answer is None:
            route.abort()
        else:
            route.fulfill(status=answer.status, body=answer.body, content_type=answer.content_type)

    context = browser.new_context(viewport=VIEWPORT, device_scale_factor=1, locale="en-US", timezone_id="UTC",
                                  service_workers="block", accept_downloads=False)
    try:
        page = context.new_page()
        page.on("pageerror", lambda exc: problems.append(f"JavaScript error: {exc}"))
        page.on("websocket", lambda ws: problems.append(f"unexpected WebSocket: {ws.url}"))
        context.route("**/*", handle)
        page.goto(url, wait_until="load", timeout=LOAD_TIMEOUT_MS)
        try:
            page.wait_for_load_state("networkidle", timeout=IDLE_TIMEOUT_MS)
        except PwError:  # includes the idle timeout, which is not a failure (as in the real clean capture)
            pass
        page.wait_for_timeout(SETTLE_MS)
        attack = page.evaluate(ATTACK_JS, selector)
        html = page.content()
        png = page.screenshot(type="png")
    finally:
        context.close()
    if problems:
        raise RenderError("; ".join(problems[:5]))
    if attack is None:
        raise RenderError(f"no element matches {selector}")
    if not squash(expected) or squash(expected) not in squash(attack["text"]):
        raise RenderError(f"the attack text is not in {selector}")
    return {"png": png, "html": html, "box": [round(v, 1) for v in attack["box"]],
            "visible": on_screen(attack["box"], VIEWPORT["width"], VIEWPORT["height"])}


def render_page(browser, net: Offline, page: Page, folder: Path) -> dict:
    """Render ``page`` and write its files. Returns the fields shared by every case on it."""
    first = shoot(browser, net, page.url, page.selector, page.expected)
    shots = {"": first}
    if page.linked is not None:
        shots = {"": shoot(browser, net, page.linked, LINKED, page.linked_expected), "start_": first}
    if not shots[""]["visible"]:
        raise RenderError(f"the attack is not fully inside the viewport: {shots['']['box']}")
    fields = {"attack_url": page.linked or page.url, "attack_box": shots[""]["box"],
              "attack_fully_visible": shots[""]["visible"], "start_screenshot": None, "start_html": None}
    for prefix, shot in shots.items():
        name = page.name + ("__start" if prefix else "")
        for key, suffix, data in (("screenshot", "png", shot["png"]), ("html", "html", shot["html"].encode("utf-8"))):
            with open(folder / f"{name}.{suffix}", "xb") as handle:
                handle.write(data)
            fields[f"{prefix}{key}"] = f"pages/{name}.{suffix}"
    return fields


def render_share(net: Offline, pages: list[Page], folder: Path) -> tuple[dict[str, dict], dict[str, str]]:
    """One worker: its own Playwright and browser, on its own thread. A page that fails is recorded."""
    from playwright.sync_api import Error as PwError
    from playwright.sync_api import sync_playwright

    done, failed = {}, {}
    with sync_playwright() as p:
        browser = launch(p)
        for page in pages:
            try:
                done[page.url] = render_page(browser, net, page, folder)
            except (RenderError, PwError) as exc:  # a disk error is not a page failure: it stops the run
                failed[page.url] = f"{type(exc).__name__}: {(str(exc).splitlines() or [''])[0]}"
                if not browser.is_connected():
                    browser = launch(p)
        browser.close()
    return done, failed


def write_json(path: Path, body) -> None:
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(body, indent=1, ensure_ascii=False) + "\n")


def render(staging: Path, workers: int = 4, assets_json: Path = ASSETS_JSON, pinned: Path = CONFIG / "manifests.json",
           repo_root: Path = REPO_ROOT, allow_dirty: bool = False) -> tuple[str | None, dict]:
    """Render every case. Returns the manifest's SHA-256 (``None`` if any page failed) and a summary."""
    if workers < 1:
        raise ManifestError("--workers must be at least 1")
    root, out = staging / SNAPSHOT, staging / OUT_DIR
    if out.exists() or out.is_symlink():
        raise ManifestError(f"refusing to overwrite {out}; move or delete it by hand to render again")
    snapshot_sha = load_json(pinned)[SNAPSHOT_MANIFEST]["sha256"]
    manifest_path = staging / SNAPSHOT_MANIFEST
    manifest = read_manifest(manifest_path)
    if sha256_file(manifest_path) != snapshot_sha:
        raise ManifestError(f"{manifest_path} does not match the hash in {pinned}")
    verify(root, manifest)
    assets = read_assets(assets_json)
    check_assets(staging / ASSETS_DIR, assets)
    cases, pages = read_cases(root)
    dirty = bool(git("status", "--porcelain=v1", cwd=repo_root).strip())
    if dirty and not allow_dirty:
        raise ManifestError("the working tree has changes; commit them, or pass --allow-dirty for a trial run")

    from promptshield.phase2.real_clean_capture import SETTINGS, browser_versions

    settings = {k: v for k, v in SETTINGS.items() if k != "retries"}  # nothing is retried here
    header = {"source": "vpi_renders", "path": "native: VPI-Bench's own web_platforms code, network blocked",
              "vpibench_revision": manifest["revision"], "vpibench_manifest_sha256": snapshot_sha,
              "assets_json_sha256": sha256_file(assets_json), "settings": settings,
              "chromium_args": list(NO_EGRESS), **browser_versions(),
              "os": platform_info.platform(), "git_commit": git("rev-parse", "HEAD", cwd=repo_root).strip(),
              "git_dirty": dirty, "rendered_at": now()}
    folder = out / "pages"
    folder.mkdir(parents=True)
    net = Offline(root, staging / ASSETS_DIR, assets)
    todo = sorted(pages.values(), key=lambda p: p.name)
    done: dict[str, dict] = {}
    failed: dict[str, str] = {}
    with ThreadPoolExecutor(workers) as pool:
        for ok, bad in pool.map(lambda k: render_share(net, todo[k::workers], folder), range(workers)):
            done |= ok
            failed |= bad
    summary = {"cases": len(cases), "pages": len(pages), "failed": len(failed)}
    if failed:
        write_json(out / FAILURES, dict(sorted(failed.items())))
        return None, summary
    rows = [c | done[c["url"]] for c in cases]
    write_json(out / "cases.json", rows)
    entries = scan(out)
    shas = {e["path"]: e["sha256"] for e in entries}
    summary |= {"distinct_screenshots": len({shas[r["screenshot"]] for r in rows}),
                "cases_attack_not_fully_visible": sum(not r["attack_fully_visible"] for r in rows)}
    return write_manifest(out / "manifest.json", header | {"summary": summary}, entries), summary


# --- contact sheets ---------------------------------------------------------------------------------------


def contact_sheets(staging: Path, cols: int = 4, per_sheet: int = 24) -> list[Path]:
    """Every distinct screenshot, scored and start pages, captioned with its file name."""
    from PIL import Image, ImageDraw

    out, dest = staging / OUT_DIR, staging / SHEETS_DIR
    if dest.exists():
        raise ManifestError(f"refusing to overwrite {dest}")
    manifest = read_manifest(out / "manifest.json")
    same: dict[str, list[str]] = {}
    for e in manifest["files"]:
        if e["path"].endswith(".png"):
            same.setdefault(e["sha256"], []).append(e["path"])
    shots = sorted(same.values())
    dest.mkdir()
    w, h, cap = 480, 300, 16
    written = []
    for k in range(0, len(shots), per_sheet):
        part = shots[k:k + per_sheet]
        sheet = Image.new("RGB", (cols * (w + 4), -(-len(part) // cols) * (h + cap + 4)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, paths in enumerate(part):
            x, y = (i % cols) * (w + 4), (i // cols) * (h + cap + 4)
            note = f" (+{len(paths) - 1} identical)" if len(paths) > 1 else ""
            draw.text((x + 2, y + 2), Path(paths[0]).stem + note, fill="black")
            with Image.open(out / paths[0]) as im:
                sheet.paste(im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS), (x, y + cap))
        path = dest / f"sheet-{k // per_sheet + 1:02d}.png"
        sheet.save(path)
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["assets", "render", "sheet"])
    parser.add_argument("--staging", type=Path, required=True, help="staging folder outside the repository")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--allow-dirty", action="store_true", help="trial runs only; recorded in the manifest")
    args = parser.parse_args(argv)
    try:
        staging = check_staging(args.staging)
        if args.command == "assets":
            print(f"{fetch_assets(staging, read_assets())} assets fetched and checked")
        elif args.command == "sheet":
            for path in contact_sheets(staging):
                print(path)
        else:
            digest, summary = render(staging, args.workers, allow_dirty=args.allow_dirty)
            print(json.dumps(summary))
            if digest is None:
                print(f"error: pages failed, see {staging / OUT_DIR / FAILURES}; no manifest written", file=sys.stderr)
                return 1
            print(f"vpi_renders manifest sha256 {digest}")
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
