"""Phase 2 issue 3: real clean capture: inner-link rule (spec test 2), drop rules and replacement within the cell
(test 3), capture order and redirect rule (test 21), the run's outputs and resume.

``FakeWeb`` is the mocked server: a fake loader with the real loader's semantics (each main-frame hop passes the
guard before it is sent; every load is a fresh context) and a fake robots fetch, both logging to one ordered list.
The slow test at the end drives the real ``PlaywrightLoader`` over the same kind of fake network."""

import io
import json
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from fractions import Fraction
from urllib.parse import urljoin, urlsplit

import pytest
from PIL import Image, ImageDraw

from promptshield.phase2 import real_clean_capture as rc
from promptshield.phase2 import real_clean_sample as rs
from promptshield.phase2.manifest import ManifestError, read_manifest
from promptshield.phase2.robots import Robots, RobotsResponse


def page_png(text="hello", blank=False):
    im = Image.new("RGB", (64, 40), "white")
    if not blank:
        d = ImageDraw.Draw(im)
        for y in range(0, 40, 4):
            d.line((0, y, 63, y), fill=(30, 30, 30))
        d.text((2, 2), text, fill="red")
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


@dataclass
class P:
    status: int = 200
    location: str | None = None
    links: list = field(default_factory=list)
    title: str = "A page"
    lang: str = "en"
    blank: bool = False
    error: str | None = None  # "network" or "timeout"
    fail_times: int = 0  # network errors before it answers


class FakeWeb:
    def __init__(self, pages: dict, robots: dict | None = None):
        self.pages, self.robots_map = pages, robots or {}
        self.log: list[tuple] = []
        self.contexts = 0
        self.fails: dict[str, int] = {}

    def robots(self, host):
        self.log.append(("robots", host))
        return self.robots_map.get(host, RobotsResponse(404))

    def load(self, url, guard, capture):
        self.contexts += 1
        ctx = self.contexts
        res = rc.LoadResult()
        target = url
        while True:
            reason = guard(target)
            if reason:
                res.blocked = reason
                return res
            self.log.append(("get", target, ctx, capture))
            res.requested.append(target)
            p = self.pages.get(target, P(status=404))
            if p.fail_times > self.fails.get(target, 0):
                self.fails[target] = self.fails.get(target, 0) + 1
                res.error = "network"
                return res
            if p.error:
                res.error = p.error
                return res
            if p.location:
                target = urljoin(target, p.location)
                continue
            break
        res.status, res.final_url, res.title, res.lang = p.status, target, p.title, p.lang
        res.links = [urljoin(target, h) for h in p.links]
        if capture:
            res.html, res.png = f"<html><title>{p.title}</title></html>", page_png(target, p.blank)
        return res

    def capture(self, domain, kind, seed=1):
        return rc.capture_domain(domain, kind, self, self.robots, seed)

    def gets(self):
        return [e[1] for e in self.log if e[0] == "get"]


def robots_before_every_get(log):
    seen = set()
    for e in log:
        if e[0] == "robots":
            seen.add(e[1])
        elif urlsplit(e[1]).hostname not in seen:
            return False
    return True


# --- spec test 2: the inner-link rule ------------------------------------------------------------------------


def test_inner_link_rule_excludes_root_login_cart_download_other_hosts_and_robots():
    robots = Robots.parse("User-agent: *\nDisallow: /private\n")
    hrefs = ["/", "/#top", "/?q=1", "https://www.example.com/news/a#c", "/news/a", "/login", "/account/settings",
             "/user/sign-in", "/cart", "/checkout/step1", "/files/report.pdf", "/download/app", "/img/x.png",
             "mailto:a@example.com", "javascript:void(0)", "https://blog.example.com/post", "http://example.com/x",
             "/private/page", "/about", "https://www.example.com/shop/product-7?id=3", "/blog/logging-tips",
             "https://u:p@www.example.com/secret"]
    links = rc.eligible_links(hrefs, "https://www.example.com/", robots)
    assert links == ["https://www.example.com/about", "https://www.example.com/blog/logging-tips",
                     "https://www.example.com/news/a", "https://www.example.com/shop/product-7?id=3"]
    picks = {rc.choose_link(links, 5, "example.com") for _ in range(3)}
    assert len(picks) == 1 and rc.choose_link(list(reversed(links)), 5, "example.com") in picks


def test_inner_link_rule_skips_non_string_and_malformed_hrefs():
    """Issue #101: an SVG ``<a>``'s ``a.href`` is an ``SVGAnimatedString``, which reached ``eligible_links`` as a
    dict and crashed the run. Non-strings are skipped; malformed URLs are skipped, never raised."""
    odd = [{"baseVal": "/svg-link", "animVal": "/svg-link"}, None, 7, ["/x"], b"/bytes", "", "   ",
           "http://[::1", "https://www.example.com:99999/port", "https://www.example.com:abc/port",
           "https://www.example.com:8080/port-ok", "//www.example.com/scheme-relative",
           "  /padded  ", "#frag", "javascript:alert(1)", "data:text/html,hi", "/ok"]
    links = rc.eligible_links(odd, "https://www.example.com/", Robots.allow_all())
    # A port that is not 0-65535 or not a number is skipped (Codex P3 on #102), so it can never win the draw.
    assert links == ["https://www.example.com/ok", "https://www.example.com/padded",
                     "https://www.example.com/scheme-relative", "https://www.example.com:8080/port-ok"]
    assert all(isinstance(u, str) for u in links)


def test_malformed_urls_never_raise_in_the_guard():
    assert rc.host_of("http://[::1") == ""
    assert rc.host_of(None) == ""
    guard = rc.Guard("example.com", lambda host: RobotsResponse(404))
    assert guard.check("http://[::1") == "off-domain redirect"
    assert guard.check("https://www.example.com/fine") is None


def test_home_page_with_only_non_string_links_drops_instead_of_raising():
    class OddLinks(FakeWeb):
        def load(self, url, guard, capture):
            res = super().load(url, guard, capture)
            res.links = [{"baseVal": "/a", "animVal": "/a"}, None, "http://[::1"]
            return res

    web = OddLinks({"https://example.com/": P()})
    assert web.capture("example.com", "inner").reason == "no-eligible-inner-link"


# --- spec test 21: capture order and the redirect rule -------------------------------------------------------


def test_apex_to_www_redirect_is_followed_after_www_robots_and_www_is_landing_host():
    web = FakeWeb({"https://example.com/": P(location="https://www.example.com/"),
                   "https://www.example.com/": P(links=["/news/1", "/news/2", "https://blog.example.com/x"]),
                   "https://www.example.com/news/1": P(), "https://www.example.com/news/2": P()})
    out = web.capture("example.com", "inner", seed=3)
    assert out.reason is None and out.landing_host == "www.example.com"
    assert out.inner_link in ("https://www.example.com/news/1", "https://www.example.com/news/2")
    assert robots_before_every_get(web.log)
    assert web.log[:3] == [("robots", "example.com"), ("get", "https://example.com/", 1, False),
                           ("robots", "www.example.com")]
    # the homepage load saved nothing (capture=False); the inner page loaded in a new context
    home, inner = [e for e in web.log if e[0] == "get"][1], [e for e in web.log if e[0] == "get"][2]
    assert home[2:] == (1, False) and inner[2:] == (2, True)
    assert out.png is not None and out.final_url == out.inner_link
    again = FakeWeb(web.pages).capture("example.com", "inner", seed=3)
    assert again.inner_link == out.inner_link  # deterministic


@pytest.mark.parametrize(("start", "pages", "robots", "reason", "never"), [
    ("example.com", {"https://example.com/": P(location="https://consent.other-cmp.com/?r=1")}, {},
     "off-domain redirect", "https://consent.other-cmp.com/?r=1"),
    ("example.co.uk", {"https://example.co.uk/": P(location="https://other.co.uk/")}, {},
     "off-domain redirect", "https://other.co.uk/"),
    ("example.com", {"https://example.com/": P(location="https://shop.example.com/home")},
     {"shop.example.com": RobotsResponse(200, "User-agent: *\nDisallow: /home\n")},
     "robots-disallowed", "https://shop.example.com/home"),
    ("example.com", {"https://example.com/": P(location="https://shop.example.com/home")},
     {"shop.example.com": RobotsResponse(503)}, "robots-unavailable", "https://shop.example.com/home"),
    ("example.com", {"https://example.com/": P(location="/members/area")},
     {"example.com": RobotsResponse(200, "User-agent: *\nDisallow: /members\n")},
     "robots-disallowed", "https://example.com/members/area"),
    ("example.com", {}, {"example.com": RobotsResponse(None, error="timeout")}, "robots-unavailable",
     "https://example.com/"),
])
def test_redirects_are_checked_before_they_are_sent(start, pages, robots, reason, never):
    web = FakeWeb(pages, robots)
    out = web.capture(start, "home")
    assert out.reason == reason
    assert never not in web.gets()
    assert out.png is None and out.html is None
    assert robots_before_every_get(web.log)


@pytest.mark.parametrize("redirect", [False, True])
def test_robots_error_is_persisted_with_the_host_that_blocked_capture(folders, redirect):
    dev, locked = folders
    plan = make_plan()
    candidate, cell = plan.initial("tail")[0]
    domain = candidate.domain
    failed_host = f"www.{domain}" if redirect else domain
    pages = {f"https://{domain}/": P(status=301, location=f"https://{failed_host}/")} if redirect else {}
    web = FakeWeb(pages, {failed_host: RobotsResponse(503, error="Unavailable", exception_type="HTTPError")})
    outcome = web.capture(domain, cell.kind)
    record = rc.write_outcome(rc.Slot(cell=cell, candidate=candidate), outcome, dev, locked)
    assert record["status"] == "robots-unavailable"
    assert record["robots_host"] == failed_host
    assert record["robots_status"] == 503 and record["http_status"] is None
    assert record["robots_exception_type"] == "HTTPError" and record["detail"] == "Unavailable"
    assert f"https://{failed_host}/" not in web.gets()


@pytest.mark.slow
@pytest.mark.parametrize("line", ["Access denied", "a" * 299 + "😀extra"])
def test_http_error_records_title_and_first_body_line_during_home_discovery(folders, line):
    from playwright.sync_api import sync_playwright

    dev, locked = folders
    candidate = next(c for c, _ in make_plan().initial("tail"))
    cell = rs.Cell("tail", "inner", "dev")
    body = f"<html><title>Blocked request</title><body><p>{line}</p><p>Extra text</p></body></html>"

    def send(route, timeout_ms):
        headers = {"content-type": "text/html; charset=utf-8"}
        return 403, headers, lambda: route.fulfill(status=403, headers=headers, body=body)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            loader = rc.PlaywrightLoader(browser, send=send, passthrough=lambda route: route.abort())
            outcome = rc.capture_domain(candidate.domain, "inner", loader, lambda host: RobotsResponse(404), seed=1)
        finally:
            browser.close()
    rc.write_outcome(rc.Slot(cell=cell, candidate=candidate), outcome, dev, locked)
    record = json.loads(rc.record_path(dev, candidate.domain).read_text())
    assert record["status"] == "http-error" and record["http_status"] == 403
    assert record["title"] == "Blocked request" and record["detail"] == line[:300]
    assert outcome.png is None and outcome.html is None


def test_inner_link_on_another_host_is_not_eligible():
    web = FakeWeb({"https://example.com/": P(links=["https://blog.example.com/post", "/"])})
    assert web.capture("example.com", "inner").reason == "no-eligible-inner-link"


def test_inner_page_redirect_off_domain_is_dropped():
    web = FakeWeb({"https://example.com/": P(links=["/go"]), "https://example.com/go": P(location="https://x.net/")})
    out = web.capture("example.com", "inner")
    assert out.reason == "off-domain redirect" and "https://x.net/" not in web.gets()


# --- spec test 3: drop rules ---------------------------------------------------------------------------------


@pytest.mark.parametrize(("page", "reason"), [
    (P(status=404), "http-error"),
    (P(status=503), "http-error"),
    (P(error="timeout"), "timeout"),
    (P(error="network"), "network-error"),
    (P(blank=True), "near-blank"),
    (P(title="Just a moment..."), "bot-wall"),
    (P(title="Attention Required! | Cloudflare"), "bot-wall"),
])
def test_each_drop_rule_fires(page, reason):
    web = FakeWeb({"https://example.com/": page})
    assert web.capture("example.com", "home").reason == reason


def test_network_error_is_retried_once():
    web = FakeWeb({"https://example.com/": P(fail_times=1)})
    out = web.capture("example.com", "home")
    assert out.reason is None and out.loads == 2


def test_near_blank_threshold():
    im = Image.new("RGB", (100, 100), (250, 250, 250))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 9, 0), fill=(0, 0, 0))  # 10 px of 10,000 differ: blank
    buf = io.BytesIO()
    im.save(buf, "PNG")
    assert rc.near_blank(buf.getvalue())
    d.rectangle((0, 0, 99, 2), fill=(0, 0, 0))  # 300 px (3%): not blank
    buf = io.BytesIO()
    im.save(buf, "PNG")
    assert not rc.near_blank(buf.getvalue())
    cookie_wall = Image.new("RGB", (100, 100), (40, 40, 40))  # a dark overlay with a dialog is kept
    ImageDraw.Draw(cookie_wall).rectangle((20, 30, 80, 70), fill="white")
    buf = io.BytesIO()
    cookie_wall.save(buf, "PNG")
    assert not rc.near_blank(buf.getvalue())


# --- the run: replacement within the cell, exact counts, outputs, resume ---------------------------------------


def make_plan(n=12):
    by_stratum = {"top10k": [(i, f"top{i}.com") for i in range(1, 31)],
                  "tail": [(10_000 + i, f"tail{i}.org") for i in range(1, 31)]}
    return rs.build_plan(by_stratum, seed=11, size=n, share=Fraction(2, 3))


def scripted(drops: set[str], log: list | None = None):
    def capture(domain, kind):
        if log is not None:
            log.append(domain)
        if domain in drops:
            return rc.Outcome(domain, kind, "off-domain redirect", start_url=f"https://{domain}/", captured_at="t")
        return rc.Outcome(domain, kind, None, start_url=f"https://{domain}/", final_url=f"https://{domain}/p",
                          captured_at="2026-12-22T00:00:00Z", html="<html></html>", png=page_png(domain))
    return capture


def fixed(capture):
    """A factory for a plain capture function (no browser to start or stop)."""
    return lambda: nullcontext(capture)


@pytest.fixture
def folders(tmp_path):
    dev, locked = tmp_path / "dev", tmp_path / "phase2-final"
    dev.mkdir()
    locked.mkdir()
    return dev, locked


def test_dropped_domain_is_replaced_from_its_stratum_and_inherits_the_cell(folders):
    dev, locked = folders
    plan = make_plan()
    first = {s: plan.initial(s) for s in plan.order}
    victim, victim_cell = first["tail"][2][0].domain, first["tail"][2][1]
    slots, records = rc.run(plan, fixed(scripted({victim})), dev, locked, log=lambda _: None)
    repl = [s for s in slots if s.replaces == victim]
    assert len(repl) == 1
    assert repl[0].cell == victim_cell and repl[0].candidate.stratum == "tail"
    assert repl[0].candidate.position == len(first["tail"])  # the first reserve domain
    kept = [s for s in slots if records[s.candidate.domain]["status"] == "kept"]
    assert sorted(s.cell.name() for s in kept) == sorted(c.name() for c, n in plan.quotas.items() for _ in range(n))
    assert records[victim]["status"] == "off-domain redirect"
    # files: dropped and dev records in dev; final pages only in the locked folder
    assert (dev / "records" / f"{victim}.json").is_file()
    for s in kept:
        root = locked if s.cell.portion == "final" else dev
        other = dev if root == locked else locked
        assert (root / "pages" / f"{s.candidate.domain}.png").is_file()
        assert not (other / "pages" / f"{s.candidate.domain}.png").exists()


def test_replacement_that_also_drops_passes_the_cell_on(folders):
    dev, locked = folders
    plan = make_plan()
    victim = plan.initial("top10k")[0][0].domain
    first_reserve = plan.order["top10k"][len(plan.initial("top10k"))].domain
    slots, records = rc.run(plan, fixed(scripted({victim, first_reserve})), dev, locked, log=lambda _: None)
    chain = {s.candidate.domain: s.replaces for s in slots if s.replaces}
    assert chain[first_reserve] == victim
    second = plan.order["top10k"][len(plan.initial("top10k")) + 1].domain
    assert chain[second] == first_reserve and records[second]["status"] == "kept"


def test_reserve_running_out_stops_naming_the_cell(folders):
    dev, locked = folders
    plan = make_plan()
    everything = {c.domain for c in plan.order["tail"]}
    with pytest.raises(ManifestError, match=r"cell tail/\w+/\w+: reserve of stratum tail ran out"):
        rc.run(plan, fixed(scripted(everything)), dev, locked, log=lambda _: None)


def test_interrupted_run_resumes_to_the_same_assignment(folders, tmp_path):
    dev, locked = folders
    plan = make_plan()
    drops = {plan.initial("tail")[1][0].domain, plan.initial("top10k")[4][0].domain}
    whole_dev, whole_locked = tmp_path / "w-dev", tmp_path / "w-phase2-final"
    whole_dev.mkdir()
    whole_locked.mkdir()
    ref, _ = rc.run(plan, fixed(scripted(drops)), whole_dev, whole_locked, log=lambda _: None)

    calls = []
    inner = scripted(drops, calls)

    def crashing(domain, kind):
        if len(calls) == 5:
            raise KeyboardInterrupt  # an interruption (a site's exception would be a capture-error, #103)
        return inner(domain, kind)

    with pytest.raises(KeyboardInterrupt):
        rc.run(plan, fixed(crashing), dev, locked, log=lambda _: None)
    again, _ = rc.run(plan, fixed(scripted(drops)), dev, locked, log=lambda _: None)
    assert again == ref


def test_record_with_a_changed_page_stops_the_run(folders):
    """Codex P2 (#100): redoing a recorded page could move reserve domains between cells, so it stops instead."""
    dev, locked = folders
    plan = make_plan()
    rc.run(plan, fixed(scripted(set())), dev, locked, log=lambda _: None)
    png = next((dev / "pages").glob("*.png"))
    png.write_bytes(b"changed")
    log = []
    with pytest.raises(ManifestError, match=f"{png.stem}: page files differ from its record"):
        rc.run(plan, fixed(scripted(set(), log)), dev, locked, log=lambda _: None)
    assert log == []


def test_page_files_without_a_record_are_redone(folders):
    dev, locked = folders
    plan = make_plan()
    domain = next(c.domain for c, cell in plan.initial("tail") if cell.portion == "dev")
    (dev / "pages").mkdir(parents=True)
    (dev / "pages" / f"{domain}.png").write_bytes(b"interrupted write")
    _, records = rc.run(plan, fixed(scripted(set())), dev, locked, log=lambda _: None)
    assert records[domain]["status"] == "kept"
    assert rc.sha256_file(dev / "pages" / f"{domain}.png") == records[domain]["screenshot_sha256"]


@pytest.mark.parametrize(("field", "value"), [("portion", None), ("page_kind", None), ("replaces", "x.com"),
                                              ("position", 99), ("stratum", "top10k")])
def test_record_conflicting_with_its_slot_stops_the_run(folders, field, value):
    """Codex P2 (#100): a record must match its slot's cell and lineage, or the run stops."""
    dev, locked = folders
    plan = make_plan()
    victim = plan.initial("tail")[0][0].domain
    rc.run(plan, fixed(scripted({victim})), dev, locked, log=lambda _: None)
    path = dev / "records" / f"{victim}.json"  # a dropped record: always in the dev folder
    rec = json.loads(path.read_text())
    flip = {"portion": {"dev": "final", "final": "dev"}, "page_kind": {"home": "inner", "inner": "home"}}
    rec[field] = flip[field][rec[field]] if value is None else value
    path.write_text(json.dumps(rec))
    with pytest.raises(ManifestError, match=f"{victim}: record {field}=.*; stop"):
        rc.run(plan, fixed(scripted({victim})), dev, locked, log=lambda _: None)


def test_record_with_no_slot_stops_the_run(folders):
    dev, locked = folders
    plan = make_plan()
    rc.run(plan, fixed(scripted(set())), dev, locked, log=lambda _: None)
    stray = plan.order["tail"][-1]
    (dev / "records" / f"{stray.domain}.json").write_text(json.dumps(
        {"domain": stray.domain, "status": "off-domain redirect", "portion": "dev"}))
    with pytest.raises(ManifestError, match=f"{stray.domain}: recorded, but has no slot"):
        rc.run(plan, fixed(scripted(set())), dev, locked, log=lambda _: None)


def test_identity_change_refuses_resume(folders):
    dev, _ = folders
    rc.check_identity(dev, {"a": 1, "git_commit": "x"})
    rc.check_identity(dev, {"a": 1, "git_commit": "x"})
    with pytest.raises(ManifestError, match="'git_commit' differs"):
        rc.check_identity(dev, {"a": 1, "git_commit": "y"})


def test_finish_writes_lists_with_no_locked_url_in_the_repo(folders, tmp_path):
    dev, locked = folders
    config = tmp_path / "config"
    config.mkdir()
    plan = make_plan()
    drops = {plan.initial("tail")[0][0].domain}
    slots, records = rc.run(plan, fixed(scripted(drops)), dev, locked, log=lambda _: None)
    rc.check_identity(dev, {"run": 1})
    rc.check_identity(locked, {"run": 1})
    (locked / rs.ASSIGN_FINAL).write_text("stratum\n")
    (dev / "pages" / "leftover.png").write_bytes(b"not in any record")
    sample = {k: "x" for k in ("tranco_list_id", "tranco_date", "tranco_sha256", "blocklist", "blocklist_version",
                               "blocklist_sha256", "psl_version", "psl_sha256", "assignment_dev_sha256",
                               "assignment_final_sha256")}
    sample.update(seed=11, size=12, final_share="2/3")
    identity = rc.run_identity(sample, "s" * 64, IDENTITY, {"commit": "c"})
    body = rc.finish(plan, slots, records, dev, locked, config, sample, "s" * 64, identity,
                     {"commit": "c", "dirty": False})
    sites = rs.read_csv_strict(config / rc.SITES, key="domain")
    locked_sites = rs.read_csv_strict(locked / rc.SITES_FINAL, key="domain")
    assert len(locked_sites) == 8 and {r["portion"] for r in locked_sites} == {"final"}
    assert {r["status"] for r in sites if r["portion"] == "final"} <= {"off-domain redirect"}
    assert len([r for r in sites if r["status"] == "kept"]) == 4
    repo_text = (config / rc.SITES).read_text() + (config / rc.CAPTURE_JSON).read_text()
    assert not [r["domain"] for r in locked_sites if r["domain"] in repo_text]
    assert body["drops"] == {"off-domain redirect": {plan.initial("tail")[0][1].name(): 1}}
    listed = {e["path"] for e in read_manifest(dev / rc.MANIFEST)["files"]}
    assert "pages/leftover.png" not in listed and "run.json" in listed
    assert len(listed) == len([p for p in dev.rglob("*") if p.is_file()]) - 2  # minus manifest and leftover
    assert json.loads((config / rc.CAPTURE_JSON).read_text())["sites_final_csv_sha256"]
    trust_store = json.loads((config / rc.CAPTURE_JSON).read_text())["robots_trust_store"]
    assert trust_store["name"] == "certifi" and trust_store["version"]
    with pytest.raises(ManifestError):
        rc.finish(plan, slots, records, dev, locked, config, sample, "s" * 64, identity,
                  {"commit": "c", "dirty": False})


def test_dev_folder_rules(tmp_path):
    locked = tmp_path / "phase2-final"
    with pytest.raises(ManifestError, match="'final'"):
        rc.check_dev_out(tmp_path / "final-copy", locked)
    with pytest.raises(ManifestError, match="overlap"):
        rc.check_dev_out(locked.parent, locked)


# --- the real loader over a fake network (Chromium) ----------------------------------------------------------


@pytest.mark.slow
def test_playwright_loader_checks_every_hop_before_it_is_sent():
    pytest.importorskip("playwright")
    from playwright.sync_api import sync_playwright

    log = []
    html = {
        "https://example.com/": (301, {"location": "https://www.example.com/"}, ""),
        "https://www.example.com/": (200, {"content-type": "text/html"},
                                     ("<html lang='de'><title>Home</title><body style='background:"
                                     "repeating-linear-gradient(45deg,#000 0 4px,#fff 4px 8px)'>"
                                     "<a href='/news/1'>n</a><a href='https://blog.example.com/p'>b</a></body></html>")),
        "https://www.example.com/news/1": (302, {"location": "/news/1/full"}, ""),
        "https://example.org/": (302, {"location": "https://consent.cmp-host.net/?r=example.org"}, ""),
        "https://www.example.com/news/1/full": (200, {"content-type": "text/html"},
                                                ("<html><title>Story</title><body style='background:repeating-linear-"
                                                "gradient(45deg,#00f 0 4px,#ff0 4px 8px)'>text</body>"
                                                "<script>setTimeout(()=>{location.href='https://evil.example.net/'},"
                                                "50)</script></html>")),
    }

    def send(route, timeout_ms):
        url = route.request.url
        log.append(("get", url))
        status, headers, body = html.get(url, (404, {}, ""))
        return status, headers, lambda: route.fulfill(status=status, headers=headers, body=body)

    def robots(host):
        log.append(("robots", host))
        return RobotsResponse(404)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            loader = rc.PlaywrightLoader(browser, send=send, passthrough=lambda route: route.abort())
            out = rc.capture_domain("example.com", "inner", loader, robots, seed=1)
            home_only = rc.capture_domain("example.com", "home", loader, robots, seed=1)
            consent = rc.capture_domain("example.org", "home", loader, robots, seed=1)
        finally:
            browser.close()
    gets = [e[1] for e in log if e[0] == "get"]
    assert "https://evil.example.net/" not in gets and "https://blog.example.com/p" not in gets
    assert out.reason == "off-domain redirect"  # the inner page's script navigates off-domain while settling
    assert out.inner_link == "https://www.example.com/news/1"
    assert gets[:4] == ["https://example.com/", "https://www.example.com/", "https://www.example.com/news/1",
                        "https://www.example.com/news/1/full"]
    assert robots_before_every_get(log)
    assert home_only.reason is None and home_only.final_url == "https://www.example.com/"
    assert home_only.language == "de" and home_only.png is not None and home_only.http_status == 200
    assert consent.reason == "off-domain redirect" and consent.png is None
    assert not [u for u in gets if "cmp-host.net" in u]


@pytest.mark.slow
def test_playwright_loader_real_send_follows_redirects_hop_by_hop():
    """The real ``route_send`` (``route.fetch(max_redirects=0)`` + ``fulfill(response=...)``) against a local
    server: each hop is a separate request that passes the guard, and the last one renders."""
    pytest.importorskip("playwright")
    import http.server
    import threading

    from playwright.sync_api import sync_playwright

    served = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            served.append(self.path)
            if self.path in ("/", "/a"):
                self.send_response(302)
                self.send_header("Location", "/a" if self.path == "/" else "/b")
                self.end_headers()
                return
            body = b"<html lang='fr'><title>B</title><body style='background:repeating-linear-gradient(45deg,"
            body += b"#000 0 4px,#fff 4px 8px)'>b <a href='/c'>c</a></body></html>"
            self.send_response(200 if self.path == "/b" else 404)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    checked = []

    def guard(url):
        checked.append(url)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                res = rc.PlaywrightLoader(browser).load(base + "/", guard, capture=True)
            finally:
                browser.close()
    finally:
        server.shutdown()
    assert res.error is None and res.blocked is None, res.detail
    assert res.requested == [base + "/", base + "/a", base + "/b"]
    assert served[:3] == ["/", "/a", "/b"]
    assert list(dict.fromkeys(checked)) == res.requested  # every hop guarded (redirect targets twice: early too)
    assert res.status == 200 and res.final_url == base + "/b" and res.lang == "fr" and res.title == "B"
    assert res.links == [base + "/c"] and res.png and "b " in res.html


@pytest.mark.slow
def test_playwright_loader_collects_svg_and_odd_hrefs_as_strings():
    """Issue #101: SVG ``<a href>`` (whose ``.href`` is an ``SVGAnimatedString``), ``<base href>``, and odd hrefs
    all come back as strings; the inner-link rule then runs without raising."""
    pytest.importorskip("playwright")
    from playwright.sync_api import sync_playwright

    body = ("<html><head><base href='https://www.example.com/dir/'></head><title>Home</title><body>"
            "<a href='rel'>r</a><a href='/abs'>a</a><a href='  /padded  '>p</a><a href=''>e</a>"
            "<a href='http://[::1'>bad</a><a href='https://www.example.com:99999/p'>port</a>"
            "<a href='javascript:void(0)'>j</a><a href='#top'>t</a>"
            "<svg width='50' height='50'><a href='/svg-link'><rect width='50' height='50'/></a>"
            "<a xlink:href='/xlink-only' xmlns:xlink='http://www.w3.org/1999/xlink'><circle r='5'/></a></svg>"
            "<math><a href='/mathml'>m</a></math>"
            "</body></html>")

    def send(route, timeout_ms):
        return 200, {"content-type": "text/html"}, lambda: route.fulfill(
            status=200, headers={"content-type": "text/html"}, body=body)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            res = rc.PlaywrightLoader(browser, send=send, passthrough=lambda route: route.abort()).load(
                "https://www.example.com/", lambda url: None, capture=False)
        finally:
            browser.close()
    assert res.error is None and res.blocked is None, res.detail
    assert res.links and all(isinstance(h, str) for h in res.links), res.links
    assert "https://www.example.com/svg-link" in res.links
    assert "https://www.example.com/dir/rel" in res.links  # resolved against <base>, as a.href does
    assert "https://www.example.com/xlink-only" not in res.links  # not a[href]
    assert not [h for h in res.links if "[::1" in h or "99999" in h]  # parser failures dropped in the browser
    links = rc.eligible_links(res.links, res.final_url, Robots.allow_all())
    assert {"https://www.example.com/svg-link", "https://www.example.com/dir/rel", "https://www.example.com/abs",
            "https://www.example.com/padded", "https://www.example.com/dir/"} <= set(links)


def test_contact_sheet_reads_dev_pages_only_and_never_overwrites(folders, tmp_path):
    dev, locked = folders
    rc.run(make_plan(), fixed(scripted(set())), dev, locked, log=lambda _: None)
    out = tmp_path / "sheets" / "dev.png"
    shown = rc.contact_sheet(dev, out, n=3, seed=1)
    assert len(shown) == 3 and out.is_file()
    assert all((dev / "pages" / f"{d}.png").is_file() for d in shown)
    assert shown == rc.contact_sheet(dev, tmp_path / "sheets" / "again.png", n=3, seed=1)
    with pytest.raises(ManifestError, match="overwrite"):
        rc.contact_sheet(dev, out, n=3)
    with pytest.raises(ManifestError, match="dev pages only"):
        rc.contact_sheet(locked, tmp_path / "x.png")


# --- Codex #100: finish is resumable; capture.json is the completion marker ------------------------------------


SAMPLE = {**{k: "x" for k in ("tranco_list_id", "tranco_date", "tranco_sha256", "blocklist", "blocklist_version",
                              "blocklist_sha256", "psl_version", "psl_sha256", "assignment_dev_sha256",
                              "assignment_final_sha256")}, "seed": 11, "size": 12, "final_share": "2/3"}
IDENTITY = {"playwright_version": "1", "chromium_version": "2", "page_user_agent": "ua", "user_agent_robots": "r",
            "robots_trust_store": {"name": "certifi", "version": "test"}}


def captured(dev, locked, plan, factory, workers=1):
    slots, records = rc.run(plan, factory, dev, locked, workers=workers, log=lambda _: None)
    for root in (dev, locked):
        if not (root / rc.RUN_JSON).exists():
            rc.check_identity(root, {"run": 1})
    if not (locked / rs.ASSIGN_FINAL).exists():
        (locked / rs.ASSIGN_FINAL).write_text("stratum\n")
    return slots, records


def finish(plan, slots, records, dev, locked, config):
    return rc.finish(plan, slots, records, dev, locked, config, SAMPLE, "s" * 64, IDENTITY,
                     {"commit": "c", "dirty": False})


def test_interrupted_finish_resumes_and_capture_json_is_written_last(folders, tmp_path, monkeypatch):
    dev, locked = folders
    config = tmp_path / "config"
    config.mkdir()
    plan = make_plan()
    slots, records = captured(dev, locked, plan, fixed(scripted({plan.initial("tail")[0][0].domain})))
    real_put = rc.put_once

    def crash_at_manifest(path, data):
        if path.name == rc.MANIFEST:
            raise KeyboardInterrupt
        return real_put(path, data)

    monkeypatch.setattr(rc, "put_once", crash_at_manifest)
    with pytest.raises(KeyboardInterrupt):
        finish(plan, slots, records, dev, locked, config)
    assert (config / rc.SITES).exists() and not (dev / rc.MANIFEST).exists()
    assert rc.check_finished(config, dev, locked) is None  # partial outputs do not mean finished
    monkeypatch.setattr(rc, "put_once", real_put)
    body = finish(plan, slots, records, dev, locked, config)
    assert rc.check_finished(config, dev, locked)["final_manifest_sha256"] == body["final_manifest_sha256"]
    names = [p.name for p in (dev / rc.MANIFEST, locked / rc.MANIFEST, config / rc.CAPTURE_JSON)]
    mtimes = [p.stat().st_mtime_ns for p in (dev / rc.MANIFEST, locked / rc.MANIFEST, config / rc.CAPTURE_JSON)]
    assert mtimes[2] >= max(mtimes[:2]), names


def test_finish_refuses_a_partial_output_that_differs(folders, tmp_path):
    dev, locked = folders
    config = tmp_path / "config"
    config.mkdir()
    plan = make_plan()
    slots, records = captured(dev, locked, plan, fixed(scripted(set())))
    (config / rc.SITES).write_text("rank,domain\n")
    with pytest.raises(ManifestError, match="exists and differs"):
        finish(plan, slots, records, dev, locked, config)
    assert not (config / rc.CAPTURE_JSON).exists()


def test_capture_json_that_does_not_validate_is_refused(folders, tmp_path):
    dev, locked = folders
    config = tmp_path / "config"
    config.mkdir()
    plan = make_plan()
    slots, records = captured(dev, locked, plan, fixed(scripted(set())))
    finish(plan, slots, records, dev, locked, config)
    (locked / rc.SITES_FINAL).write_text("changed\n")
    with pytest.raises(ManifestError, match="does not match its sites_final_csv_sha256"):
        rc.check_finished(config, dev, locked)


# --- Codex #100 P1: each worker starts and stops its own capturer, through finalization -----------------------


def test_multi_worker_run_owns_capturers_per_thread_and_finishes(folders, tmp_path):
    dev, locked = folders
    config = tmp_path / "config"
    config.mkdir()
    plan = make_plan()
    drops = {plan.initial("tail")[1][0].domain, plan.initial("top10k")[2][0].domain}
    events, lock = [], threading.Lock()

    @contextmanager
    def factory():
        me = threading.get_ident()
        with lock:
            events.append(("start", me))
        try:
            yield scripted(drops)
        finally:
            with lock:
                events.append(("stop", me))

    slots, records = captured(dev, locked, plan, factory, workers=3)
    starts = [t for e, t in events if e == "start"]
    stops = [t for e, t in events if e == "stop"]
    assert sorted(starts) == sorted(stops) and threading.get_ident() not in starts
    assert len(starts) > 3  # one per worker per wave (a replacement wave follows the drops)
    body = finish(plan, slots, records, dev, locked, config)
    assert sum(body["kept"].values()) == 12
    one_dev, one_locked = tmp_path / "one-dev", tmp_path / "one-phase2-final"
    one_dev.mkdir()
    one_locked.mkdir()
    ref, _ = rc.run(plan, fixed(scripted(drops)), one_dev, one_locked, log=lambda _: None)
    assert slots == ref  # the same assignment with 1 or 3 workers


def test_worker_error_stops_the_wave_and_every_capturer_is_closed_on_its_thread(folders, monkeypatch):
    """An error with our own files (here: writing a record) stops the run; a site's error would not (#103)."""
    dev, locked = folders
    plan = make_plan()
    events, lock = [], threading.Lock()
    boom = scripted(set())
    real_write = rc.write_outcome

    def write(slot, out, dev_out, final_dir):
        if slot.candidate.domain == plan.initial("top10k")[3][0].domain:
            raise RuntimeError("disk gone")
        return real_write(slot, out, dev_out, final_dir)

    monkeypatch.setattr(rc, "write_outcome", write)

    @contextmanager
    def factory():
        with lock:
            events.append(("start", threading.get_ident()))
        try:
            yield boom
        finally:
            with lock:
                events.append(("stop", threading.get_ident()))

    with pytest.raises(RuntimeError, match="disk gone"):
        rc.run(plan, factory, dev, locked, workers=2, log=lambda _: None)
    assert sorted(t for e, t in events if e == "start") == sorted(t for e, t in events if e == "stop")


@pytest.mark.slow
def test_playwright_multi_worker_run_through_finish(folders, tmp_path):
    """Codex #100 P1, with real Chromium: two worker threads each start and stop their own Playwright, one domain
    redirects off-domain and is replaced, and the run finishes (manifests, lists, capture.json)."""
    pytest.importorskip("playwright")
    from functools import partial

    dev, locked = folders
    config = tmp_path / "config"
    config.mkdir()
    plan = make_plan()
    victim = plan.initial("top10k")[0][0].domain
    style = "background:repeating-linear-gradient(45deg,#000 0 4px,#fff 4px 8px)"

    def send(route, timeout_ms):
        parts = urlsplit(route.request.url)
        if parts.hostname == victim:
            status, headers, body = 302, {"location": "https://consent.elsewhere.net/"}, ""
        elif parts.path in ("/", "/about"):
            status, headers = 200, {"content-type": "text/html"}
            body = f"<html lang='en'><title>{parts.path}</title><body style='{style}'><a href='/about'>a</a></body>"
        else:
            status, headers, body = 404, {}, ""
        return status, headers, lambda: route.fulfill(status=status, headers=headers, body=body)

    factory = partial(rc.playwright_capturer, 11, send=send, passthrough=lambda route: route.abort(),
                      robots_fetch=lambda host: RobotsResponse(404))
    slots, records = captured(dev, locked, plan, factory, workers=2)
    assert records[victim]["status"] == "off-domain redirect"
    assert any(s.replaces == victim for s in slots)
    body = finish(plan, slots, records, dev, locked, config)
    assert sum(body["kept"].values()) == 12 and rc.check_finished(config, dev, locked)


def test_recovery_doc_exists_and_names_every_stop_message():
    """The CLI points to the recovery doc on a stop; each stop message has a section there."""
    doc = (rc.REPO_ROOT / rc.RECOVERY_DOC).read_text(encoding="utf-8")
    for phrase in ("page files differ from its record", "but its slot has", "recorded, but has no slot",
                   "record in the wrong folder", "resume refused", "exists and differs",
                   "capture.json exists but"):
        assert phrase in doc, phrase


def test_quarantined_record_is_redone_in_place_or_refused(folders):
    """The recovery doc's redo in place: moving a damaged page aside either resumes in its own slot (no other
    slot changes, even if the redo now drops) or is refused before anything is captured."""
    dev, locked = folders
    plan = make_plan()
    init = plan.initial("tail")
    early, last = init[0][0].domain, init[-1]
    before, _ = rc.run(plan, fixed(scripted({early})), dev, locked, log=lambda _: None)
    root = locked if last[1].portion == "final" else dev
    quarantine = root / "quarantine"
    quarantine.mkdir()
    for p in (rc.record_path(root, last[0].domain), *rc.page_paths(root, last[0].domain)):
        p.rename(quarantine / p.name)
    after, records = rc.run(plan, fixed(scripted({early, last[0].domain})), dev, locked, log=lambda _: None)
    old, new = {s.candidate.domain: s for s in before}, {s.candidate.domain: s for s in after}
    assert all(new[d] == s for d, s in old.items())
    assert records[last[0].domain]["status"] == "off-domain redirect"
    assert [s.replaces for s in after if s.candidate.domain not in old] == [last[0].domain]
    # refused case: the dropped domain's replacement is recorded, so it depends on that domain's place in the queue
    (dev / "quarantine").mkdir()
    rc.record_path(dev, early).rename(dev / "quarantine" / f"{early}.json")
    calls = []
    with pytest.raises(ManifestError, match="recorded, but has no slot"):
        rc.run(plan, fixed(scripted(set(), calls)), dev, locked, log=lambda _: None)
    assert calls == []  # nothing captured


# --- Codex #100 re-check: a retry through capture_run passes the git check with the capture's own files ------


def test_capture_run_retry_after_interrupted_finish_passes_the_git_check(tmp_path, monkeypatch):
    import subprocess

    def git(*args):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    repo = tmp_path / "repo"
    repo.mkdir()
    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (repo / "README").write_text("x\n")
    git("add", "README")
    git("commit", "-q", "-m", "init")
    config = repo / "configs" / "phase2" / "real_clean"
    tranco = tmp_path / "tranco.csv"
    tranco.write_text("".join(f"{i},top{i}.com\n" for i in range(1, 31))
                      + "".join(f"{10_000 + i},tail{i}.org\n" for i in range(1, 31)))
    block = tmp_path / "domains"
    block.write_text("blocked.example\n")
    locked = tmp_path / "drive" / "phase2-final" / "real_clean"
    locked.parent.mkdir(parents=True)
    dev = tmp_path / "dev"
    rs.sample(tranco, "T1", "2026-12-22", block, "v1", locked, seed=5, size=12, config_dir=config, repo_root=repo)
    plan, _ = rs.load_plan(tranco, block, 5, 12, Fraction(2, 3))
    drops = {plan.initial("tail")[0][0].domain}
    factory = lambda seed: nullcontext(scripted(drops))
    versions = {"playwright_version": "1", "chromium_version": "2", "page_user_agent": "ua"}
    args = {"dev_out": dev, "workers": 2, "config_dir": config, "repo_root": repo, "factory": factory,
            "versions": versions}

    real_write = rs.write_once

    def crash_at_capture_json(path, data):
        if path.name == rc.CAPTURE_JSON:
            raise KeyboardInterrupt
        return real_write(path, data)

    monkeypatch.setattr(rs, "write_once", crash_at_capture_json)
    with pytest.raises(KeyboardInterrupt):
        rc.capture_run(tranco, block, locked, **args)
    monkeypatch.setattr(rs, "write_once", real_write)
    assert (config / rc.SITES).exists() and not (config / rc.CAPTURE_JSON).exists()

    # an unrelated untracked file is refused, naming it
    (repo / "notes.txt").write_text("x")
    with pytest.raises(ManifestError, match="notes.txt"):
        rc.capture_run(tranco, block, locked, **args)
    (repo / "notes.txt").unlink()
    # the capture's own untracked outputs are allowed, and the retry finishes
    body = rc.capture_run(tranco, block, locked, **args)
    assert body["git_dirty"] is False
    assert rc.check_finished(config, dev, locked) is not None
    with pytest.raises(ManifestError, match="finished"):
        rc.capture_run(tranco, block, locked, **args)


def test_capture_git_state_rejects_a_modified_tracked_own_output(tmp_path):
    import subprocess

    repo = tmp_path / "repo"
    config = repo / "cfg"
    config.mkdir(parents=True)
    for args in (["init", "-q"], ["config", "user.email", "t@example.com"], ["config", "user.name", "t"]):
        subprocess.run(["git", *args], cwd=repo, check=True)
    (config / rc.SITES).write_text("a\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "x"], cwd=repo, check=True)
    (config / rs.SAMPLE_JSON).write_text("{}")
    assert rc.capture_git_state(repo, config, False)["untracked_own_outputs"] == ["cfg/sample.json"]
    (config / rc.SITES).write_text("changed\n")
    with pytest.raises(ManifestError, match="cfg/sites.csv"):
        rc.capture_git_state(repo, config, False)
    assert rc.capture_git_state(repo, config, True)["dirty"] is True


def test_reserves_lists_reserve_assignments_and_withholds_kept_final_domains_from_the_repo_text(tmp_path):
    """Restart guide (Codex P2 on #102): the partial run's reserve assignments, for DECISIONS."""
    def rec(folder, domain, portion, status, replaces=""):
        path = folder / "records" / f"{domain}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"domain": domain, "stratum": "top", "page_kind": "home", "portion": portion,
                                    "status": status, "replaces": replaces}), encoding="utf-8")

    dev_q, final_q = tmp_path / "dev" / "quarantine" / "s", tmp_path / "final_area" / "quarantine" / "s"
    rec(dev_q, "initial.com", "dev", "kept")
    rec(dev_q, "devres.com", "dev", "kept", "a.com")
    rec(dev_q, "dropres.com", "dev", "timeout", "b.com")
    rec(final_q / "dev-records-claiming-final", "finaldrop.com", "final", "bot-wall", "c.com")
    rec(final_q, "secretfinal.com", "final", "kept", "d.com")
    (final_q / "run.json").write_text("{}", encoding="utf-8")
    full = final_q / "reserves_full.csv"
    text = rc.list_reserves([dev_q, final_q], full, repo_root=tmp_path / "repo")
    assert "secretfinal.com" not in text and "initial.com" not in text
    assert text.splitlines() == ["domain,cell,portion,status,replaces",
                                 "devres.com,top/home/dev,dev,kept,a.com",
                                 "dropres.com,top/home/dev,dev,timeout,b.com",
                                 "finaldrop.com,top/home/final,final,bot-wall,c.com",
                                 "(withheld: final),top/home/final,final,kept,d.com"]
    assert "secretfinal.com,top/home/final,final,kept,d.com" in full.read_text(encoding="utf-8")
    assert rc.list_reserves([dev_q, final_q], full, repo_root=tmp_path / "repo") == text  # rerun accepted
    with pytest.raises(ManifestError, match="final"):
        rc.list_reserves([dev_q], tmp_path / "dev" / "full.csv", repo_root=tmp_path / "repo")


# --- issue #103: odd Playwright values and the per-domain error boundary ---------------------------------------


class OddPage:
    """A stand-in for a Playwright page whose scripts were tampered with by the site."""

    def __init__(self, links=None, lang=None, title=None, url="https://www.example.com/x", html="<html></html>",
                 png=b"png"):
        self.values = {"links": links, "lang": lang}
        self._title, self.url, self._html, self._png = title, url, html, png

    def title(self):
        return self._title

    def evaluate(self, script):
        return self.values["links"] if script == rc.LINKS_JS else self.values["lang"]

    def content(self):
        return self._html

    def screenshot(self, **kwargs):
        return self._png


@pytest.mark.parametrize("links", [None, 7, "a string", {"0": "/a"}, [None, {}, 3, "https://www.example.com/a"]])
def test_read_page_treats_odd_evaluate_results_as_no_links(links):
    res = rc.LoadResult()
    rc.read_page(OddPage(links=links, lang={"x": 1}, title=None), capture=False, res=res)
    assert res.links == (["https://www.example.com/a"] if isinstance(links, list) else [])
    assert res.lang == "" and res.title == "" and res.final_url == "https://www.example.com/x"


@pytest.mark.parametrize("page", [OddPage(html=None), OddPage(png="not bytes"), OddPage(url=None)])
def test_read_page_refuses_odd_page_content_and_the_boundary_drops_it(page):
    with pytest.raises(TypeError):
        rc.read_page(page, capture=True, res=rc.LoadResult())


def test_capture_error_is_dropped_with_type_and_message_and_replaced_and_the_run_goes_on(folders):
    dev, locked = folders
    plan = make_plan()
    victim, cell = plan.initial("top10k")[1][0].domain, plan.initial("top10k")[1][1]
    odd = plan.initial("tail")[0][0].domain
    inner = scripted(set())
    starts = []

    def capture(domain, kind):
        if domain == victim:
            raise RuntimeError("Target page, context or browser has been closed\nCall log: ...")
        if domain == odd:
            return None  # a capturer returning nonsense is a capture error too
        return inner(domain, kind)

    @contextmanager
    def factory():
        starts.append(1)
        yield capture

    slots, records = rc.run(plan, factory, dev, locked, workers=1, log=lambda _: None)
    assert records[victim]["status"] == "capture-error"
    assert records[victim]["detail"] == "RuntimeError: Target page, context or browser has been closed"
    assert records[odd]["status"] == "capture-error" and records[odd]["detail"].startswith("TypeError")
    repl = [s for s in slots if s.replaces == victim]
    assert len(repl) == 1 and repl[0].cell == cell and records[repl[0].candidate.domain]["status"] == "kept"
    kept = [s for s in slots if records[s.candidate.domain]["status"] == "kept"]
    assert len(kept) == sum(plan.quotas.values())
    assert len(starts) >= 4  # a fresh capturer after each capture error, plus one for the replacement wave


def test_capture_error_mid_capture_through_capture_domain_is_dropped(folders):
    """A loader that raises after the home page loaded (mid-capture) does not stop the run."""
    dev, locked = folders
    plan = make_plan()
    victim = plan.initial("tail")[2][0].domain

    class Exploding(FakeWeb):
        def load(self, url, guard, capture):
            if self.contexts >= 1:  # the home page loaded; the inner page load raises
                raise KeyError("lang")
            return super().load(url, guard, capture)

    def capture(domain, kind):
        pages = {f"https://{domain}/": P(links=["/a"]), f"https://{domain}/a": P()}
        if domain == victim:
            return Exploding(pages).capture(domain, "inner")
        return FakeWeb(pages).capture(domain, kind)

    slots, records = rc.run(plan, fixed(capture), dev, locked, log=lambda _: None)
    assert records[victim]["status"] == "capture-error" and records[victim]["detail"] == "KeyError: 'lang'"
    assert any(s.replaces == victim for s in slots)


def test_bad_page_text_cannot_abort_a_wave(folders):
    dev, locked = folders
    plan = make_plan()
    first, second = [c.domain for c, _ in plan.initial("tail")[:2]]
    normal = scripted(set())

    def capture(domain, kind):
        if domain == first:
            return rc.Outcome(domain, kind, "http-error", title="A\ud800", detail="B\udfff")
        out = normal(domain, kind)
        if domain == second:
            out.final_url = "https://example.com/\ud800"
        return out

    _, records = rc.run(plan, fixed(capture), dev, locked, workers=1, log=lambda _: None)
    assert records[first]["title"] == "A\ufffd" and records[first]["detail"] == "B\ufffd"
    assert records[second]["status"] == "capture-error"
    assert records[second]["detail"].startswith("UnicodeEncodeError")
    assert not any(path.exists() for root in folders for path in rc.page_paths(root, second))


def test_own_file_errors_still_stop_the_run(folders, monkeypatch):
    dev, locked = folders
    plan = make_plan()

    def disk_full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(rc, "_atomic", disk_full)
    with pytest.raises(OSError, match="No space left"):
        rc.run(plan, fixed(scripted(set())), dev, locked, workers=2, log=lambda _: None)


@pytest.mark.parametrize("errors,flag", [(0, False), (1, True)])
def test_finish_reports_capture_errors_and_flags_over_one_percent(folders, tmp_path, errors, flag):
    dev, locked = folders
    config = tmp_path / "config"
    config.mkdir()
    plan = make_plan()
    victims = {plan.initial("tail")[0][0].domain} if errors else set()
    inner = scripted(set())

    def capture(domain, kind):
        if domain in victims:
            raise ValueError("odd")
        return inner(domain, kind)

    slots, records = captured(dev, locked, plan, fixed(capture))
    body = finish(plan, slots, records, dev, locked, config)
    attempts = len(records)
    assert body["capture_errors"] == {"count": errors, "attempts": attempts, "share": errors / attempts,
                                      "review_threshold": 0.01, "flag_for_review": flag}
    sites = rs.read_csv_strict(config / rc.SITES, key="domain")
    errs = [r for r in sites if r["status"] == "capture-error"]
    assert len(errs) == errors and all(r["capture_error"] == "ValueError: odd" for r in errs)
    assert all(r["capture_error"] == "" for r in sites if r["status"] != "capture-error")


@pytest.mark.slow
def test_playwright_page_that_breaks_builtins_gives_no_links_not_a_crash():
    """Issue #103 with real Chromium: the page replaces ``Array.from``, ``Array.prototype.filter``,
    ``querySelectorAll`` and ``document.title``. The read returns plain types and the domain is not raised."""
    pytest.importorskip("playwright")
    from playwright.sync_api import sync_playwright

    body = ("<html lang='en'><title>T</title><body style='background:repeating-linear-gradient(45deg,#000 0 4px,"
            "#fff 4px 8px)'><a href='/a'>a</a><script>Array.from = () => null; Array.prototype.filter = () => null;"
            "Object.defineProperty(document, 'title', {get() { return {odd: 1}; }});"
            "Document.prototype.querySelectorAll = () => null;</script></body></html>")

    def send(route, timeout_ms):
        return 200, {"content-type": "text/html"}, lambda: route.fulfill(
            status=200, headers={"content-type": "text/html"}, body=body)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            loader = rc.PlaywrightLoader(browser, send=send, passthrough=lambda route: route.abort())
            res = loader.load("https://www.example.com/", lambda url: None, capture=True)
            out = rc.capture_guarded(lambda d, k: rc.capture_domain(d, k, loader, lambda h: RobotsResponse(404), 1),
                                     "example.com", "inner")
        finally:
            browser.close()
    assert res.error is None, res.detail
    assert res.links == [] and isinstance(res.title, str) and isinstance(res.html, str) and res.png
    assert out.reason == "no-eligible-inner-link"


def test_first_line_never_raises_on_an_empty_message():
    assert rc.first_line(RuntimeError("")) == "RuntimeError"
    assert rc.first_line(RuntimeError("a\nb")) == "a"


@pytest.mark.slow
def test_playwright_route_handler_error_is_re_raised_not_a_timeout():
    """Issue #103: an unexpected exception in the route handler is re-raised by ``load`` (and becomes a
    capture-error at the boundary), instead of leaving the request hanging until the 30 s timeout."""
    pytest.importorskip("playwright")
    import time

    from playwright.sync_api import sync_playwright

    def send(route, timeout_ms):
        raise ValueError("unexpected header shape")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            loader = rc.PlaywrightLoader(browser, send=send, passthrough=lambda route: route.abort())
            t0 = time.monotonic()
            with pytest.raises(ValueError, match="unexpected header shape"):
                loader.load("https://www.example.com/", lambda url: None, capture=True)
            assert time.monotonic() - t0 < 15
            out = rc.capture_guarded(lambda d, k: rc.capture_domain(d, k, loader, lambda h: RobotsResponse(404), 1),
                                     "example.com", "home")
        finally:
            browser.close()
    assert out.reason == "capture-error" and out.detail == "ValueError: unexpected header shape"


# --- Codex on #104 -----------------------------------------------------------------------------------------------


def test_capture_error_detail_is_the_first_line_only_at_most_200_chars():
    def raiser(exc):
        def capture(domain, kind):
            raise exc
        return capture

    out = rc.capture_guarded(raiser(RuntimeError("short\nsecret diagnostic line 2\nline 3")), "a.com", "home")
    assert out.detail == "RuntimeError: short"
    long = rc.capture_guarded(raiser(ValueError("x" * 500 + "\nmore")), "a.com", "home")
    assert long.detail == "ValueError: " + "x" * 200
    assert rc.capture_guarded(raiser(KeyError()), "a.com", "home").detail == "KeyError"


class RouteFailsDuring(OddPage):
    """A page whose route callback fails while it is read (as Playwright may dispatch one during a call)."""

    def __init__(self, state, during, then_raise=None):
        super().__init__(links=[], lang="en", title="T")
        self.state, self.during, self.then_raise = state, during, then_raise

    def _maybe(self, name):
        if name == self.during:
            self.state["exc"] = ValueError("route callback failed")
            if self.then_raise is not None:
                raise self.then_raise

    def screenshot(self, **kwargs):
        self._maybe("screenshot")
        return super().screenshot(**kwargs)

    def title(self):
        self._maybe("title")
        return super().title()


@pytest.mark.parametrize("during", ["screenshot", "title"])
def test_route_failure_during_collection_is_re_raised(during):
    state = {"exc": None}
    with pytest.raises(ValueError, match="route callback failed"):
        rc.collect(RouteFailsDuring(state, during), True, rc.LoadResult(), state)


def test_route_failure_during_collection_wins_over_a_playwright_error():
    pytest.importorskip("playwright")
    from playwright.sync_api import Error as PwError

    state = {"exc": None}
    with pytest.raises(ValueError, match="route callback failed"):
        rc.collect(RouteFailsDuring(state, "screenshot", PwError("Target closed")), True, rc.LoadResult(), state)
    plain = rc.LoadResult()
    rc.collect(RouteFailsDuring({"exc": None}, "none", None), True, plain, {"exc": None})
    assert plain.error is None and plain.png == b"png"


def counting_factory(capture, fail_on_start: int):
    starts = []

    @contextmanager
    def factory():
        starts.append(1)
        if len(starts) == fail_on_start:
            raise RuntimeError("browser failed to start")
        yield capture

    return factory, starts


def raising(domain, kind):
    raise RuntimeError("page broke")


def test_one_slot_wave_with_a_capture_error_starts_no_second_browser(folders):
    dev, locked = folders
    plan = make_plan()
    cand, cell = plan.initial("tail")[0]
    factory, starts = counting_factory(raising, fail_on_start=2)
    rc.run_wave([rc.Slot(cand, cell)], factory, dev, locked, workers=1, log=lambda _: None)
    assert len(starts) == 1
    assert json.loads(rc.record_path(dev, cand.domain).read_text())["status"] == "capture-error"


def test_browser_startup_failure_with_work_remaining_stops_the_wave(folders):
    dev, locked = folders
    plan = make_plan()
    slots = [rc.Slot(c, cell) for c, cell in plan.initial("tail")[:2]]
    factory, starts = counting_factory(raising, fail_on_start=2)
    with pytest.raises(RuntimeError, match="browser failed to start"):
        rc.run_wave(slots, factory, dev, locked, workers=1, log=lambda _: None)
    assert len(starts) == 2
