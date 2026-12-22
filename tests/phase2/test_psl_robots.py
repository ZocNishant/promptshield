"""Phase 2 issue 3: registered domains (pinned PSL) and robots.txt (RFC 9309)."""

import http.client

import pytest

from promptshield.phase2 import psl, robots
from promptshield.phase2.robots import Robots, RobotsResponse, interpret


@pytest.mark.parametrize(("host", "reg"), [
    ("example.com", "example.com"),
    ("www.example.com", "example.com"),
    ("shop.example.com", "example.com"),
    ("www.example.co.uk", "example.co.uk"),
    ("other.co.uk", "other.co.uk"),
    ("co.uk", None),
    ("a.github.io", "a.github.io"),  # private section: github.io is a suffix
    ("github.io", None),
    ("x.y.city.kawasaki.jp", "city.kawasaki.jp"),  # exception rule !city.kawasaki.jp under *.kawasaki.jp
    ("foo.bar.kawasaki.jp", "foo.bar.kawasaki.jp"),  # wildcard *.kawasaki.jp
    ("WWW.Example.COM.", "example.com"),
    ("bücher.de", "xn--bcher-kva.de"),
    ("127.0.0.1", None),
])
def test_registered_domain(host, reg):
    assert psl.registered_domain(host) == reg


def test_psl_snapshot_is_hash_pinned(tmp_path):
    bad = tmp_path / "psl.dat"
    bad.write_text("com\n")
    with pytest.raises(psl.PSLError, match="SHA-256"):
        psl.rules.__wrapped__(bad)


ROBOTS = """
User-agent: somebot
Disallow: /

User-agent: *
User-agent: otherbot
Disallow: /private
Allow: /private/open
Disallow: /*.pdf$
Disallow: /search?
Allow: /p
Disallow: /page

User-agent: *
Disallow: /tmp/
"""


@pytest.mark.parametrize(("path", "ok"), [
    ("/", True),
    ("/private", False),
    ("/private/x", False),
    ("/private/open/x", True),  # longer allow wins
    ("/doc.pdf", False),
    ("/doc.pdf?x=1", True),  # $ anchors the end
    ("/search?q=1", False),
    ("/search", True),
    ("/page", False),  # /page (5) beats /p (2)
    ("/tmp/a", False),  # both * groups merged
    ("/robots.txt", True),
    ("https://example.com/private/open?x", True),
])
def test_robots_longest_match_star_group_only(path, ok):
    assert Robots.parse(ROBOTS).allowed(path) is ok


def test_robots_tie_allow_wins_and_percent_encoding():
    r = Robots.parse("User-agent: *\nDisallow: /a\nAllow: /a\nDisallow: /%7Euser\n")
    assert r.allowed("/a")
    assert not r.allowed("/~user/x")


def test_robots_fetch_outcomes():
    assert interpret(RobotsResponse(404)).allowed("/anything")
    assert interpret(RobotsResponse(301, error="too many redirects")).allowed("/x")
    assert interpret(RobotsResponse(503)) is None
    assert interpret(RobotsResponse(None, error="timeout")) is None
    assert not interpret(RobotsResponse(200, "User-agent: *\nDisallow: /\n")).allowed("/x")


@pytest.mark.parametrize("exc", [http.client.BadStatusLine("garbage"), http.client.IncompleteRead(b"User-agent"),
                                 http.client.LineTooLong("header line")])
def test_robots_fetch_protocol_errors_are_unavailable_not_raised(monkeypatch, exc):
    """Issue #101: a server's broken HTTP is site input; it makes robots unavailable and never stops the run."""
    class Opener:
        def open(self, *args, **kwargs):
            raise exc

    monkeypatch.setattr(robots.urllib.request, "build_opener", lambda *handlers: Opener())
    resp = robots.fetch_robots("example.com")
    assert resp.status is None and resp.error.startswith("network") and interpret(resp) is None
