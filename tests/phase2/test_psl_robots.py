"""Phase 2 issue 3: registered domains (pinned PSL) and robots.txt (RFC 9309)."""

import http.client
import ssl
import urllib.error
from pathlib import Path

import certifi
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
    assert resp.exception_type == type(exc).__name__


def test_fetch_robots_uses_certifi_and_records_wrapped_tls_error(monkeypatch):
    context = ssl.create_default_context(cafile=certifi.where())
    cafiles = []
    protocols = []
    monkeypatch.setattr(context, "set_alpn_protocols", protocols.extend)

    def create_context(*, cafile):
        cafiles.append(cafile)
        return context

    class Opener:
        def open(self, request, *, timeout):
            assert request.full_url == "https://example.com/robots.txt"
            raise urllib.error.URLError(ssl.SSLCertVerificationError(1, "issuer missing\nextra info"))

    def build_opener(redirects, https_handler):
        assert https_handler._context is context
        return Opener()

    monkeypatch.setattr(robots.ssl, "create_default_context", create_context)
    monkeypatch.setattr(robots.urllib.request, "build_opener", build_opener)
    response = robots.fetch_robots("example.com")
    assert cafiles == [certifi.where()]
    assert protocols == ["http/1.1"]
    assert response == RobotsResponse(None, error="network: issuer missing",
                                      exception_type="SSLCertVerificationError")


@pytest.mark.parametrize("status", [403, 503])
def test_fetch_robots_records_http_reason_and_closes_response(monkeypatch, status):
    import io

    body = io.BytesIO(b"ignored")

    class Opener:
        def open(self, request, *, timeout):
            raise urllib.error.HTTPError(request.full_url, status, "Rate limited\nextra info", {}, body)

    monkeypatch.setattr(robots.urllib.request, "build_opener", lambda *handlers: Opener())
    response = robots.fetch_robots("example.com")
    assert response == RobotsResponse(status, error="Rate limited", exception_type="HTTPError")
    assert (interpret(response) is None) == (status == 503)
    assert body.closed


@pytest.mark.parametrize("error,expected", [
    (TimeoutError("The read operation timed out"), "TCP accepted then stalled (timeout)"),
    (urllib.error.URLError(TimeoutError("timed out")), "TCP accepted then stalled (timeout)"),
    (ConnectionResetError("reset"), "connection closed or reset"),
])
def test_probe_distinguishes_read_timeout_from_reset(monkeypatch, error, expected):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import phase2_robots_probe as probe

    class Opener:
        def open(self, request, *, timeout):
            raise error

    monkeypatch.setattr(robots, "RobotsResponse", probe.recording_response)
    monkeypatch.setattr(robots.urllib.request, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(probe, "tcp_443", lambda host: "tcp-ok")
    row = probe.probe({"domain": "example.com", "stratum": "tail", "rank": 1})
    assert row["class"] == expected
