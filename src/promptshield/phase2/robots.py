"""robots.txt per RFC 9309, for the real clean capture (Phase 2 spec, Real clean set: robots before every
navigation).

Not ``urllib.robotparser``: it takes the first matching rule, not the longest, and has no ``*`` or ``$``.

- The crawler has no product token of its own, so only the ``*`` group applies (all ``*`` groups merged).
- The longest matching path pattern wins; on a tie, ``allow`` wins. No matching rule means allowed.
  ``/robots.txt`` is always allowed.
- Patterns and paths are compared after percent-encoding normalisation (RFC 3986: unreserved characters
  decoded, hex upper case); ``*`` matches any run of characters and a final ``$`` anchors the end.
- Fetch outcome (RFC 9309 2.3.1): 2xx parsed (first 500 KiB); 4xx, or too many redirects, means everything is
  allowed; 5xx, a timeout or a network error means unavailable (the capture drops the domain).
"""

from __future__ import annotations

import http.client
import re
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import certifi

MAX_BYTES = 500 * 1024
MAX_REDIRECTS = 5
TIMEOUT_S = 10.0
# Generic, no project or person named (the spec: "a generic user agent").
USER_AGENT = "Mozilla/5.0 (compatible; research-crawler/1.0)"

_UNRESERVED = re.compile(r"%([0-9A-Fa-f]{2})")


def _normalise(text: str) -> str:
    def fix(m: re.Match) -> str:
        ch = chr(int(m.group(1), 16))
        if ch.isascii() and (ch.isalnum() or ch in "-._~"):
            return ch
        return "%" + m.group(1).upper()
    out = []
    for ch in text:
        out.append(ch if ch.isascii() else "".join(f"%{b:02X}" for b in ch.encode("utf-8")))
    return _UNRESERVED.sub(fix, "".join(out))


@dataclass(frozen=True)
class Rule:
    allow: bool
    pattern: str

    def regex(self) -> re.Pattern:
        p = _normalise(self.pattern)
        anchored = p.endswith("$")
        if anchored:
            p = p[:-1]
        body = ".*".join(re.escape(part) for part in p.split("*"))
        return re.compile(body + ("$" if anchored else ""), re.DOTALL)


@dataclass
class Robots:
    """Parsed rules of the ``*`` group(s). ``Robots.allow_all()`` for a 4xx."""
    rules: list[Rule] = field(default_factory=list)

    @classmethod
    def allow_all(cls) -> Robots:
        return cls([])

    @classmethod
    def parse(cls, text: str) -> Robots:
        rules: list[Rule] = []
        agents: list[str] = []
        in_rules = False  # a group's user-agent lines end at its first rule line
        for raw in text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            key, value = (s.strip() for s in line.split(":", 1))
            key = key.lower()
            if key == "user-agent":
                if in_rules:
                    agents, in_rules = [], False
                agents.append(value.lower())
            elif key in ("allow", "disallow"):
                in_rules = True
                if "*" in agents and value:
                    rules.append(Rule(key == "allow", value))
        return cls(rules)

    def allowed(self, url_or_path: str) -> bool:
        parts = urlsplit(url_or_path)
        path = parts.path or "/"
        if parts.query:
            path += "?" + parts.query
        if path == "/robots.txt":
            return True
        target = _normalise(path)
        best: tuple[int, bool] | None = None
        for rule in self.rules:
            if rule.regex().match(target):
                key = (len(_normalise(rule.pattern)), rule.allow)
                if best is None or key > best:
                    best = key
        return True if best is None else best[1]


@dataclass(frozen=True)
class RobotsResponse:
    """The HTTP status and body, plus a bounded diagnostic when the fetch fails."""
    status: int | None
    body: str = ""
    error: str = ""
    exception_type: str = ""


def interpret(resp: RobotsResponse) -> Robots | None:
    """Rules for a fetch outcome; None means unavailable (5xx, timeout, network error)."""
    if resp.status is None or resp.status >= 500:
        return None
    if 200 <= resp.status < 300:
        return Robots.parse(resp.body)
    return Robots.allow_all()  # 4xx, or 3xx left after too many redirects


class _Redirects(urllib.request.HTTPRedirectHandler):
    max_redirections = MAX_REDIRECTS


def fetch_robots(host: str, timeout: float = TIMEOUT_S, *, context: ssl.SSLContext | None = None) -> RobotsResponse:
    """GET robots.txt with the generic user agent and certifi's CA bundle by default."""
    req = urllib.request.Request(f"https://{host}/robots.txt", headers={"User-Agent": USER_AGENT})
    if context is None:
        context = ssl.create_default_context(cafile=certifi.where())
    context.set_alpn_protocols(["http/1.1"])
    opener = urllib.request.build_opener(_Redirects(), urllib.request.HTTPSHandler(context=context))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return RobotsResponse(resp.status, resp.read(MAX_BYTES).decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        with exc:
            lines = str(exc.reason).strip().splitlines()
            return RobotsResponse(exc.code, error=lines[0][:300] if lines else "",
                                  exception_type=type(exc).__name__)
    except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as exc:
        # HTTPException (bad status line, over-long header, truncated body) is not an OSError (issue #101)
        reason = exc.reason if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, Exception) else exc
        lines = str(reason).strip().splitlines()
        kind = "timeout" if isinstance(reason, TimeoutError) else "network"
        return RobotsResponse(None, error=f"{kind}: {lines[0][:300]}" if lines else kind,
                              exception_type=type(reason).__name__)
