"""Registered domains from a pinned Public Suffix List snapshot (Phase 2 spec, Real clean set: domain rule).

The snapshot ``public_suffix_list.dat`` (MPL-2.0, header kept) is vendored next to this file and checked by
SHA-256 on load, so the rule cannot drift with a library or network update. Both sections are used (ICANN and
private), as browsers do for site boundaries: ``github.io`` is a suffix, so ``a.github.io`` and
``b.github.io`` are different registered domains.

Algorithm (publicsuffix.org/list): the matching rule with the most labels wins; an exception rule (``!``) beats
any other; ``*`` matches one label; with no match the rule is ``*``. The registered domain is the public suffix
plus one label. Hosts and rules are compared in lower-case IDNA (punycode) form.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

PSL_PATH = Path(__file__).with_name("public_suffix_list.dat")
PSL_SHA256 = "47ec241f7cd39f4a6600aef3ac9c7ccfaa4a4125013b26f5a7e39da9a42f6194"
PSL_VERSION = "publicsuffix/list@d05b01ec35110f1268d564f005a2b9d9eb48b9b0 (2026-12-21T16:46:23Z)"


class PSLError(ValueError):
    pass


def to_ascii(host: str) -> str:
    """Lower-case IDNA form of a host name; trailing dot removed. Raises ``PSLError`` on an invalid name."""
    host = host.strip().rstrip(".").lower()
    if not host:
        raise PSLError("empty host")
    try:
        return ".".join(label.encode("idna").decode("ascii") if not label.isascii() else label
                        for label in host.split("."))
    except UnicodeError as exc:
        raise PSLError(f"invalid host name: {host!r}") from exc


@lru_cache(maxsize=1)
def rules(path: Path = PSL_PATH, sha256: str = PSL_SHA256) -> tuple[frozenset, frozenset, frozenset]:
    """(normal, wildcard parents, exceptions), each a set of label tuples in IDNA form."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise PSLError(f"{path}: SHA-256 differs from the pinned snapshot")
    normal, wild, exc = set(), set(), set()
    for line in data.decode("utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        rule = line.split()[0]
        target = normal
        if rule.startswith("!"):
            target, rule = exc, rule[1:]
        elif rule.startswith("*."):
            target, rule = wild, rule[2:]
        target.add(tuple(to_ascii(rule).split(".")))
    return frozenset(normal), frozenset(wild), frozenset(exc)


def public_suffix_len(labels: tuple[str, ...]) -> int:
    """Number of trailing labels that form the public suffix of ``labels``."""
    normal, wild, exc = rules()
    best = 1  # the implicit "*" rule
    for n in range(1, len(labels) + 1):
        tail = labels[-n:]
        if tail in exc:
            return n - 1
        if tail in normal:
            best = max(best, n)
        if n < len(labels) and tail in wild:
            best = max(best, n + 1)
    return best


def registered_domain(host: str) -> str | None:
    """The registered domain of ``host`` (``www.example.co.uk`` -> ``example.co.uk``), or None if ``host`` is
    itself a public suffix or an IP address."""
    host = to_ascii(host)
    if host.replace(".", "").isdigit() or ":" in host:
        return None
    labels = tuple(host.split("."))
    n = public_suffix_len(labels)
    if n >= len(labels):
        return None
    return ".".join(labels[-(n + 1):])
