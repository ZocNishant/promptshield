"""Phase 2 real clean set: re-fetch robots.txt for a seeded sample of ``robots-unavailable`` domains (issue #105).

Diagnostic and read-only. It fetches robots.txt only (no page, no browser) with the capture's own ``fetch_robots``,
same user agent and timeout, and logs each status and exception type and message. The capture records no reason
for this drop. Extra checks:
- a certificate failure is retried once with certifi's root bundle;
- a timeout gets a bare TCP connect to port 443.
Labels name what this client observed, not the cause (a connect timeout from here does not show that the server has
no listener; passing verification with certifi does not show that the page would have loaded or been kept).

Only records whose robots failure was at the start host are probed (``loads == 0``). For a drop after a navigation,
the failing host is not recorded (the guard checks a hop's robots before it is added to ``redirect_hosts``), so
those records are skipped after sampling and counted.

Reads only the dev-side records (``--dev-out``), never the final folder; every probed domain is a dropped domain
already listed in ``sites.csv``. Results: docs/phase2-real-clean-drops.md.

Usage (certifi is not in the default dependency groups, so it is supplied here; checked before any request):
    uv run --with certifi python scripts/phase2_robots_probe.py --out <csv> [--dev-out data/phase2/real_clean] \\
        [--n 200] [--seed 20261223]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import socket
import ssl
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from promptshield.phase2 import robots

REAL_RESPONSE = robots.RobotsResponse


def recording_response(status, body="", error="", **kwargs):
    """The object ``fetch_robots`` builds, plus the type of the exception being handled when it is built."""
    resp = REAL_RESPONSE(status, body, error, **kwargs)
    exc = sys.exc_info()[1]
    reason = getattr(exc, "reason", None)
    object.__setattr__(resp, "exc_type", type(exc).__name__ if exc else "")
    object.__setattr__(resp, "reason_type", type(reason).__name__ if reason is not None else "")
    return resp


def certifi_retry(host: str) -> str:
    import certifi

    ctx = ssl.create_default_context(cafile=certifi.where())
    ctx.set_alpn_protocols(["http/1.1"])
    req = urllib.request.Request(f"https://{host}/robots.txt", headers={"User-Agent": robots.USER_AGENT})
    try:
        with urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx)).open(
                req, timeout=robots.TIMEOUT_S) as resp:
            return f"ok {resp.status}"
    except Exception as exc:  # noqa: BLE001 - a diagnostic: every outcome is data
        return f"{type(exc).__name__}: {str(exc)[:150]}"


def tcp_443(host: str) -> str:
    try:
        with socket.create_connection((host, 443), timeout=robots.TIMEOUT_S):
            return "tcp-ok"
    except TimeoutError:
        return "tcp-timeout"
    except OSError as exc:
        return f"tcp-{type(exc).__name__}"


def classify(row: dict) -> str:
    """What this client observed (never a cause)."""
    e, status = row["error"], row["status"]
    if row["available_now"] == "True":
        return f"robots available now ({status})"
    if status:
        return "HTTP 5xx or non-standard status"
    if "CERTIFICATE_VERIFY_FAILED" in e:
        r = row["certifi_retry"]
        if r.startswith("ok") or "HTTP Error 4" in r:
            return "certificate verification failed; passed verification with certifi"
        if "unable to get local issuer" in e and "unable to get local issuer" in r:
            return "certificate verification failed, also with certifi: unable to get local issuer"
        return "certificate verification failed, also with certifi: hostname mismatch, self-signed or expired"
    if row["reason_type"].startswith("SSL") or "[SSL:" in e:
        return "other TLS error (wrong version number, unexpected EOF, alert)"
    if row["reason_type"] == "gaierror":
        return "DNS resolution failed from this client"
    if "TimeoutError" in (row["exc_type"], row["reason_type"]):
        if row["tcp_443"] == "tcp-ok":
            return "TCP accepted then stalled (timeout)"
        return "TCP connect timeout from this client (port 443)"
    return "connection closed or reset"


def probe(rec: dict) -> dict:
    host = rec["domain"]  # loads == 0 only (see the module doc): the start host's robots failed
    resp = robots.fetch_robots(host, context=ssl.create_default_context())
    row = {"domain": rec["domain"], "stratum": rec["stratum"], "rank": rec["rank"], "host": host,
           "status": "" if resp.status is None else resp.status, "exc_type": resp.exc_type,
           "reason_type": resp.reason_type, "error": resp.error[:300].replace("\n", " "),
           "available_now": str(robots.interpret(resp) is not None), "certifi_retry": "", "tcp_443": ""}
    if "CERTIFICATE_VERIFY_FAILED" in resp.error:
        row["certifi_retry"] = certifi_retry(host)
    if resp.exception_type == "TimeoutError":
        row["tcp_443"] = tcp_443(host)
    row["class"] = classify(row)
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dev-out", type=Path, default=Path("data/phase2/real_clean"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args(argv)
    if any("final" in part.lower() for part in args.dev_out.resolve().parts):
        raise SystemExit("this reads dev-side records only")
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    try:
        import certifi  # noqa: F401 - checked before any network request
    except ImportError:
        raise SystemExit("certifi is required: uv run --with certifi python scripts/phase2_robots_probe.py ...")
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((args.dev_out / "records").glob("*.json"))]
    pool_ = sorted((r for r in recs if r["status"] == "robots-unavailable"), key=lambda r: r["domain"])
    drawn = random.Random(args.seed).sample(pool_, min(args.n, len(pool_)))
    sample = [r for r in drawn if r["loads"] == 0]  # the failing host is known only at the start host
    print(f"skipped {len(drawn) - len(sample)} drawn records with a post-navigation robots failure "
          f"({sum(r['loads'] > 0 for r in pool_)} such records in the pool)")
    robots.RobotsResponse = recording_response  # fetch_robots looks the name up at call time
    try:
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(probe, sample))
    finally:
        robots.RobotsResponse = REAL_RESPONSE
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} probed of {len(pool_)} robots-unavailable (seed {args.seed}) -> {args.out}")
    for stratum in ("all", "top10k", "tail"):
        sel = [r for r in rows if stratum == "all" or r["stratum"] == stratum]
        print(f"\n{stratum} (n={len(sel)})")
        for cls, k in Counter(r["class"] for r in sel).most_common():
            print(f"  {k:4d}  {k / len(sel):5.1%}  {cls}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
