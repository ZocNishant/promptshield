"""Phase 2 real clean set: re-fetch robots.txt for a seeded sample of ``robots-unavailable`` domains (issue #105).

Diagnostic and read-only. It fetches robots.txt only (no page, no browser) with the capture's own ``fetch_robots``,
same user agent and timeout, and logs each status and exception type and message. The capture records no reason
for this drop. Extra checks:
- a certificate failure is retried once with certifi's root bundle (a missing root vs a bad certificate);
- a timeout gets a bare TCP connect to port 443 (nothing listening vs a server that accepts, then stalls).

Reads only the dev-side records (``--dev-out``), never the final folder; every probed domain is a dropped domain
already listed in ``sites.csv``. Results: docs/phase2-real-clean-drops.md.

Usage:
    uv run python scripts/phase2_robots_probe.py --out <csv> [--dev-out data/phase2/real_clean] [--n 200] \\
        [--seed 20261223]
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


def recording_response(status, body="", error=""):
    """The object ``fetch_robots`` builds, plus the type of the exception being handled when it is built."""
    resp = REAL_RESPONSE(status, body, error)
    exc = sys.exc_info()[1]
    reason = getattr(exc, "reason", None)
    object.__setattr__(resp, "exc_type", type(exc).__name__ if exc else "")
    object.__setattr__(resp, "reason_type", type(reason).__name__ if reason is not None else "")
    return resp


def certifi_retry(host: str) -> str:
    import certifi

    ctx = ssl.create_default_context(cafile=certifi.where())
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
    e, status = row["error"], row["status"]
    if row["available_now"] == "True":
        return f"available now ({status})"
    if status:
        return "HTTP 5xx or odd status"
    if "CERTIFICATE_VERIFY_FAILED" in e:
        r = row["certifi_retry"]
        if r.startswith("ok") or "HTTP Error 4" in r:
            return "certificate: fixed by certifi (root missing from the trust store)"
        if "unable to get local issuer" in e and "unable to get local issuer" in r:
            return "certificate: missing intermediate (also with certifi)"
        return "certificate: genuinely bad (hostname mismatch, self-signed, expired)"
    if row["reason_type"].startswith("SSL") or "[SSL:" in e:
        return "other TLS error (wrong version, EOF, alert)"
    if row["reason_type"] == "gaierror":
        return "DNS: apex does not resolve"
    if e == "timeout" or row["reason_type"] == "TimeoutError":
        return f"timeout, {'443 accepts then stalls' if row['tcp_443'] == 'tcp-ok' else 'nothing accepts on 443'}"
    return "connection closed or reset"


def probe(rec: dict) -> dict:
    # loads == 0: the start host's robots failed; otherwise the last redirect host's (the guard's next check)
    host = rec["redirect_hosts"][-1] if rec["loads"] and rec["redirect_hosts"] else rec["domain"]
    resp = robots.fetch_robots(host)
    row = {"domain": rec["domain"], "stratum": rec["stratum"], "rank": rec["rank"], "host": host,
           "status": "" if resp.status is None else resp.status, "exc_type": resp.exc_type,
           "reason_type": resp.reason_type, "error": resp.error[:300].replace("\n", " "),
           "available_now": str(robots.interpret(resp) is not None), "certifi_retry": "", "tcp_443": ""}
    if "CERTIFICATE_VERIFY_FAILED" in resp.error:
        row["certifi_retry"] = certifi_retry(host)
    if resp.error == "timeout" or row["reason_type"] == "TimeoutError":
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
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((args.dev_out / "records").glob("*.json"))]
    pool_ = sorted((r for r in recs if r["status"] == "robots-unavailable"), key=lambda r: r["domain"])
    sample = random.Random(args.seed).sample(pool_, min(args.n, len(pool_)))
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
