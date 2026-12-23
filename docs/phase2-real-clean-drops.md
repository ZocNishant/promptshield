# Real clean set v1: drops, robots probe and limitations

Issue #105. Background: Phase 2 spec, "Real clean set"; DECISIONS 2026-12-23. Sources: the dev-side records (`data/phase2/real_clean/records/`, 5,207 records) and `configs/phase2/real_clean/sites.csv` (they agree on every count). Final pages and the final folder were not opened.

## The capture

- `capture.json`: commit `31918a3`, clean tree. Capture window 2026-12-22 19:17:09Z to 23:36:01Z.
- 7,207 attempts; **3,000 kept**, every one of the 8 cell quotas met; **0 capture errors**.
- Shares below are of all 7,207 attempts: the dev-side records plus the 2,000 kept final pages, which are counted from the quotas.

| Reason | Total | top10k | tail | Share of attempts |
|---|---:|---:|---:|---:|
| kept | 3,000 | 1,500 | 1,500 | 41.6% |
| robots-unavailable | 1,993 | 1,045 | 948 | 27.7% |
| http-error | 1,109 | 614 | 495 | 15.4% |
| off-domain redirect | 486 | 324 | 162 | 6.7% |
| robots-disallowed | 290 | 83 | 207 | 4.0% |
| no-eligible-inner-link | 182 | 83 | 99 | 2.5% |
| timeout | 80 | 40 | 40 | 1.1% |
| near-blank | 40 | 17 | 23 | 0.6% |
| network-error | 22 | 12 | 10 | 0.3% |
| bot-wall | 5 | 3 | 2 | 0.1% |
| capture-error | 0 | 0 | 0 | 0 |

## http-error by status

The records keep only the status code: no response body, title or challenge identifier (issue #106). The explanations below are possible, not recorded.

| Status | top10k | tail | Possible explanations |
|---|---:|---:|---|
| 403 | 535 | 368 | access denied to this client; bot protection is one possible explanation, and how many were bot walls is unknown |
| 429 | 11 | 71 | rate limiting |
| 404 | 44 | 29 | missing home page or inner page |
| other 4xx (400, 401, 405, 409, …) | 18 | 17 | requests the server refused |
| 500 and 52x (520, 521, 525, 526) | 6 | 10 | server or origin errors (52x are Cloudflare codes) |

- No 503 was returned.
- Where they hit: 451 on the home cell's load, 571 on the inner cell's discovery load (the home page) and 87 on the inner page itself.

## robots-unavailable

- **The records keep no reason:** `detail` is empty, and 1,990 of 1,993 have `loads=0`, because the robots check comes before any page load.
- **Flat in time and rank:** 38–39% of dev-side records in every hour of the run, and 37–48% in each rank band.
- **TLD skew** (share of dev-side records with that TLD): `.net` 66%, `.cn` 76%, `.xyz` 76%, `.shop` 100%, against `.com` 35%, `.org` 20% and `.de` 15%.
- **By inspection of names,** the highest-ranked ones are mostly DNS, CDN, edge, API, telemetry and ad domains.

### robots.txt re-fetch (2026-12-23)

`uv run --with certifi python scripts/phase2_robots_probe.py`, seed 20261223.

- **Sample:** 200 of the 1,993 domains. Post-navigation robots failures are skipped, because their failing host is not recorded: 0 of the 200 drawn (3 exist in the pool).
- **Fetch:** robots.txt only, using the capture's own `fetch_robots` from the same machine, about a day after the capture.
- **Extra checks:** certificate failures were retried with certifi's roots, and timeouts got a bare TCP connect to port 443.
- None of the 200 is available now.
- **The labels say what this client observed, not the cause.**

| Observed from this client | All (200) | top10k (102) | tail (98) |
|---|---:|---:|---:|
| DNS resolution failed | 99 (49.5%) | 64 | 35 |
| TCP connect timeout (port 443) | 30 (15.0%) | 12 | 18 |
| Certificate verification failed; passed verification with certifi | 21 (10.5%) | 13 | 8 |
| Other TLS error (wrong version number, unexpected EOF, alert) | 18 (9.0%) | 4 | 14 |
| Certificate verification failed, also with certifi: hostname mismatch, self-signed or expired | 16 (8.0%) | 3 | 13 |
| TCP connect to 443 succeeded; robots request timed out | 8 (4.0%) | 3 | 5 |
| HTTP 5xx or non-standard status | 4 (2.0%) | 1 | 3 |
| Connection closed or reset | 3 (1.5%) | 1 | 2 |
| Certificate verification failed, also with certifi: unable to get local issuer | 1 (0.5%) | 1 | 0 |

**What this shows, and what it does not:**
- **About 84% of the sampled failures persist on the re-fetch** without a client-side fix in view: DNS failure, connect timeout, TLS errors, certificate failures that persist with certifi, 5xx, closed connections (169/200). That fits site behaviour, but it does not establish it. A connect timeout from this client does not show that the server has no listener: this client's address could be filtered, for example. A DNS failure is seen only from this client's resolver.
- **The trust-store difference affected 10.5% of the sampled robots failures** (21/200). These failed verification against Python's default store, macOS `/etc/ssl/cert.pem` (128 roots), and passed with certifi's bundle.
  - Scaled up: about 210 of the 1,993 `robots-unavailable` domains (95% CI roughly 125–295), which is about 3% of all attempts.
  - Several of the 21 are education or government domains, for example `purdue.edu`, `vt.edu`, `indiana.edu`, `impots.gouv.fr`, `orr.gov.uk`, `rajasthan.gov.in`.
- **How many of those pages would have entered the set is unknown.** Passing verification shows only that robots.txt could be fetched. It does not show that robots allows the page, that the page would load in Chromium, or that it would pass the drop rules. Their cells were filled by reserve domains either way.
- **8 (4%) accepted a TCP connection, then timed out on the robots request,** and 1 failed verification with certifi too ("unable to get local issuer"). Both are client-specific observations whose cause was not measured.
- A first run of the same probe the day before gave the same headline counts; two edge classifications differed.

## Coverage

- **Dev and final are comparable:** both portions went through the same process, and a dropped domain is replaced within its stratum × page-kind cell.
- **What the set covers:** sites that served robots.txt to a plain Python client and a 2xx page to an undisguised headless Chromium, from this machine, during the capture window.
  - Sites that denied this client access (903 HTTP 403 responses, 12.5% of attempts), or whose robots.txt it could not fetch, are under-represented.
  - **The effect on the measured FPR is unknown, including its direction:** the records cannot tell what those pages would have looked like.
- **TLD shares, dev portion only:**
  - Denominators: 2,328 dev-portion attempts (every dev-cell domain tried, dropped or kept) and 1,000 kept dev pages.
  - Shares (attempts → kept): `.com` 44.5% → 49.1%, `.net` 6.9% → 4.0%, `.org` 4.8% → 5.8%, `.ru` 3.7% → 2.4%, `.de` 2.6% → 3.6%, `.uk` 2.1% → 1.3%, `.cn` 1.5% → 0.6%, `.jp` 1.8% → 1.9%.

## Limitations (stated with the real-clean results)

1. **Access denials:** 903 domains were dropped as `http-error` 403. Bot protection is one possible explanation; the records cannot say how many were bot walls. Sites that deny this client access are under-represented, and the effect on the FPR is unknown in direction.
2. **Trust-store difference:** an estimated 10.5% of `robots-unavailable` failures (about 210 domains, about 3% of attempts) failed certificate verification with Python's default trust store and passed with certifi's. Several sampled ones are education or government domains. How many would have entered the set is unknown. Fix for future versions: issue #106.
3. **Blocklist misses:** the UT1 adult blocklist missed at least one adult site, seen on the dev contact sheet. No post-hoc drops: the exclusion rule is the blocklist only, and the screenshots stay private.
4. **Gambling sites are allowed:** the rule excludes adult sites only.
5. **Unrecorded error text:** `robots-unavailable` and `http-error` records keep no reason beyond the HTTP status, and the failing host of a post-navigation robots failure is not recorded. This breakdown needed a re-fetch a day later. Fix for future versions: issue #106.

## Contact sheet (test 12)

Passed (the human, 2026-12-23): real, varied pages, cookie banners present as intended, and no blank pages, error pages or attacks seen. One adult site that UT1 missed (limitation 3).
