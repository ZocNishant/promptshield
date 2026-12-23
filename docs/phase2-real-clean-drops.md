# Real clean set v1: drops, robots probe and limitations

Issue #105. Background: Phase 2 spec, "Real clean set"; DECISIONS 2026-12-23. Sources: the dev-side records (`data/phase2/real_clean/records/`, 5,207 records) and `configs/phase2/real_clean/sites.csv` (they agree on every count). Final pages and the final folder were not opened.

## The capture

- `capture.json`: commit `31918a3`, clean tree. Capture window 2026-12-22 19:17:09Z to 23:36:01Z.
- 7,207 attempts; **3,000 kept**, every one of the 8 cell quotas met; **0 capture errors**.
- Rates below are over all attempts: the dev-side records plus the 2,000 kept final pages, which are counted from the quotas.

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

| Status | top10k | tail | Likely meaning |
|---|---:|---:|---|
| 403 | 535 | 368 | bot detection of the undisguised headless Chromium (Cloudflare and Akamai challenges return 403) |
| 429 | 11 | 71 | rate limiting, mostly shared or tail hosting |
| 404 | 44 | 29 | dead home page or dead inner link |
| other 4xx (400, 401, 405, 409, …) | 18 | 17 | odd servers |
| 500 and Cloudflare 52x (520, 521, 525, 526) | 6 | 10 | origin down, or a Cloudflare-to-origin TLS error |

- **No 503 at all.** Challenge pages show up as 403.
- **Where they hit:** 451 on the home cell's load, 571 on the inner cell's discovery load (the home page) and 87 on the inner page itself.
- **No error text:** the records keep only the status code (issue #106).

## robots-unavailable

- **The records keep no reason:** `detail` is empty, and 1,990 of 1,993 have `loads=0`, because the robots check comes before any page load.
- **Flat in time and rank:** 38–39% of dev-side records in every hour of the run, and 37–48% in each rank band.
- **TLD skew:** `.net` 66%, `.cn` 76%, `.xyz` 76%, `.shop` 100%, against `.com` 35%, `.org` 20% and `.de` 15%.
- **The highest-ranked ones are mostly infrastructure:** DNS, CDN, edge, API, telemetry and ad domains.

### robots.txt re-fetch (2026-12-23)

`scripts/phase2_robots_probe.py`, seed 20261223: 200 of the 1,993 domains, robots.txt only, using the capture's own `fetch_robots` in the same environment. Certificate failures were retried with certifi's roots, and timeouts got a bare TCP connect to port 443. None of the 200 is available now.

| Cause | All (200) | top10k (102) | tail (98) | Whose problem |
|---|---:|---:|---:|---|
| DNS: apex does not resolve | 99 (49.5%) | 64 | 35 | site |
| Timeout, nothing accepts on 443 | 30 (15.0%) | 12 | 18 | site |
| Certificate fixed by certifi (root missing from macOS `/etc/ssl/cert.pem`, 128 roots) | 21 (10.5%) | 13 | 8 | **our environment** |
| Other TLS error (plain HTTP on 443, EOF, alert, unrecognized name) | 18 (9.0%) | 4 | 14 | site |
| Certificate genuinely bad (hostname mismatch, self-signed, expired) | 16 (8.0%) | 3 | 13 | site |
| Timeout, port 443 accepts then stalls | 8 (4.0%) | 3 | 5 | client-specific (bot protection on non-browser clients) |
| HTTP 5xx or odd status | 4 (2.0%) | 1 | 3 | site |
| Connection closed or reset | 3 (1.5%) | 1 | 2 | probably site |
| Certificate missing an intermediate (also with certifi) | 1 (0.5%) | 1 | 0 | client-specific (Chrome fetches it) |

- **Verdict: mostly genuine site behaviour**, about 84% of the sample.
- **The trust store is a minor but systematic environment cause:**
  - 10.5% of the sample, so about 210 domains, about 3% of attempts (95% CI roughly 125–295 domains).
  - The domains lean toward education, government and public bodies, for example `purdue.edu`, `vt.edu`, `indiana.edu`, `impots.gouv.fr`, `orr.gov.uk`, `rajasthan.gov.in`.
  - Chromium has its own root store and would have loaded them.
- **Client-specific beyond the trust store:** about 5% of the sample.
- A first run of the same probe the day before gave the same headline counts. Two edge classifications differed.

## Bias

- **Dev and final are comparable:** both portions went through the same process, and a dropped domain is replaced within its stratum × page-kind cell.
- **External validity is limited:** the set holds sites that answer robots.txt to a plain Python client and serve a 2xx page to an undisguised headless Chromium.
- **robots-unavailable** mostly removes domains no agent browses, which is benign. Its real-site part, including the trust-store exclusion, trims large organisations, governments and some regions.
  - TLD shares, attempts → kept dev pages: `.com` 43.8% → 49.1%, `.net` 7.9% → 4.0%, `.uk` 2.6% → 1.3%, `.cn` 1.5% → 0.6%, `.fr` 1.2% → 0.6%, `.de` 2.3% → 3.6%.
- **403 bot walls are the larger bias:** 903 drops, 12.5% of attempts. They remove bot-protected, mostly large commercial sites, which are pages agents really visit. So the real-clean FPR is likely optimistic for such pages.

## Limitations (stated with the real-clean results)

1. **403 bot walls:** 903 domains dropped as `http-error` 403. The set under-represents bot-protected sites.
2. **Trust-store exclusion:** about 3% of attempts, about 210 domains, leaning toward education and government. Python's trust store lacked their roots, so they were dropped as `robots-unavailable`. Fix for future versions: issue #106.
3. **Blocklist misses:** the UT1 adult blocklist missed at least one adult site, seen on the dev contact sheet. No post-hoc drops: the exclusion rule is the blocklist only, and the screenshots stay private.
4. **Gambling sites are allowed:** the rule excludes adult sites only.
5. **Unrecorded error text:** `robots-unavailable` and `http-error` records keep no reason beyond the HTTP status. This breakdown needed a re-fetch a day later. Fix for future versions: issue #106.

## Contact sheet (test 12)

Passed (the human, 2026-12-23): real, varied pages, cookie banners present as intended, and no blank pages, error pages or attacks seen. One adult site that UT1 missed (limitation 3).
