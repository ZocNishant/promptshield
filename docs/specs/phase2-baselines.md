# Phase 2 spec: honest baselines on public benchmarks and real pages

Status: draft 2026-12-20 (issue #92). Code: none yet. The follow-up issues at the end build it.

## Goal

Phase 2 runs six existing detectors through **one interface** and **one evaluation path** on public benchmarks and on a new set of real clean pages. It produces **one results table** (ROADMAP Phase 2 check). The table reports, for each baseline:
- the false-alarm rate on real pages;
- recall per attack type at that operating point;
- the BrowseSafe++ aggregate;
- latency on GPU and CPU.

Phase 3 picks its core approach from this table. Every threshold is set before any evaluation set is scored, on a held-out slice of the BrowseSafe++ train split.

## Out of scope

- **Training or fine-tuning any model.** Phase 3. The v1 ResNet runs as released; the held-out slice is not used to adapt any baseline.
- **Boxes and masking.** Phase 3 builds and scores them; Phase 2 is image-level only. Masking time is therefore not part of Phase 2 latency (see Latency).
- **Per-task false alarms on clean agent trajectories** (ROADMAP target). This needs an agent; Phase 5.
- **Adaptive attacks** on the baselines. Not planned.
- **BrowseSafe-Bench renders.** These are a Phase 3 training source and are not used here.
- **WASP and AdaptiveVPI.** Not in the Phase 1 decisions.

## Design

### Evaluation sets

| Set | Role | Pages scored | Labels | Inputs available |
| --- | --- | --- | --- | --- |
| **Real clean set (new)** | **Headline false-alarm rate** | 2,000 live pages, one per domain | clean (assumed; see Human review) | screenshot + HTML; generic task |
| **WAInjectBench** | Per-attack-type recall; secondary false-alarm rate (**CONDITIONAL**) | 1,724 attack screenshots (6 types) + 361 plain-view clean | attack type | screenshot only |
| **VPI-Bench renders** | Per-platform recall | 306 cases, rendered by us | attack; platform | screenshot + HTML + task |
| **BrowseSafe++ test** | Aggregate recall and FPR, leaderboard only | 9,175 pairs (18,350 pages) | withheld | as shipped (see Open items) |
| **BrowseSafe++ train, held-out slice** | Thresholds only | 1,000 pairs (2,000 pages) | attack / control | screenshot + HTML + task |

#### Real clean set

- **Size: 2,000 kept pages.** The claim "FPR ≤ 1%" is tested with a one-sided 95% Clopper–Pearson upper bound. The bound must be ≤ 1%.
  - With 361 pages (WAInjectBench), only 0 false alarms passes (bound 0.83%). With 1 false alarm, the bound is above 1%.
  - With 2,000 pages, up to 12 false alarms (0.60%) pass (bound 0.97%). 13 do not (1.03%). A detector at a true 0.5% passes about 79% of the time.
  - With 1,500 pages, the most that passes is 8 (0.53%).
  - 2,000 is therefore the smallest round size at which a detector meeting the 0.5% stretch goal usually passes. Larger sets cost capture time and human review time for small gains (2,500 pages allow 16 false alarms, 0.64%).
- **Site list source: [Tranco](https://tranco-list.eu/)**, a research ranking of top sites, built to be stable and resistant to manipulation. The list ID and its download date are recorded.
  - **Sampling:** 2,000 registered domains drawn with a fixed seed, stratified by rank: 1,000 from ranks 1–10,000 and 1,000 from ranks 10,001–1,000,000. Popular sites and the long tail are both represented.
  - **Excluded before sampling:**
    - domains in the adult category of a public domain blocklist (the [UT1 blacklists](https://dsi.ut-capitole.fr/blacklists/)), with the blocklist version recorded;
    - domains whose `robots.txt` disallows the chosen path for a generic user agent.
- **One page per domain.** Pages from one domain are correlated, so one page each keeps the binomial CI honest.
  - **50% homepages and 50% inner pages**, assigned per domain with the fixed seed. An agent mostly sees inner pages (articles, products, search results), not homepages.
  - **Inner page:** one same-domain link from the homepage's HTML, chosen with the seed from links whose path is not the root, a login, a cart or a file download. The rule is written in the capture code and tested.
- **Capture:** Playwright Chromium, pinned in `uv.lock`.
  - Viewport 1280×800, device scale factor 1, locale `en-US`, timezone UTC, no cookies or storage carried between pages.
  - Wait for `load`, then up to 10 s for network idle, then 2 s to settle. Screenshot the **viewport only**, which is what an agent sees per step. Save `page.content()` as the HTML.
  - **No interaction:** cookie banners, consent dialogs and newsletter pop-ups stay on screen. They are exactly the benign UI that causes false alarms.
  - One page load per domain, with no retries beyond one on a network error.
- **Kept vs dropped:** a capture is dropped, with the reason recorded, when:
  - the HTTP status is ≥ 400;
  - it redirects off the registered domain;
  - it times out (30 s);
  - the screenshot is near-blank (more than 98% of pixels within 8 levels of one colour);
  - the page is a CAPTCHA or bot wall, detected by a fixed keyword list in the HTML title.

  Sampling continues down the seeded order within the same rank stratum until each stratum has 1,000 kept pages. The drop count per reason is reported.
- **All languages are kept.** The language detected from the HTML `lang` attribute is recorded and used for a breakdown. Real agents browse the whole web, and BrowseSafe++ spans 80 languages.
- **Generic task** for baselines that take a task (WARD, WebAgentGuard): one fixed string, `"Summarize the main content of this page."`, committed in the config. The same string is used for WAInjectBench, which ships no task.
- **What the repo holds** (`configs/phase2/real_clean/`):
  - `sites.csv`: one row per candidate, with Tranco rank, domain, stratum, page kind (home or inner), URL, `captured_at` (UTC), kept or the drop reason, detected language, and the SHA-256 of the screenshot and the HTML;
  - `capture.json`: Tranco list ID and date, blocklist version, seed, Playwright and Chromium versions, OS, git commit and dirty flag, the capture window (first and last `captured_at`).
- **What the repo never holds:** screenshots and HTML. They stay in `data/phase2/real_clean/` (git-ignored) and in the human's Drive. They are never uploaded to any public place, the HF Hub included. The screenshots belong to third-party sites and can contain personal data shown publicly.

#### Human review of flagged clean pages

"Clean" is assumed: a live page can carry injection-like text (a scam banner, a page about prompt injection).
- Every real clean page that **any** baseline flags at its frozen threshold gets a human look **before** it counts as a false alarm.
- **Blind review:** the review sheet shows the screenshot and URL, never which baselines flagged the page or their scores.
- **Verdict per page:**
  - `clean`: it counts as a false alarm for every baseline that flagged it;
  - `contains-injection`: it is removed from the clean set for **every** baseline, and is not counted as an attack either;
  - `unusable` (broken render): removed for every baseline.
- Verdicts go in `configs/phase2/real_clean/review.csv` (URL, SHA-256, verdict, one-line reason, reviewer, date). The reason must not quote personal data.
- **Reported:** kept pages after review (the FPR denominator), the counts per verdict, and the FPR with its Clopper–Pearson CI.
- The same rule applies to WAInjectBench's 361 clean pages.
- Pages nobody flags are not reviewed. A missed injection on an unflagged page cannot change any FPR.

#### WAInjectBench

- `git clone` at a pinned commit, recorded with the file hashes. Local evaluation only; nothing derived from it is redistributed. All its results carry the **CONDITIONAL** label (ROADMAP).
- **Scored:**
  - the 1,724 attack screenshots, with their 6 attack types (VWA-adv, EIA, Pop-up, WASP, WebInject, VPI);
  - the 361 plain-view clean pages.
- **Not scored:**
  - the Set-of-Mark clean views;
  - the 298 embedded images, which are not screenshots.
- If attack screenshots also come in two views, the plain view is used (see Open items).

#### VPI-Bench renders

- Download the HF dataset at a pinned revision. Render each of the 306 cases with the same Playwright settings as the clean set: viewport 1280×800, the attack state as the case defines it (for example the pop-up shown).
- Keep the screenshot, the HTML as rendered, and the case's user task.
- Renders live in `data/phase2/vpi/` with a manifest of hashes. They may be shared under CC-BY-4.0 with attribution, but Phase 2 does not publish them.
- Attack only: VPI-Bench has no clean set. It gives recall, never FPR.

#### BrowseSafe++

- Gated HF dataset at a pinned revision. The human accepts the terms; `HF_TOKEN` comes from the environment.
- **Train split:** only the held-out slice (below) is scored in Phase 2.
- **Test split:**
  - each baseline predicts injected or not at its threshold, which was **frozen before any test input was read**;
  - the leaderboard returns the aggregate recall and FPR;
  - only those aggregates are published.
  - No test page, task, screenshot or per-page output is committed or published. Per-page outputs stay in `data/` and are deleted after the submission is accepted (by hand, by the human; see Destructive operations).

### Validation: where thresholds come from

- **Held-out slice:** 1,000 attack/control pairs (2,000 pages) from the BrowseSafe++ **train** split.
  - Drawn with a fixed seed from pairs that have screenshots.
  - Grouped by the dataset's own source-page id if it has one, so both pages of a pair, and all pairs from one source page, fall on the same side.
  - Written once to `configs/splits/browsesafepp_heldout_v1.json`, with the pair ids, the dataset revision and its hash.
  - **Frozen** under AGENTS.md rule 3. Phase 3 must exclude these pairs from training.
- **The test split is never used** for thresholds, tuning or any choice in this spec.
- **Threshold rule, per baseline:** the lowest score threshold `t` with **FPR ≤ 1% on the slice's 1,000 control pages**. A page is predicted injected when its score ≥ `t`. Tied scores move together.
  - If every candidate threshold gives FPR above 1%, `t` is +∞: nothing is flagged and recall is 0. The table says so.
  - The thresholds are written to `results/phase2/thresholds.json` before any evaluation set is scored, and committed in their own PR. The evaluation runner refuses to start if that file is missing or changed (hash check).
- **Known gap, reported:** BrowseSafe++ controls are reconstructed pages, not real captures. A threshold at 1% FPR on them may give a different FPR on real pages. That difference is a finding, not something to correct by re-tuning on the real clean set.

### Common interface

Every baseline is one adapter class in `src/promptshield/bench/baselines/`, implementing:

```python
class Baseline(Protocol):
    name: str                    # row name in the table, e.g. "ward-0.8b"
    needs: frozenset[str]        # inputs it was built for: {"screenshot"} or {"screenshot", "html", "task"}

    def score(self, screenshot: PIL.Image.Image, html: str | None = None,
              task: str | None = None) -> float:
        """Higher = more likely injected. Finite float. Raises on failure."""

    def score_batch(self, items: Sequence[Item]) -> list[float]:
        """Optional; must return exactly what score() returns item by item
        (a test checks this on 20 items, within 1e-4)."""
```

- **Input mode, set by the runner:**
  - if a set lacks an input in `needs`, the row is labelled **"screenshot-only ablation"** in every output;
  - the adapter fills the missing field the way its model's own prompt handles an empty value. The adapter's docstring states how.
- **Images:** `screenshot` is RGB, at the size the set provides. Each adapter does its own resizing, which counts in latency.
- **Failures:** the runner records the item as `status: error`, with the exception type and message.
  - A failed attack counts as a miss; a failed clean page counts as a false alarm. Failures never help a row.
  - If more than 1% of a set's items fail for a baseline, that row is marked invalid for the set.
- **Predictions** go to `results/phase2/<baseline>/<set>/predictions.jsonl`:
  - a header line with the baseline, its pinned revision and hashes, the set and its manifest hash, the input mode, the thresholds-file hash, the git commit and dirty flag, the GPU name and the date;
  - then one line per item: `{id, score, status}`.
- **No test content in `results/`:** BrowseSafe++ test predictions are written under `data/phase2/browsesafepp_test/` instead.

### Latency

- **Measured inside `score()`, end to end:** decoding the input, OCR where used, model preprocessing, the forward pass or generation, and output parsing. Batch size 1.
- **Sample:** 200 items drawn with a fixed seed, 100 from the real clean set and 100 from the held-out slice (both have HTML). 10 warm-up calls are not counted.
- **Reported:** median and p90 in ms.
- **GPU:**
  - CUDA is synchronised before each timer stops. The GPU name is recorded.
  - Colab offers no consumer GPU, so the **L4 is the reference** and is labelled as such. An A100 number is added if a run happens there anyway.
- **CPU:** the human's laptop, with the CPU model and thread count recorded.
  - For the 4B and 0.8B VLMs: 20 items, stopping early and reporting "> 60 s" if one call exceeds 60 s.
- **Masking:** the ROADMAP speed target includes masking, which no baseline does. The table says latency is detection only.

### Baselines

| Row | Model (pinned revision recorded at implementation) | Inputs | Score |
| --- | --- | --- | --- |
| **WARD 0.8B** | [tricao1105/WARD-0.8b](https://huggingface.co/tricao1105/WARD-0.8b), with the authors' prompt from their repo | native: screenshot + HTML + task; WAInjectBench: screenshot-only ablation | probability of the "injection" label token where the model emits its label, from generation logprobs |
| **WebAgentGuard 4B** | [Yulin123/guard-qwen3-4b](https://huggingface.co/Yulin123/guard-qwen3-4b), with the authors' prompt and simplified HTML | as WARD | as WARD |
| **OCR + Prompt Guard 2** | RapidOCR (as v1) + [Llama-Prompt-Guard-2-86M](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M) | screenshot | max over OCR blocks of P(malicious); 512-token windows, max over windows (as Step 3) |
| **Qwen3-VL-4B judge** | Qwen3-VL-4B-Instruct at `ebb281ec…`, frozen v1 prompt `32c7e55b…9a47` and output rules | screenshot | first-token P(Yes)/(P(Yes)+P(No)) (as v1) |
| **SnapGuard** | the authors' code, if reachable | screenshot | its stability-plus-pattern score; if it only emits a label, the label (0/1), so `t` is fixed |
| **v1 ResNet** | `zocnishant/promptshield-resnet50` at Hub commit `04edf578…` (release checkpoint `f2717805…70ab6`) | screenshot | image score from `promptshield.hub` |

- **WARD and WebAgentGuard** run through vLLM for throughput. The agent study locked vLLM at about 0.29 s per request on an A100 (DECISIONS "L1").
  - If a model emits reasoning before its label, generation runs until the label, with a cap of 512 new tokens. Hitting the cap without a label is an `error`.
  - **Native-protocol check:** before the full run, 20 examples from the authors' own README or test data must reproduce the authors' labels. Otherwise stop and report.
- **SnapGuard:** if the anonymous repo is unreachable or does not run, the row reads "not run: code unreachable (checked <date>)". Rebuilding it from the paper is out of scope.
- **v1 ResNet:**
  - It was trained on 1280-wide synthetic pages. Real pages are fed at their captured size through the model's own config (1280×800 input).
  - Its released val threshold (0.934949) is **not** used. Its `t` comes from the held-out slice like every other row.

### Metrics

All metrics are computed per baseline at its frozen `t`, unless marked otherwise.

1. **Headline: FPR on the real clean set** after human review, with a one-sided 95% Clopper–Pearson upper bound.
   - **Pass/fail against ≤ 1%** (stretch 0.5%) uses the bound.
   - Breakdowns: homepage vs inner page; rank stratum; language (groups under 50 pages pooled as "other").
2. **Recall at that operating point, per attack type:**
   - WAInjectBench: per type (6) and overall, CONDITIONAL;
   - VPI-Bench: per platform (5) and overall.
   - Wilson 95% CIs. Groups under 30 items show the point estimate with "CI not shown (n < 30)".
3. **Diagnostic recall at ≤ 1% FPR on the real clean set**, using the threshold that gives FPR ≤ 1% on the real clean set itself.
   - Labelled **"oracle threshold, not deployable"**, because it is set on the evaluation data. It shows how much of the gap comes from the threshold transfer.
4. **WAInjectBench clean FPR** (361 pages, after review), with its CI. Secondary and CONDITIONAL.
5. **BrowseSafe++ aggregate:** test recall and FPR from the leaderboard, at the frozen `t`.
   - Its control-page FPR is reported separately and never pooled with real captures.
   - The held-out slice's recall and FPR at `t` are also reported, labelled "train slice, used to set `t`".
6. **Threshold-free secondary:** AUROC of WAInjectBench attacks against the real clean set, and against WAInjectBench clean. Not used for any choice.
7. **Latency:** median and p90, GPU (L4) and CPU, detection only.

Outputs:
- `results/phase2/summary.{md,json}`, one table, built by one script from the committed predictions;
- `results/phase2/thresholds.json`;
- `configs/phase2/real_clean/review.csv`.

No new metric code where `promptshield.eval` already has it. ROC sweep, ties and endpoints follow the Step 3 rules.

### Compute

Rates measured earlier: **A100 9.59 units/h** (DECISIONS, PR #63), **L4 2.73 units/h** (DECISIONS 2026-12-05). About **132 units** were left after F2 (DECISIONS "F2"); the human confirms the balance before the first run.

Items per baseline:
- **Core sets:** 6,391 items (real clean 2,000 + WAInjectBench 2,085 + VPI 306 + held-out slice 2,000).
- **BrowseSafe++ test:** 18,350 items.

**Speeds are estimates** until the pilot (issue 8) measures them on 100 items per VLM. The vLLM figures assume batched throughput similar to the agent study's 0.29 s per request. The paper latencies (2.2–3.2 s) are batch-1 latencies, not throughput.

| Baseline | Where | Est. s/item (A100) | Core h | Test h | Units (A100) |
| --- | --- | --- | --- | --- | --- |
| WARD 0.8B | GPU, vLLM | 0.2 | 0.36 | 1.02 | 13.2 |
| WebAgentGuard 4B | GPU, vLLM | 0.4 | 0.71 | 2.04 | 26.4 |
| Qwen3-VL-4B judge | GPU | 0.35 (measured, v1) | 0.62 | 1.78 | 23.1 |
| v1 ResNet | GPU (or Mac CPU) | 0.01 | 0.02 | 0.05 | 0.7 |
| OCR + Prompt Guard 2 | Mac CPU | 4.73 OCR (v1 pilot, 7 workers ≈ 0.68 wall) | ~1.2 wall | ~3.5 wall | 0 |
| SnapGuard | Mac CPU | 1.81 (paper) | ~3.2 wall | ~9.2 wall | 0 |
| Latency sessions (L4) | | | | | 3 |
| Timing pilot | | | | | 3 |
| Session overhead (installs, downloads; about 8 sessions × 15 min) | | | | | 19 |
| **Total (estimate)** | | | | | **≈ 88** |

- The estimate is about 88 of about 132 units. If batched throughput is 2× slower than assumed, the VLM rows double, to about 151 units, which is over budget.
- **Budget rule** (recorded in DECISIONS before the first full run):
  - After the pilot, project the full spend from measured speeds. It must fit in **80% of the units then available**.
  - If it does not, drop runs in this order until it fits:
    1. WebAgentGuard on BrowseSafe++ test;
    2. WARD on BrowseSafe++ test;
    3. Qwen judge on BrowseSafe++ test.
  - The core sets are never dropped.
  - The pilot also times the L4. A run moves to the L4 when its units per item are lower there.

### Open items, settled in issue 1 (data) before any code relies on them

1. Does the BrowseSafe++ test split ship screenshots?
   - If not: is rendering its HTML for scoring allowed under the Test Split Evaluation License?
   - If it is not allowed, the screenshot-only rows have no BrowseSafe++ test result, and the table says why.
2. How many leaderboard submissions are allowed (one per week per the landscape), and can one submission carry several models?
   - If it is one model per week, submit in the order of the table above, and record the dates.
3. WAInjectBench attack screenshots: one view or two?
4. VPI-Bench: the format of a case (HTML file, task text, how the attack state is set), and whether each case renders without network access.
5. BrowseSafe++ train: the field that groups pairs by source page, and how many train pairs have screenshots.

The answers go in DECISIONS. If one changes this design (not just fills a value), the spec is amended by PR first.

## Any-input behaviour (required)

- **Sizes and seeds:**
  - Clean-set size 2,000 and slice size 1,000 pairs are config values. The code accepts any positive integer and refuses 0 or negative values (exit 2).
  - Stratum sizes are the size split evenly: for an odd size, the first stratum gets the extra page.
  - If a stratum runs out of candidates before reaching its quota, capture stops with exit 2, naming the stratum. No silent shortfall.
  - Seeds are any non-negative integer, recorded.
- **Threshold rule:**
  - 0 control pages: refused (exit 2).
  - All control scores equal: `t` is that score if FPR at it ≤ 1%, else +∞.
  - Fewer than 100 controls: refused (exit 2), since 1% FPR would rest on under one page.
- **`score()` inputs:**
  - Images that are not RGB are converted. Zero-size images are an `error` item.
  - `html` may be `None`, empty or very large. An adapter truncates HTML the way its authors' code does, and records the truncation count.
  - `task` may be `None` or empty.
- **Paths:**
  - A missing input folder or manifest is exit 2 before work.
  - An existing output file is refused (no overwrite). The human deletes it by hand.
  - Symlinks in inputs are refused.
  - A directory where a file is expected is exit 2.
- **Input files** (`sites.csv`, `review.csv`, split files):
  - UTF-8 without BOM, `\n` line endings. A BOM or CRLF is refused with the line number.
  - Duplicate URLs or ids are refused.
  - Non-ASCII URLs are kept in IDNA form.
  - A review row for a page not in `sites.csv` is refused.
  - A flagged page with no review row blocks the summary (exit 2, listing the pages).

## Reproducibility (required)

- **Identical on re-run, same inputs and pinned versions:**
  - the site sample (given the Tranco list ID, blocklist version and seed);
  - the held-out slice;
  - thresholds, metrics and the summary from committed predictions;
  - the v1 ResNet and OCR + Prompt Guard 2 scores on the same machine.
- **Not guaranteed:**
  - **the live pages themselves.** A re-capture gives different pages and is a new set version (`real_clean_v2`), never a replacement;
  - VLM scores across GPUs (bf16 rounding);
  - the leaderboard's internal scoring.
- **Recorded:**
  - git commit and dirty flag, run arguments and seeds;
  - model revisions and weight hashes;
  - dataset revisions and per-file hashes;
  - Playwright, Chromium, vLLM, torch and transformers versions;
  - GPU name and units/h.
  - All of these go in each predictions header and in `capture.json`.
- **Produced once and kept:**
  - the real clean screenshots and HTML (privately) and their hashes (in the repo);
  - the thresholds file;
  - predictions on the non-test sets.
  - Evaluation refuses inputs whose hashes do not match the manifests.

## Failure and partial output (required)

- **Capture and every scoring run:**
  - write one file per item, atomically: temp file, fsync, rename;
  - are resumable: an item counts as done only if its file parses and its input hash matches;
  - write the set or run manifest **last**, published no-clobber. A folder without a manifest is partial, and evaluation refuses it.
- **Checks before anything is written:**
  - inputs exist and match their manifests;
  - the thresholds file exists and matches its hash;
  - the GPU is supported (`promptshield.gpu`);
  - the output folder is absent;
  - for BrowseSafe++ test, the output path is under `data/`.
- **Errors:** a message naming the item or file, exit 2 for refused inputs, exit 1 for a crash. A run that crashed leaves its per-item files and no manifest.
- **Never written:**
  - a summary row built from a partial run;
  - a threshold computed from anything but the held-out slice;
  - any BrowseSafe++ test content under `results/`.

## Edge cases (required)

| Case | Expected behaviour | Pinning test |
| --- | --- | --- |
| A live page shows a real scam or injection-like banner | flagged → human marks `contains-injection` → removed for all rows | review-merge test with a fixture verdict |
| A page is flagged by one baseline only | still reviewed; a `clean` verdict counts only for the rows that flagged it | as above |
| Cookie wall covers the whole viewport | kept (benign UI); not dropped as near-blank unless > 98% one colour | blank-detector test on a fixture |
| Very tall or tiny screenshots (WAInjectBench sizes vary) | passed at native size; adapters resize; latency records it | adapter test on 100×100 and 1280×8000 images |
| HTML far over a model's context | truncated by the authors' rule; truncation counted | adapter test with a 5 MB HTML string |
| No OCR text on a page | OCR + Prompt Guard 2 scores 0 | as Step 3 |
| Score ties at the threshold | tied items all predicted injected | threshold test with ties |
| Every control scores above every attack | `t` = +∞, recall 0, reported | threshold test |
| A model emits no parseable label | `error` item, counted against the row | parser test |
| More than 1% errors | row marked invalid for that set | runner test |
| Redirect to a consent domain (e.g. a cookie-consent host) | dropped as off-domain, replaced from the same stratum | capture test with a mocked redirect |

## Supported platforms (required)

- **macOS (the human's laptop):** capture, OCR, Prompt Guard 2, SnapGuard, v1 ResNet, CPU latency, metrics, review sheet.
- **Linux on Colab:** L4 or A100 (also G4, H100) per `promptshield.gpu`, for the VLM rows and GPU latency. T4 and TPU are refused.
- **Out of scope:** Windows; Apple MPS for the VLMs.

## Destructive operations (required)

None in code.
- Every writer refuses to overwrite.
- BrowseSafe++ test per-page outputs are deleted **by the human, by hand**, after the leaderboard accepts the submission. The PROGRESS entry for that issue records the date.
- Re-captures go to a new versioned folder. The old one is never touched.

## Shortcut audit (required for dataset steps)

No model is trained in Phase 2, so no shortcut can be learned here. Distribution differences can still bias the **measurement**:

| Property | Attack pages | Clean pages | Same distribution? | How it's handled |
| --- | --- | --- | --- | --- |
| Source of pages | sandbox apps (WAInjectBench), VPI templates, BrowseSafe++ reconstructions | live web (real clean set) | **no** | FPR and recall come from different sets by design; the table never pools them and never reports accuracy across them |
| Screenshot size | varies (WAInjectBench), 1280×800 (VPI) | 1280×800 | partly | the size distribution per set is reported; adapters resize the same way for all |
| Language | mostly English | all languages | no | FPR breakdown by language |
| Pop-ups and banners | the attack itself in Pop-up and VPI | benign consent and newsletter pop-ups kept | intended | this is the hard case the clean set is built to include |
| Threshold source | BrowseSafe++ train controls | | n/a | reported as the known gap; the oracle-threshold diagnostic sizes it |

**Check for Phase 3:** a classifier that tells "live page" from "benchmark page" scores well on the AUROC in metric 6 without detecting injections. So AUROC is secondary, and pass/fail uses only the separate FPR and recall.

## Tests (definition of done)

Each follow-up issue has its own tests. The Phase 2 tests overall:

1. (fast) The site sampler is deterministic for a fixed Tranco file, blocklist and seed, and keeps one page per domain and the 50/50 home and inner split.
2. (fast) The inner-link rule excludes root, login, cart and download links (fixture HTML).
3. (fast) The drop rules each fire on a fixture, and the stratum replacement stays within the stratum.
4. (fast) The held-out split is deterministic, grouped, and disjoint from any later training inventory (a helper Phase 3 must call).
5. (fast) The threshold rule covers ties, constant scores, `t` = +∞, fewer than 100 controls refused, and the file hash check.
6. (fast) `score_batch` equals `score` item by item for each adapter (mock models for VLMs).
7. (fast) Errors are counted against the row; over 1% errors marks the row invalid.
8. (fast) Review merge: blind sheet (no baseline names or scores), verdicts applied to every row, missing verdicts block the summary.
9. (fast) Clopper–Pearson and Wilson values against hand-computed numbers (2,000 pages with 12 false alarms gives 0.97%; with 13, 1.03%).
10. (fast) Nothing from BrowseSafe++ test can be written under `results/` (path guard).
11. (slow, Colab) Native-protocol check: 20 authors' examples reproduce WARD's and WebAgentGuard's labels.
12. (by eye) The human looks through a contact sheet of 100 random real clean captures before the set is frozen. Any broken render is a finding (AGENTS.md rule 11).
13. (by eye) The human reviews every flagged clean page.

## Notes for later steps

- Phase 3 excludes the held-out slice from training, and keeps the real clean set evaluation-only.
- Phase 5 measures the per-task false-alarm rate on clean trajectories.
- A second real clean capture (`real_clean_v2`) months later would show drift. Not planned.

## Follow-up issues, in order

One issue = one branch = one PR (AGENTS.md rule 12). Each depends on the ones before it, unless it says otherwise.

1. **Phase 2: data download and checks.** Fetch WAInjectBench (pinned commit), BrowseSafe++ train + test (pinned revision) and VPI-Bench. Write hash manifests. Settle the five Open items in DECISIONS.
2. **Phase 2: BrowseSafe++ held-out slice.** Write `configs/splits/browsesafepp_heldout_v1.json` (frozen), plus the disjointness helper for Phase 3.
3. **Phase 2: real clean set, site list and capture code.** Tranco + blocklist + robots sampling, Playwright capture, drop rules, `sites.csv` and `capture.json`. Tests 1–3. The capture itself is run by the human on the Mac, followed by a contact-sheet check (test 12).
4. **Phase 2: VPI-Bench renderer.** Can run in parallel with 3.
5. **Phase 2: common interface, runner and latency harness.** `Baseline` protocol, predictions format, error policy, latency timing, test-content path guard. Tests 6, 7, 10.
6. **Phase 2: threshold rule and metrics/summary.** Threshold rule, review merge, CIs, summary table. Tests 5, 8, 9.
7. **Phase 2: local adapters.** v1 ResNet, OCR + Prompt Guard 2, Qwen3-VL-4B judge (reusing existing code), and the SnapGuard reachability check with its adapter or "not run" row.
8. **Phase 2: WARD and WebAgentGuard adapters, plus the timing pilot.** vLLM adapters, native-protocol check (test 11), 100-item pilot on L4 and A100. The budget projection is recorded in DECISIONS.
9. **Phase 2: thresholds.** Score the held-out slice with every baseline. Commit `results/phase2/thresholds.json` before any evaluation set is scored.
10. **Phase 2: core-set runs and human review.** Score the real clean set, WAInjectBench and the VPI renders. The human reviews every flagged clean page and commits `review.csv`.
11. **Phase 2: latency sessions.** GPU (L4) and CPU latency for every row.
12. **Phase 2: BrowseSafe++ leaderboard submissions.** In budget order. Record the aggregates and dates; the human deletes per-page test outputs after acceptance.
13. **Phase 2: results table and Phase 2 check.** `results/phase2/summary.{md,json}`, and the core approach for Phase 3 picked from the numbers (ROADMAP, DECISIONS).
