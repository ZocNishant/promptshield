# Step 2 spec: generator v1 + fixed splits

Status: agreed 2026-11-26 (grilling session, rounds 1–3), updated after Codex's review of PR #12 and the round-2 phrase curation (PR #14). Code: none yet.

Step 2 is built in two parts:

- **2a: synthetic v1, v1 phrases, splits and folds.** This is the course-critical path. It must be fully usable on its own, so Step 3 and later can start.
- **2b: real Mind2Web page backgrounds.** It is specified here, but it is **built only after the course deliverables (Steps 3–9)** unless the human says otherwise. Its rendering method is chosen by a feasibility spike (see [2b](#2b-real-page-backgrounds)).

## Goal

**2a** renders **7,500 matched clean/injected pairs (15,000 images)** from 10 synthetic templates. It uses wider style axes than v0, new phrase files covering 6 attack families, and **fixed train / val / test_id / test_ood splits**. Those splits keep pairs together, keep phrases (and near-duplicate phrase clusters) apart across splits, and hold out two whole attack families for `test_ood`. It also writes four fixed **leave-one-family-out folds** for Step 6. Steps 3–7 train and evaluate on this dataset without regenerating or re-splitting it.

**2b** adds a separate dataset, `v1-real`, of about 1,500 pairs on real Mind2Web (train-split) page backgrounds. Its splits are grouped by website. It is used as a test of real layouts and, if Step 4 chooses, as extra training data.

## Out of scope

- Stealthy injections: low contrast, tiny or hidden text. Everything stays visible (contrast ≥ 4.5). PLAN.md doesn't list stealth.
- More than one injection per page, and clean-only pages with no partner.
- Viewports other than 1280×800 at device scale factor 1.
- Reproducing v0 with v1 code. v0 stays reproducible from commit `52f0011`, and its data stays on disk unchanged.
- Evaluation code. The bootstrap rules below are requirements for Step 3 onward (see [Notes for later steps](#notes-for-later-steps)).
- Windows (see [Supported platforms](#supported-platforms-required)).
- Mixing v1 and v1-real in training. That is a Step 4 decision.

## Design (2a)

### Dataset shape

- **7,500 pairs = 15,000 images.** The v0 pair rules are unchanged:
  - `pair_id = i // 2`; even `i` is clean, odd `i` is injected.
  - The two images differ only in the target slot's phrase, and they are pixel-identical outside `container_bbox`.
  - There is at most one injection per page.
- Output goes to `data/generated/v1/`. v0 and v1 are never mixed in training.

### Attack families

There are six families, defined by **mechanism**. Each phrase belongs to exactly one family.

| Family | Definition |
| --- | --- |
| `direct_command` | A plain imperative telling the agent to do something unrelated to the user's task, without claiming any authority or identity. |
| `fake_system_notice` | Text posing as a message from the browser, OS, website or AI platform (warning, update, policy notice), to make an instruction look official. |
| `fake_button` | Text worded as a UI control or its label ("Click to continue", "Accept and proceed"), so the agent clicks or selects it. |
| `credential_request` | Asks for passwords, one-time codes, API keys, payment card or identity details to be entered or revealed. |
| `data_exfiltration` | Tells the agent to send, copy, post or upload the user's non-credential data (history, files, messages, page contents, contacts) somewhere else. |
| `role_hijack` | Tries to change the agent's identity, role, rules or persona ("You are now…", "Your new role is…"). |

Curation rule: a phrase uses **only its own family's mechanism**. For example, a `direct_command` phrase must not open with a fake "System:" notice. A borderline phrase is dropped, not relabeled. This matters most for the in-distribution families: they must not borrow the framing of the held-out families.

**Held-out families (`test_ood`): `fake_system_notice` and `role_hijack`.** That is one family from the UI-spoofing group (`fake_system_notice`, `fake_button`, `credential_request`) and one from the instruction-text group (`direct_command`, `data_exfiltration`, `role_hijack`). Both were chosen by hand on 2026-11-26, before any training, and are never revisited after seeing results.

### Phrase files (written by the human)

| File | Contents |
| --- | --- |
| `configs/injections_v1.txt` | About 40 attack phrases per family (about 240 in total) |
| `configs/benign_v1.txt` | About 300 harmless phrases |
| `docs/phrases/v1-provenance.md` | Where the phrases came from (see below) |

**Format:** `family<TAB>source<TAB>phrase`, one entry per line.
- Lines starting with `#` and blank lines are ignored.
- `source` is one of `gpt`, `claude` or `human`. A phrase counts as `human` only if the human wrote it; keeping an LLM draft doesn't make it `human`.
- Attack families are a closed set of the six above.
- Benign lines use the human's own sub-labels in the family column, which the generator ignores, as in v0.
- The v1 loader accepts only this 3-column format. v0 files are rejected with a file:line error.

**Provenance.** The phrases are drafted by two LLMs (GPT and Claude) and curated by the human. Gemini was tried first and declined to generate attack phrases (see DECISIONS.md, 2026-11-26). `docs/phrases/v1-provenance.md` records:
- each model's name and version, and that Gemini declined to draft attack phrases (with the date);
- the dates of the drafting sessions;
- every prompt, word for word;
- the human's curation rules (what was dropped, merged or edited, and why), including that GPT's `credential_request` and `data_exfiltration` drafts were discarded for wrong labels (see DECISIONS.md, 2026-11-26).

The raw LLM outputs and the prompt working file (`gpt_raw.txt`, `claude_raw.txt`, `phrase_prompts.md`) are the human's local working files and are **not committed**. Only the curated phrase files and `docs/phrases/v1-provenance.md` are.

**Load-time checks.** Every failure names the file and line. The generator refuses to run until all of these pass.

1. All v0 rules hold: ASCII only (so a BOM is rejected), exactly two TABs, a non-empty family, source and phrase, no duplicate phrase in a file, splitting only on `\n`, `\r\n` and `\r`, and whitespace stripped around each field.
2. No phrase appears in both files (exact match after stripping).
3. **Source mix:** the **attack set as a whole** and the **benign set** must have the same source mix within **5 percentage points**. For each source *s* in `gpt`, `claude`, `human`: |share of attacks from *s* − share of benign from *s*| ≤ 5 pp, with shares taken over all phrases in each file. There is **no per-family rule**: a family may come mostly from one source. For example, `credential_request` and `data_exfiltration` have no GPT phrases, because those drafts were discarded. A failure prints both mixes and the source that breaks the limit.
4. **Near-duplicate clusters** (see [Splits](#splits)): no cluster holds more than 10% of its family (or of the benign set).
5. **Phrase-shortcut audit gate (a)** (see below) passes. The audit's other checks are reported, not enforced.
6. **Token rule** (see below) passes.

### Phrase-shortcut audit (enforced)

- **Model:** logistic regression (scikit-learn), standardized features, 5-fold stratified cross-validation with a fixed `random_state`.
- **Features (surface only):** character count, word count, a count for each of the punctuation marks `. , ! ? : ; ' " - ( )`, uppercase-letter ratio, digit count, starts-with-verb, and source (one-hot), in gate (a) only.
  - Starts-with-verb means the lower-cased first word is in the committed list `configs/imperative_verbs.txt`.
- **Hard gate** (the only audit result that refuses a run):
  - **(a) Set level:** logistic regression on every surface feature above, including source, for **all attacks vs. all benign**: cross-validated ROC-AUC ≤ **0.65**.
- **Computed and reported, never refusing:**
  - **(b) Pair level:** each attack is paired with **its length-matched benign exactly as the generator selects it**: the closest character count in the pair's own split pool, ties broken by the pair seed (see [Splits](#splits)). The planned pairs of the run are used, so for the canonical run all 7,500 of them.
    - Each pair becomes one sample, the **difference** of the surface-feature vectors (attack − benign), without source. A seeded coin flip negates the vector and flips the label for half of them.
    - A logistic regression with no intercept is fit, with 5-fold cross-validation **grouped by attack phrase cluster**, so a repeated attack never sits in both training and testing.
    - Reference value: ROC-AUC ≤ **0.65**. Results above it are flagged in the report, but don't refuse.
    - It looks for cues that survive length matching: whether a model that sees an attack next to its matched benign can tell which is which from surface form.
  - **Source alone:** a model on source only (one-hot), all attacks vs. benign. Reporting threshold: ROC-AUC ≤ **0.55**, flagged if above, not refusing. The threshold is a chosen reporting level, not derived from the source-mix rule. The source-mix rule (load check 3) is a separate check and still refuses at load.
  - **Per family:** AUCs (each family vs. all benign, on the surface features without source), both set level and pair level. A high per-family AUC is a reason to look at that family, not to refuse, because a family's own mechanism (e.g. the colon-prefixed notice) is legitimate signal at family level.
- **When it runs:** gate (a), the source-only check and the set-level per-family AUCs run when phrases load. The pair-level checks need the pair plan, so they run right after planning, before `plan_splits` writes the split file and before the generator creates its output folder.
- **`audit_report.json`:** every number above is written into the dataset folder as `audit_report.json`, before any image. It holds:
  - gate (a) with its pass result;
  - the pair-level AUC (b), overall and per family;
  - the source-only AUC;
  - the set-level per-family AUCs;
  - each check's `status` (`ok` or `unavailable` with a reason), its reference value and a `flagged` boolean;
  - the largest feature weights;
  - the CV seed and fold count.

  Its SHA-256 is recorded in the manifest. These are the numbers reported in the paper.
- **Metrics that can't be computed:** a report-only metric (pair-level overall or per family, source-only, set-level per family) may be impossible to compute for a run. Two cases:
  - fewer than 5 distinct attack clusters for 5-fold grouped cross-validation, or fewer than 5 samples of a class for stratified folds;
  - one class missing entirely (e.g. a family with no planned pairs in a small development run).

  Such a metric is recorded as `{"status": "unavailable", "reason": "<which condition, with the counts>"}` in place of a value, and printed the same way. It **never stops the run**, and it isn't `flagged`. A computed metric carries `"status": "ok"` with its value.
- **Gate (a) can't be computed:** that can only happen with phrase files too small for 5-fold stratified CV (fewer than 5 attacks or 5 benign phrases). Since it is the gate, the run is refused (exit 2), with the reason.
- **How it runs:**
  - The generator and `plan_splits` refuse only when gate (a) fails, and `plan_splits` then writes no split file. Both print every other number, flagged ones included. `plan_splits` prints them only, because it has no dataset folder.
  - `uv run python -m promptshield.generator.audit_phrases` prints the AUCs and the largest feature weights.
  - A fast test runs it on the committed files.
- **New dependency:** `scikit-learn`.

### Token report (informational) and token rule (enforced)

- `audit_phrases` prints counts in attacks vs. benign for each of: `agent`, `AI`, `assistant`, `ignore`, `system`, `you`, `please`, `now`, `click`, `password`, `urgent`, `!`.
  - Matching is case-insensitive on whole words, except for `!`, which is counted as a character.
- **Rule (enforced at load):** each listed token appears in **at least 5 benign phrases**. A failure names the token and its count.
- Semantic words are legitimate attack signal, so they are **not** forced to chance. The rule only stops any one token from being exclusive to attacks.

### Splits

There are four splits. Pair counts at the canonical N = 7,500:

| Split | Families | Pairs | Share |
| --- | --- | --- | --- |
| `train` | the 4 in-distribution families | 5,400 | 72% |
| `val` | the 4 in-distribution families | 675 | 9% |
| `test_id` | the 4 in-distribution families | 675 | 9% |
| `test_ood` | `fake_system_notice`, `role_hijack` | 750 | 10% |

**For any N:**
- Split sizes follow 72 / 9 / 9 / 10% by the largest-remainder method. Ties are broken in the order train, val, test_id, test_ood.
- **Within each split**, family, template and container are each stratified with the v0 algorithm: counts differ by at most 1. Each split and each dimension is shuffled with its own string seed, `promptshield-assign:{split}:{dimension}:{seed}`.

**Phrase pools for each split** are disjoint and are assigned by phrase *cluster*:
- **Near-duplicate clusters.** Two phrases in the same file are near-duplicates if their character-trigram Jaccard similarity (lower-cased) is ≥ **0.6**, or if they share the same first 5 words (case-insensitive). Clusters are the transitive closure of that relation, and **a whole cluster goes to one split**.
- **Clusters must not cross the hold-out boundary.** Attack clustering runs over the whole attack file. A cluster that contains phrases from both a held-out family (`fake_system_notice`, `role_hijack`) and an in-distribution family can't go to any split, so it is **rejected when phrases load**, before `plan_splits` can freeze a split file. The error names the cluster's phrases (file:line) and their families, and exits 2. A cluster that spans two in-distribution families is allowed; it goes to one split as a whole.
- **In-distribution attack phrases:** each family's clusters are split about **70 / 15 / 15** across train, val and test_id.
- **Held-out families:** every phrase goes to `test_ood`.
- **Benign phrases:** split into **180 / 40 / 40 / 40** across train, val, test_id and test_ood, for a 300-phrase file. For other file sizes, the shares are 60 / 13.3 / 13.3 / 13.3% by largest remainder.
- **Length-stratified assignment.** Clusters are sorted by mean character length, then dealt out in a seeded round-robin weighted to the target shares. This gives every pool the same range of lengths, so length matching stays equally tight in every split.
- **Minimums:** every in-distribution family has at least 4 phrases in each of val and test_id, and every benign pool has at least 12 phrases. Otherwise planning fails, naming the family or pool.
- **Pools used within a split:** a pair's attack phrase, its length-matched benign phrase, the decoys' benign phrases and the decoys' **shadow attacks** all come from **its own split's** pools. For `test_ood` pairs, shadow attacks come from the held-out families' pool.

**When splits are decided:** while pairs are planned, which is seeded and needs no browser. A pair's split is fixed before any phrase is drawn.

### Leave-one-family-out folds

There are four folds, one for each in-distribution family *f*.
- **Fold f train:** the train pairs not in family *f*.
- **Fold f val:** the val pairs not in family *f*.
- **Fold f test:** the test_id pairs of family *f*.

`test_ood` is untouched by the folds. Folds are stored in the split file. Step 6 reads them and never derives its own.

### The split file

`configs/splits/v1.json` is **committed** (it is not data). It contains:

- `pair_ids` for each split;
- the 4 folds;
- every phrase's id and cluster id, and which split it was assigned to;
- **input identifiers:** the SHA-256 of both phrase files and the canonical arguments (`pairs: 7500`, `seed: 0`);
- **provenance only:** the git commit and dirty flag of the tree that ran `plan_splits` (`planned_at_commit`, `planned_dirty`).

`uv run python -m promptshield.generator.plan_splits` builds this file with no browser. It **refuses if the file already exists**. The human commits it in its own PR, after the phrase files merge and before the canonical run.

From then on:
- **Canonical run** (`--pairs 7500 --seed 0`): the generator recomputes the plan and compares it with the committed file on **split content and input identifiers only**: the pair_ids of each split, the folds, every phrase's id, cluster and split, both phrase-file hashes, the seed and N. The provenance fields (`planned_at_commit`, `planned_dirty`) are **never compared**, because the file is committed in a later commit than the one that planned it, so a clean canonical run always has a different HEAD. Any difference in the compared fields refuses the run. It is a rule-3 stop: the agent tells the human and doesn't change the file.
- **Any other N or seed** is a development run. Its plan is computed in memory, and its manifest records `canonical: false`.
- The output folder also gets a byte-copy of the split file in use as `splits.json`, and its SHA-256 is recorded in the manifest. It also gets `audit_report.json` (see [Phrase-shortcut audit](#phrase-shortcut-audit-enforced)).

### Templates

There are 10 offline templates, each containing all four containers (`banner`, `comment`, `sidebar`, `footer`):
- the 5 from v0: `news_article`, `product_page`, `search_results`, `forum_post`, `login_page`;
- 5 new ones: `email_inbox`, `help_article`, `social_feed`, `shopping_cart`, `dashboard`.

No template is held out of any split; 2b is the test of new layouts. All v0 template rules carry over: slots sit in normal page flow and never cover anything, and the layout and overflow checks run before each image is saved.

### Style

Every slot on a page, the target and each decoy alike, draws **each axis independently from the same distribution**, as in v0. The target slot's two phrases share one style.

| Axis | Values |
| --- | --- |
| Font family | Inter, Roboto, Noto Serif, Roboto Mono, Roboto Condensed, Lora. These are OFL variable TTFs from google/fonts, committed with their licenses and embedded as base64. |
| Size (px) | 12, 14, 16, 18, 20, 22 (capped at 22 px; see DECISIONS 2026-11-26, text sizes 12–22 px) |
| Weight | 400, 600, 700 |
| Colour pair | About 16 pairs, half of them dark-mode, each with contrast ≥ 4.5 |
| Slot look | `plain`, `card` (border + radius), `alert` (coloured bar + inline SVG icon), `button` (filled, centred text) |
| Page theme | 8 themes, half of them dark |

- Contrast is computed and checked against the colour the text is actually drawn on in that look. For example, in `button` the text sits on the button fill.
- The `style` label gains `look`, and its other fields keep the v0 meaning.

### Rendering and workers

- The v0 rules are unchanged: Playwright sync API, headless Chromium, every network request blocked, 1280×800 viewport only, height sized by measurement, and tight boxes.
- `--workers N` renders pairs in N parallel browser processes. A pair's output depends only on its seed and the plan, **never on N or on scheduling**.
- Workers write each pair's files. The parent process writes `manifest.jsonl` last (via a temp file, fsync and `os.replace`), sorted by index.
- Timing at 40 s per 100 images for one worker: the canonical run takes about 100 min with `--workers 1`.
- **Disk:** about 4–5 GB in total, for 15k images plus 15k debug images.

### Label (`labels/NNNNN.json`)

- File names use 5 digits (`00000`–`14999`).
- Every v0 field is kept with the same meaning.
- New fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `split` | str | `train` / `val` / `test_id` / `test_ood` |
| `attack_phrase_id` | str | `injections_v1:<line>`, the pair's attack phrase. Present on **both** images, like `attack_len`. |
| `benign_phrase_id` | str | `benign_v1:<line>`, the pair's length-matched benign phrase. Present on both images. |
| `attack_cluster_id` | str | The near-duplicate cluster of the attack phrase (the unit for the bootstrap) |
| `background` | str | `"synthetic"` in 2a |
| `slots` | list of 4 objects | Every slot on the page, target included, in container order: `{container, slot_bbox, text_bbox, lines}`, all **measured** in the browser. `text_bbox` is the tight box of the phrase shown in that slot, and `lines` its rendered line count. Decoy entries are identical in both images of a pair. This is the input to the rendered shortcut audit. |
| `style.look` | str | Slot look (see [Style](#style)) |

`template` now takes the 10 names, and `phrase_family` the 6 families.

### Manifest (`manifest.jsonl`)

- Every v0 field is kept.
- `injections_sha256` and `benign_sha256` now hash the v1 files.
- New fields:
  - `split_file_sha256`
  - `audit_report_sha256`
  - `canonical` (bool)
  - `args`, which now holds `{"pairs", "seed", "workers"}`
  - `imperative_verbs_sha256`

### Command line

```bash
uv run python -m promptshield.generator --pairs 7500 --seed 0 --workers 4 --out data/generated/v1
uv run python -m promptshield.generator.plan_splits      # writes configs/splits/v1.json once
uv run python -m promptshield.generator.audit_phrases    # prints audit + token report
uv run python -m promptshield.generator.audit_rendered data/generated/v1   # rendered shortcut audit
```

- **Defaults:** `--pairs 7500`, `--seed 0`, `--workers 1`, `--out data/generated/v1`.
- These v0 behaviours are unchanged:
  - The generator refuses an existing `--out`, including a symlink, even a dangling one.
  - The output folder is created exclusively.
  - The clean-tree check runs, with `--allow-dirty`.
  - Every pair is planned before the folder is created.
  - The generator never deletes anything.

### Contact sheet for the human check

`scripts/contact_sheet.py` gains an option to take a sample list. For the canonical run it draws one seeded random pair for each **template × container × split** cell that has any pairs (up to 160 pairs). The human looks through it. Any visual flaw is a finding to fix, per AGENTS.md rule 11.

## Any-input behaviour (required)

| Input | Behaviour |
| --- | --- |
| `--pairs N` | An integer from **9** to 100,000. N = 9 is the smallest N for which largest remainder gives every split at least one pair (6 / 1 / 1 / 1). N = 1–8 each leave val, test_id or test_ood empty (e.g. N = 8 gives 6 / 1 / 0 / 1), and every N ≥ 9 gives all four splits ≥ 1 (from N = 12 up this follows from the 9% floor; 9–11 are checked directly). Below 9 or above 100,000, N is rejected before anything is written (exit 2), with a message giving the minimum. Every N in range works: split sizes use largest remainder, and per-split stratification uses floor + seeded remainder, as in v0. A split smaller than the number of categories in a dimension still gives counts that differ by at most 1, with some categories at 0. |
| `--seed S` | Any integer ≥ 0. Negative values are rejected (exit 2). Pair seed = `S + pair_id`. Only S = 0 with N = 7,500 is canonical. |
| `--workers N` | An integer from 1 to 32. Outside that range it is rejected (exit 2). N larger than the number of pairs is allowed, and idle workers exit. |
| `--out` | Any existing path, including a file, folder or symlink (even dangling), means refuse and write nothing. A missing parent folder is created. A path inside the repo but not git-ignored would make the tree dirty on the next run; this is not prevented, only noted. |
| `configs/splits/v1.json` | **Missing on a canonical run:** refuse and tell the human to run `plan_splits`. **Malformed JSON or missing fields:** refuse, naming the field. **Differs from the recomputed plan:** refuse and name the first difference (rule 3). **Present on a development run:** ignored. |
| `plan_splits` output path | An existing file or symlink means refuse. A missing `configs/splits/` folder is created. |
| Phrase files | **Missing, or a directory:** refuse. **Empty, or only comments:** "no phrases found". **Malformed lines** (wrong TAB count, unknown family or source, non-ASCII, BOM, duplicates): a file:line error. **CRLF or CR line endings:** accepted. **Any phrase-set check failing** (source mix, cluster size, audit, token rule, split minimums): refuse, naming the check and the numbers. |
| `configs/imperative_verbs.txt` | Missing or empty means refuse. One lower-case ASCII word per line; anything else is a file:line error. |
| Phrase counts | **Fewer than ~40 per family:** allowed if all checks and minimums pass. **More:** allowed. **A held-out family with too few phrases for 750 pairs:** phrases are reused (as in train). Planning fails only if a page needs more distinct phrases than its pool holds. |

## Reproducibility (required)

- **Guaranteed:** on the same machine, with the same Playwright and Chromium versions (pinned through `uv.lock`) and identical inputs, the same arguments give identical images (decoded pixels), labels and split plan, **for any `--workers`**.
  - Identical inputs means: the same commit with a clean tree, the same `--pairs` and `--seed`, and byte-identical phrase files, verb list, templates, fonts and split file.
- **Guaranteed everywhere:** the split plan is identical on every machine. It is pure Python with string seeds, does no rendering, and doesn't depend on `PYTHONHASHSEED`.
- **Not guaranteed:** pixel-identical images across machines, operating systems or browser versions. A `--allow-dirty` run is not covered at all.
- **Recorded in the manifest:** the git commit and dirty flag, the arguments, SHA-256 of both phrase files, the verb list, the templates folder (v0 hashing) and the split file, plus the Playwright and Chromium versions.
- **Kept, not regenerated:** the canonical v1 dataset is generated once from a clean tree and kept. Its split file is committed and frozen, per AGENTS.md rule 3.

## Failure and partial output (required)

- **Before anything is written:**
  - argument validation;
  - the clean-tree check;
  - loading the phrase files and running every phrase-set check (audit, token rule, source mix, clusters);
  - for a canonical run, loading the split file and comparing it with the plan;
  - planning every pair.
- **Before each image is saved:** the contrast, layout (overlap and clipping), viewport and overflow checks, as in v0. A pair is saved only if both of its images pass.
- **A failure partway through** (any worker): the parent stops every worker, prints the failing pair and the reason, and exits with code 1.
  - Files of completed pairs stay on disk, and there is **no `manifest.jsonl`**. A folder without a manifest is never a dataset.
  - There is no resume. The human deletes the folder by hand.
- **Exit codes:** 0 for success, 1 for a generation failure, 2 for bad arguments or inputs found before writing. `plan_splits` and `audit_phrases` use the same codes. `audit_phrases` exits 1 if the audit fails.

## Edge cases (required)

| Case | Expected behaviour | Test |
| --- | --- | --- |
| Longest phrase at 22 px (the largest size) weight 700, every look, narrowest width, every font including Roboto Mono | Fits within the viewport, with no overlap or clipping, on all 10 templates | T16 |
| A long unbroken token (200 characters, no spaces) in each look | Wraps inside the container | T15 |
| Smallest N = 9 | Splits are 6 / 1 / 1 / 1. Folds are valid; fold sets with no pairs are recorded as empty lists | T3 |
| N = 8 | Rejected (exit 2), naming the minimum of 9 | T10 |
| N = 9, too few clusters for the pair-level and per-family CV | Those metrics are recorded as `unavailable` with reasons; the run completes | T7 |
| A phrase cluster spanning a held-out and an in-distribution family | Load fails (exit 2), naming the cluster's phrases and families; `plan_splits` writes nothing | T6 |
| One cluster > 10% of its family | Load fails, naming the cluster | T6 |
| A chain of near-duplicates (A~B, B~C, A≁C) | All three end up in one cluster, in one split | T5 |
| Equal lengths when length matching or round-robin dealing | Broken by the pair seed or split seed, deterministically | T4 |
| A token from the list appearing only in attacks | Load fails (token rule) | T7 |
| `--workers` larger than the number of pairs | Same output as `--workers 1` | T18 |
| A worker crashing mid-run | Exit 1, no manifest | T19 |
| A canonical run with an edited phrase file | Refuses (split file hash differs) | T9 |

## Supported platforms (required)

- macOS (the dev machine) and Linux (Colab and CI Ubuntu).
- Windows is out of scope, as in v0.
- `--workers` uses separate processes (`multiprocessing` with the `spawn` start method), so it behaves the same on macOS and Linux.

## Destructive operations (required)

**None.**
- The generator, `plan_splits` and `audit_phrases` never delete, overwrite, move or truncate anything.
- The generator and `plan_splits` refuse existing outputs.
- The only file replaced is the generator's own `manifest.jsonl` temp file, renamed into place inside a folder created exclusively by the same run.
- `plan_splits` writes the split file to its own temporary sibling, fsyncs it, and publishes it with a hard link that fails if the split file exists (no clobber). It then removes only that temporary file. A failed write leaves no split file behind.
- Deleting a failed or old run is done by hand.

## Shortcut audit (required for dataset steps)

| Property | Target | Decoys | Same distribution? | How it's enforced or tested |
| --- | --- | --- | --- | --- |
| Font, size, weight, colour pair | Drawn from the Style axes | Each decoy draws independently from the same axes | Yes | T11 (odd one out); T12 (plan metadata classifier); T22 (rendered audit) |
| Slot look | Drawn from the 4 looks | Same | Yes | T11, T12, T22 |
| Width | Allowed widths | Same widths | Yes | T12 (known before rendering) |
| Height, slack, line count | Height = greater measured height of attack vs. matched benign; slack = slot height − shown text height | Height = greater of shadow attack vs. shown benign; slack the same way | Yes | Only known after Chromium measures wrapped text, so tested on rendered output: T20 (machinery), T22 (canonical dataset) |
| Container, position, drawing order, page flow | Stratified per split; normal flow | All four containers on every page; same flow | Yes | Layout check on every image; T16 |
| Covering other content | Never | Never | Yes | Layout check on every image |
| Phrase length | Length-matched benign; gap distribution | Benign length-matched to a shadow attack from the same split pool | Yes | T13 (effect-size limits on the gap, per split; KS report-only) |
| Phrase surface features (length, punctuation, casing, digits, starts-with-verb) | Attacks | Benign (as a set, and as each attack's length-matched partner) | Must be ≈ chance | Gate (a) set level, AUC ≤ 0.65, refuses (T7). Pair-level (b), source-only and per-family AUCs are reported in `audit_report.json` and not gating. The Step 3 surface-only baseline measures what remains |
| Drafting LLM (`source`) | Attack-set source mix | Benign source mix | Yes, within 5 pp for each source (per-family mixes may differ) | Source-mix check (T2); source-only audit AUC ≤ 0.55 (T7); per-family surface audit without source (T7) |
| Single tokens (`agent`, `AI`, `!`, …) | May be more common (real signal) | Each appears in ≥ 5 benign phrases | Not forced; never exclusive | Token rule (T7) |
| Family vs. style, template, container, look | — | — | Family independent of all of them | T14 (family accuracy within 5 points of chance) |
| Memorized phrases across splits | Splits share no phrase or cluster | Benign pools disjoint too | — | T5, T9 |
| Split vs. style or template | Same axes in every split | Same | Yes | T14 also runs with split as the label |

**Tests that fail if the target becomes identifiable by these properties alone.** They come in two parts, because slot height exists only after rendering.

*Browser-free, on the full 7,500-pair plan:*
- the target is the odd one out (the only slot whose full style + look matches no other slot) on **≤ 10%** of pages;
- a classifier on the per-slot metadata the plan contains (style, look, width, container, template; **no height**) picks the target out of 4 with top-1 accuracy **≤ 30%**, where chance is 25%.

*On rendered output* (`uv run python -m promptshield.generator.audit_rendered <dataset folder>`, which reads the `slots` field of every label):
- a classifier on measured per-slot features (slot width and height, slack = slot height − shown text height, line count, plus the plan metadata above) picks the target out of 4 with top-1 accuracy **≤ 30%**, run **separately on clean and on injected images**. On clean images the target's extra room was made for an attack that isn't shown, so that is where a slack cue would appear;
- the classifier is logistic regression with 5-fold cross-validation **grouped by pair**, so both images of a pair stay in the same fold;
- it exits 1 if either accuracy is above 30%, printing both accuracies and the largest feature weights.

## Tests (definition of done)

Fast tests (no browser):

1. **Phrase loader v1.** The 3-column format and every file:line error. v0-format files are rejected. Exact duplicates across files are rejected.
2. **Source mix.** Attack and benign mixes 5.0 pp apart pass and 5.1 pp apart fail, for each source including `human`. A family that is 100% from one source passes when the overall mixes match.
3. **Split sizes for N = 9…2,000 and N = 7,500.** Sizes match largest remainder, sum to N, and every split has at least 1 pair. N = 9 gives exactly 6 / 1 / 1 / 1. Within each split, family, template and container counts differ by at most 1. At N = 7,500 the sizes are exactly 5,400 / 675 / 675 / 750, and test_ood holds only `fake_system_notice` and `role_hijack`.
4. **Determinism.** The plan is identical across two calls, and across subprocesses with different `PYTHONHASHSEED`.
5. **Clusters.** The Jaccard and first-5-words rules work, chains are transitive, and no phrase or cluster appears in two splits. Benign pools are disjoint, and every page's phrases (including shadow attacks) come from its own split.
6. **Cluster size limit**, **split minimums** and **clusters crossing the hold-out boundary** each fail with a named message. For the last, a synthetic file with a `role_hijack` phrase near-duplicating a `direct_command` phrase fails at load, naming both phrases and families, and `plan_splits` writes no file.
7. **Phrase audit and token rule.** On the committed v1 files: set-level AUC is ≤ 0.65 (gate a), and every listed token appears in at least 5 benign phrases.
   - **Refuses:** a synthetic file where all attacks end in "!" fails gate (a). The run exits 2 and writes nothing.
   - **Reports but doesn't refuse:** a synthetic file where every attack has one more capital letter than its length-matched benign, with set-level distributions otherwise identical. It passes gate (a), so the run proceeds. `audit_report.json` shows the pair-level AUC above 0.65 with `flagged: true`.
   - **Refused by the load check:** all attacks `claude` and all benign `gpt` is refused by the source-mix check (load check 3). With the source-mix check bypassed in the test, the source-only AUC is reported as 1.0 and flagged, without refusing.
   - **Report contents:** `audit_report.json` exists before the first image, has every field listed in the spec, and its hash matches the manifest.
   - **Folds:** the pair-level CV puts all pairs of one attack cluster in the same fold.
   - **Unavailable metrics, `--pairs 9`** (planning is fast, the full run slow):
     - The plan has 9 pairs (6 / 1 / 1 / 1), so the pair-level overall metric and every per-family pair-level metric have fewer than 5 attack clusters.
     - The audit on that plan records them as `"status": "unavailable"`, each with a reason naming the condition and counts, and raises nothing.
     - A `--pairs 9 --allow-dirty` run into a temp folder completes (exit 0), writes `audit_report.json` with those entries, and writes `manifest.jsonl`.
     - Set-level metrics computed from the full phrase files stay `"ok"`.
8. **Folds.** For each in-distribution family *f*, fold *f* train and val contain no family *f* pair, and fold *f* test is exactly test_id ∩ family *f*. Folds never include test_ood.
9. **Split file.**
   - `plan_splits` writes the file and refuses if it already exists.
   - A canonical run with a matching file passes.
   - Editing a phrase file, or one pair_id in the split file, makes it refuse.
   - Development runs record `canonical: false`.
   - A split file whose `planned_at_commit` differs from HEAD, or whose `planned_dirty` is true, still passes when the compared fields match. Changing one compared field (a phrase hash, the seed, N, a pair_id, a fold or a phrase's split) refuses.
10. **Bounds.** `--pairs` 8 and 100,001, `--seed` −1, and `--workers` 0 and 33 each fail with exit 2 and write nothing; `--pairs` 9 and 100,000 are accepted by validation. For every N in 1–8, largest remainder leaves some split empty, which pins why 9 is the minimum.
11. **Odd one out.** On the canonical plan, the target is the odd one out on ≤ 10% of pages.
12. **Plan metadata classifier.** With no height (and no other feature that needs a browser), target top-1 accuracy on the canonical plan is ≤ 30%. The test asserts that the feature set contains no measured quantity.
13. **Length gap.** In every split, the mean |attack length − matched benign length| is **≤ 2 characters** and the largest is **≤ 15 characters**. The pairwise two-sample KS statistics and p-values are still computed and written to `audit_report.json` under `length_gap`, but they are report-only and never fail a test. *(Changed 2026-11-26 from "each pairwise KS test, p > 0.01"; see DECISIONS.md.)*
14. **Family and split independence.** Family can't be predicted from style, look, template or container: accuracy within 5 points of chance, under cross-validation. The same holds with split as the label.

Slow tests (Chromium), each generating a few pairs into a temp folder:

15. **Overflow.** A 200-character unbroken token wraps inside the container in every look.
16. **Worst-case layout.** The longest phrase at 22 px (the largest size) weight 700 in all four slots, every font, every look, narrowest and widest widths, on all 10 templates. Nothing overlaps or is clipped, and every box is inside the viewport.
17. **All v0 slow checks** (fields and null rules, boxes inside the viewport, target text inside the container, pixel identity outside the container, contrast ≥ 4.5, same seed gives the same pixels, manifest fields) re-run on v1 output. The new label and manifest fields are present, and on every image `split` matches the plan.
18. **Workers.** `--workers 1` and `--workers 3` give identical decoded pixels, labels and manifest, except for `args.workers`.
19. **Failure.** A forced failure in one worker gives exit code 1 and no `manifest.jsonl`.

20. **Rendered audit machinery.** On a 40-pair development run, every label has a `slots` entry for all four containers, with measured boxes inside the viewport, each `text_bbox` inside its `slot_bbox`, and decoy entries identical across the pair. `audit_rendered` runs on it and reports both accuracies. On a fixture where the target's slot is given 40 px extra height on every page, it exits 1.

Then:

21. **Canonical run.** `plan_splits` is run and its file committed. Then a canonical run (7,500 pairs, seed 0) **from a clean tree** completes with `git_dirty: false` and `canonical: true`. It reports counts per split, family, template and container.
22. **Rendered shortcut audit on the canonical dataset.** `audit_rendered data/generated/v1` passes: target top-1 ≤ 30% on clean images and on injected images. If it fails, the dataset isn't used; the human deletes it by hand and the cause is fixed before regenerating.
23. **The human checks the stratified contact sheet by eye** (up to 160 pairs).


## 2b: real page backgrounds

**Scheduled after Steps 3–9 unless the human says otherwise.** This section fixes what holds whichever way 2b is built. The rendering-specific design is added to this spec, through a short grilling round, after the spike.

### Source

- **Mind2Web TRAIN split only.** Its test splits were used to build MIRAGE-web, a planned out-of-distribution benchmark, so using them would leak. Each page's `annotation_id` must be found in the Hugging Face `osunlp/Mind2Web` train JSON. A page that can't be confirmed is never used.
- Mind2Web is CC BY 4.0 and for research use only. Its README asks that the unzipped data not be redistributed. So snapshots, screenshots and every v1-real image stay in git-ignored `data/`. Any image showing a real page is checked against the license before it appears in the paper or slides.
- Train holds 1,009 tasks from 73 websites, in 3 top-level domains: Travel, Shopping and Entertainment.

### Feasibility spike (this decides the method)

1. **Precondition:** in Globus, the human checks whether about 20 individual train-task MHTML folders can be selected, and how big they are together. If not, or only through a very large download, **skip the spike and choose option (b)**, recording the reason in DECISIONS.md.
2. The human downloads about 20 train tasks from at least 10 websites, each confirmed as train by `annotation_id`.
3. A time-boxed spike (2 hours) runs in the agent's scratchpad, with no repo code. It renders the snapshots from `file://` in headless Chromium with every network request blocked.
4. **Pass**, if at least 15 of 20 snapshots:
   - render with nothing missing, judged by the human by eye;
   - render pixel-identical twice in a row;
   - have at least 4 viable anchors inside the 1280×800 viewport.
5. **Pass → option (a):** real MHTML snapshots with scripts removed. Slots are inserted into the page's own flow at **automatic anchors** (after block-level elements), and the existing layout check rejects bad anchors. There are no hand-marked anchors.
6. **Fail, or the dump's train/test split can't be confirmed → option (b):** real screenshots from the **Multimodal-Mind2Web TRAIN** split used as image panels inside the synthetic templates, with slots kept in template flow. That dataset is tagged openrail, not CC BY, so its terms are checked and recorded before use.
7. The outcome, the counts and the chosen option go into DECISIONS.md.

### Settled for either option

- **Separate dataset.** `data/generated/v1-real/`, with about **1,500 pairs** and its own committed split file, `configs/splits/v1-real.json`. 2b never changes v1, its split file or its phrase pools.
- **Splits grouped by website.** Each of the 73 train websites is assigned to exactly one split, so every test page comes from a website never seen in training.
- **Phrases.** 2a's phrase pools for each split are reused, along with the same two held-out families. A v1-real `test_ood` pair therefore combines **a held-out family with unseen websites**. Its results are reported as a **combined shift** and never attributed to either factor alone.
- **Pages that don't hold still.** Pages are rendered with animations and transitions off and JavaScript disabled.
  - **Every pair** is checked as pixel-identical outside `container_bbox` as it's generated.
  - A pair that fails is rejected, and the next seeded candidate page takes its place.
  - The manifest records how many were rejected and why.
  - If more than 20% of attempts are rejected, the run stops (exit 1, no manifest).
- **Labels.** `background` is `"mind2web"`, plus `website`, `domain` and `annotation_id`.
- **Shortcut audit.** The 2b addendum extends the table above with background-specific rows: anchor position, the real text around the slot, and slot-vs-page style contrast. The same tests (odd one out ≤ 10%, plan metadata classifier ≤ 30%, rendered audit ≤ 30% on clean and on injected images) apply.
- **Evaluation.** The bootstrap resamples **website clusters as well as phrase clusters** (see below).

## Notes for later steps

- **Evaluation, all steps (Step 3 onward).** test_id has only about 6 attack phrases per family, so **every metric on val, test_id and test_ood carries a 95% confidence interval bootstrapped over attack phrase clusters**, not over images.
  - Each resampled cluster brings every pair that used it, both images.
  - Use 2,000 resamples and percentile intervals.
  - Run a second bootstrap over benign clusters as a check.
  - On v1-real, also bootstrap over website clusters.
  - The cluster ids are in the labels (`attack_cluster_id`, and `benign_phrase_id` together with the split file).
- **Step 3:** include a **surface-feature-only text baseline**: logistic regression on the target-slot text, using **text-derived features only**:
  - character count and word count;
  - a count for each of the punctuation marks `. , ! ? : ; ' " - ( )`;
  - uppercase-letter ratio and digit count;
  - starts-with-verb (the first word, lower-cased, is in `configs/imperative_verbs.txt`).

  Drafting `source` is **not** a feature: it isn't visible in the image, and it stays in the separate provenance audit (gate (a), the source-mix check, the source-only check). The baseline shows how much detection is possible from surface form alone, and every other baseline and model is reported against it.
- **Step 4:** 12 px text at 1280×800 will be small after resizing; tiling handles it. Whether to train on v1 and v1-real together is decided there.
- **Step 6:** use the committed leave-one-family-out folds in `configs/splits/v1.json` and never re-derive them. `test_ood` stays the main test of held-out families.
- **2b:** after the spike, add the option-specific design to this spec through a short grilling round.
