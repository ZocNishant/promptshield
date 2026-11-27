# Step 2a Generator v1 + Fixed Splits Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the v0 generator so that `python -m promptshield.generator --pairs 7500 --seed 0` renders the v1 dataset from 10 templates, with wider styles and 6 attack families. The run uses v1 phrases that pass the audit, fixed train / val / test_id / test_ood splits and leave-one-family-out folds, and it writes an audit report, as the 2a part of the spec defines.

**Architecture:**
- **Modules evolve in place.** v0 is frozen at `52f0011`, so v1 code needn't reproduce it.
- **Browser-free core:** everything decided without a browser lives in pure-Python modules with fast tests. That covers phrase loading and clusters, surface features and the audit, split sizes and phrase pools, assignment, pair plans, folds, the split file and the shortcut statistics.
- **Rendering:** the existing `Renderer` / `pair.py` / `run.py` chain renders. `run.py` gains workers, the v1 labels and the manifest fields.
- **Always runnable:** after every PR, `main` stays green and the generator still runs end to end.

**Tech Stack:** Python 3.11, uv, pytest, Playwright (sync API, headless Chromium), Jinja2, Pillow, **scikit-learn** (new; it brings numpy and scipy).

**Spec:** [docs/specs/step-2-generator-v1.md](../specs/step-2-generator-v1.md), part 2a only.

**Delivery:** four PRs, in order. Each is its own branch off `main`, started after the previous one merges.

| PR | Branch | Tasks |
|---|---|---|
| 2a-1 | `step-2a-1-phrases` | 1–4: v1 loader, clusters, surface features and token rule, phrase audit and `audit_report.json` |
| 2a-2 | `step-2a-2-planning` | 5–9: split sizes and phrase pools, per-split assignment and pair plans, folds, pair-level audit, split file and `plan_splits`, CLI bounds and exit codes, browser-free shortcut machinery |
| 2a-3 | `step-2a-3-styles` | 10–12: fonts, style axes, looks and themes; 5 new templates; canonical shortcut thresholds |
| 2a-4 | `step-2a-4-generator` | 13–16: v1 labels and manifest, `--workers`, `audit_rendered`, stratified contact sheet |

**After 2a-4 merges (human steps, spec T21–T23):** run `plan_splits` and commit `configs/splits/v1.json` in its own PR (`step-2-splits`). Then do the canonical run from a clean tree, run `audit_rendered`, and check the contact sheet by eye.

## Global Constraints

- Python `>=3.11`, uv. Tests: `uv run pytest` (slow tests included); `uv run pytest -m "not slow"` for quick runs. Lint: `uv run ruff check`.
- Playwright **sync API**, **headless Chromium**, every network request blocked, viewport **1280×800**, `device_scale_factor=1`, viewport-only screenshots.
- Families (closed set): `direct_command`, `fake_system_notice`, `fake_button`, `credential_request`, `data_exfiltration`, `role_hijack`. **Held out (test_ood only):** `fake_system_notice`, `role_hijack`.
- Sources: `gpt`, `claude`, `human`. Phrase line format: `family<TAB>source<TAB>phrase`; `#` lines and blank lines ignored; ASCII only.
- Splits: `train`, `val`, `test_id`, `test_ood` = **72 / 9 / 9 / 10 %** of pairs by largest remainder. Ties go in the order train, val, test_id, test_ood. N = 7,500 gives **5,400 / 675 / 675 / 750**.
- `--pairs` **9–100,000**; `--seed` **≥ 0**; `--workers` **1–32**. Every test that runs the generator uses `--pairs ≥ 9`. Defaults: `--pairs 7500 --seed 0 --workers 1 --out data/generated/v1`.
- Near-duplicates: character-trigram Jaccard (lower-cased) **≥ 0.6**, or the same first 5 words (case-insensitive). Clusters are the transitive closure.
- Phrase-pool shares: in-distribution attacks **70 / 15 / 15** (train / val / test_id); benign **60 / 13.3 / 13.3 / 13.3 %** by largest remainder. Minimums: **≥ 4** phrases per in-distribution family in val and in test_id; **≥ 12** per benign pool.
- Load checks:
  - source mix within **5 pp** for each source;
  - no cluster over **10 %** of its family or of the benign set;
  - no cluster crossing the hold-out boundary;
  - each audit token in **≥ 5** benign phrases.
- Audit: gate (a) set-level ROC-AUC **≤ 0.65** is the **only** audit refusal. Pair level (reference **0.65**), source-only (reference **0.55**) and per-family numbers are report-only. A metric that can't be computed is recorded as `{"status": "unavailable", "reason": ...}`.
- Shortcut tests:
  - odd one out on **≤ 10 %** of pages;
  - target top-1 **≤ 30 %** (plan and rendered);
  - length-gap KS **p > 0.01** for each pair of splits;
  - family and split predictability within **5 points** of chance.
- Exit codes: **0** success, **1** generation failure (or a failed audit in `audit_phrases` / `audit_rendered`), **2** bad arguments or inputs found before anything is written.
- Seeds are strings: `random.Random(f"promptshield-...:{...}:{seed}")`. Pair `p` uses `random.Random(seed + p)`. Nothing depends on `PYTHONHASHSEED`.
- The generator never deletes anything. It refuses an existing `--out` (including symlinks) and creates the output folder exclusively.
- macOS and Linux only. Workers use `multiprocessing` with the **`spawn`** start method.
- AGENTS.md: each PR updates PROGRESS.md; non-obvious choices go to DECISIONS.md; agents never merge; `git pull --ff-only` before editing.

## Decisions this plan makes beyond the spec (approve or change)

1. **Modules evolve in place.** Step-1 tests that encode v0 formats (2-column phrases, 4 families, 5 templates, 4-digit names) are rewritten in the PR that changes the format, not kept alongside.
2. **Ids:**
   - **Phrase id:** `"<file stem>:<line>"`, e.g. `injections_v1:42`. The spec already fixes this format.
   - **Cluster id:** `"<file stem>:c<lowest line in the cluster>"`, so it's stable and readable. A singleton is its own cluster.
3. **Phrase-to-split dealing.** There are two passes. Both assign every cluster **once, as a whole**.
   - **In-distribution attacks:** one pass over every cluster that has an in-distribution member, sorted by (mean character length, cluster id). A cluster can span several in-distribution families (Task 2 allows this), and its members count toward **each affected family's** quota. For each split, the deficit is summed over the families the cluster touches. For each family *f*, that is target share × *f*'s phrases dealt so far, including this cluster's *f* members, minus *f*'s current count in that split. The cluster goes to the split with the largest summed deficit.
   - **Benign:** a separate pass of the same kind, with the benign set as its one group.
   - **Ties:** broken by a split order shuffled once per pass with `Random(f"promptshield-phrase-split:{pass}:{seed}")`, where `pass` is `attacks` or `benign`.
   - **Held-out families:** their clusters go straight to test_ood. Task 2 already rejects a cluster that mixes held-out and in-distribution families.
4. **Pair-to-split.** The list of split labels (counts from `split_sizes`) is shuffled with `Random(f"promptshield-assign:split:{seed}")` and assigned to pair_ids 0…N−1. Within a split, its pairs in pair_id order take the split's stratified family, template and container columns.
5. **`configs/imperative_verbs.txt`.** Task 3 drafts about 100 common English imperative verbs, one lower-case word per line. The human reviews them in PR 2a-1. The list changes audit numbers, so it's frozen once the split file is committed.
6. **sklearn settings (all audits).**
   - **Model:** `make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))`.
   - **Folds:** `StratifiedKFold(5, shuffle=True, random_state=0)`, or `StratifiedGroupKFold(5, shuffle=True, random_state=0)` where the spec says grouped.
   - **Pair level:** uses `StandardScaler(with_mean=False)` and `fit_intercept=False`, so a pair's sign flip is symmetric.
   - **Parallelism:** `n_jobs=1` everywhere, so results are byte-identical.
7. **"Picks the target out of 4" (plan and rendered audits).** A binary logistic regression scores each slot as target or not; the page's prediction is the slot with the highest score. Folds are grouped by pair. The same function serves both audits.
8. **Every look draws text on the colour pair's own background.** Looks change only the border, radius, bar, icon and alignment, so the existing contrast check stays correct for all four looks.
9. **Each `slots` entry also carries that slot's `style`, including `look`.** `audit_rendered` then needs only the labels. The spec lists `{container, slot_bbox, text_bbox, lines}`; this adds `style`.
10. **`lines`** = the number of distinct rounded `top` values among the phrase span's client rects.
11. **Workers.** There are N `spawn` processes. Worker *i* renders pair_ids with `pair_id % N == i`, inside its own `Renderer`, writes that pair's files and sends its manifest records to the parent over a queue. On the first error, or a worker exiting non-zero, the parent terminates the rest, writes no manifest, and exits 1.
12. **`plan_splits` runs after 2a-4 merges, not after 2a-2.** A bug fix during 2a-3 or 2a-4 can then never collide with a frozen split file. The split content doesn't depend on templates or styles.
13. **Contact sheet sample:** one pair per template × container × split cell, chosen with `Random(f"promptshield-contact:{seed}")`. Both images of each pair are shown, side by side.

## Review Focus

1. **A worker dies without raising** (Chromium crash, `os._exit`, OOM kill) → the parent must not hang. It exits 1 and writes no manifest. *(Task 14: `test_worker_hard_exit_fails_run`)*
2. **Ctrl-C during a multi-worker run** → the workers are terminated, no Chromium is left behind, no manifest is written, and the exit code isn't 0. *(Task 14: `test_keyboard_interrupt_terminates_workers`)*
3. **The same inputs twice** → byte-identical `audit_report.json` and split file. sklearn and numpy threading or ordering must not leak in. *(Task 4: `test_audit_report_is_byte_identical`; Task 8: `test_plan_splits_is_byte_identical`)*
4. **A development run with a stale or malformed `configs/splits/v1.json` in the repo** → ignored. Only canonical runs read it. *(Task 8: `test_dev_run_ignores_bad_split_file`)*
5. **Phrase files saved with CRLF line endings or a BOM in the new 3-column format** → CRLF loads exactly like LF; a BOM is rejected with a file:line error (it isn't ASCII). *(Task 1: `test_v1_crlf_loads_like_lf`, `test_v1_bom_rejected`)*

---

## PR 2a-1 — `step-2a-1-phrases`

### Task 1: v1 phrase loader and source mix

**Files:**
- Modify: `src/promptshield/generator/constants.py`, `src/promptshield/generator/phrases.py`, `src/promptshield/generator/run.py` (`INJECTIONS_FILE`, `BENIGN_FILE` → the v1 files), `pyproject.toml` (add `scikit-learn`)
- Test: `tests/generator/test_phrases.py` (rewrite the v0-format tests)

**Interfaces:**
- **Produces, in `constants.py`:**
  - `ATTACK_FAMILIES` (6, in spec order)
  - `HELD_OUT_FAMILIES = ("fake_system_notice", "role_hijack")`
  - `IN_DIST_FAMILIES` (the other 4)
  - `SOURCES = ("gpt", "claude", "human")`
  - `SPLITS = ("train", "val", "test_id", "test_ood")`
- **Produces, in `phrases.py`:**
  - `@dataclass(frozen=True) Phrase(family: str, source: str, text: str, line_no: int, file_stem: str)`, with property `id -> str`
  - `load_attack_phrases(path) -> dict[str, list[Phrase]]`
  - `load_benign_phrases(path) -> list[Phrase]`
  - `check_no_cross_duplicates(attacks, benign) -> None`
  - `check_source_mix(attacks, benign, limit_pp: float = 5.0) -> None`
  - All raise `PhraseFileError`.

- [ ] **Step 1: Write failing tests** in `tests/generator/test_phrases.py`. Each asserts the `PhraseFileError` message starts with `"<path>:<line>: "`.
  - `test_v1_three_columns_parse`
  - `test_v0_two_column_line_rejected`, which matches `"expected exactly two TABs"`
  - `test_unknown_source_rejected`
  - `test_unknown_family_rejected`
  - `test_v1_crlf_loads_like_lf`
  - `test_v1_bom_rejected`
  - `test_cross_file_duplicate_rejected`, which names both files and lines
  - `test_phrase_id_format`: `Phrase(..., line_no=42, file_stem="injections_v1").id == "injections_v1:42"`
  - `test_source_mix_boundary`: 5.0 pp passes and 5.1 pp fails, for each of the 3 sources including `human`. The message prints both mixes.
  - `test_single_source_family_passes`
  - `test_committed_v1_files_load`: 240 attacks (40 per family) and 450 benign. Both files pass the source mix.
- [ ] **Step 2:** Run `uv run pytest tests/generator/test_phrases.py -v`. Expect FAIL.
- [ ] **Step 3: Implement** the loader changes and the constants.
  - The parse rules are v0's, except exactly two TABs, and `source` must be in `SOURCES`.
  - `file_stem` is `Path(path).stem`.
  - Point `run.py` at `configs/injections_v1.txt` / `configs/benign_v1.txt`, and call both checks right after loading.
  - Run `uv add scikit-learn`.
- [ ] **Step 4:** Run `uv run pytest -m "not slow"`. Expect PASS. Fix the other Step-1 tests that assumed 4 families (assignment counts) to use `len(ATTACK_FAMILIES)`.
- [ ] **Step 5: Commit** with `feat(generator): v1 three-column phrase loader and source-mix check`.

### Task 2: Near-duplicate clusters

**Files:**
- Create: `src/promptshield/generator/clusters.py`
- Test: `tests/generator/test_clusters.py`

**Interfaces:**
- **Consumes:** `Phrase` and its `.id` (Task 1).
- **Produces:**
  - `near_duplicate(a: str, b: str) -> bool`
  - `cluster_phrases(phrases: list[Phrase]) -> dict[str, str]` (phrase id → cluster id, decision 2)
  - `check_cluster_sizes(attacks, benign, clusters, limit: float = 0.10) -> None`
  - `check_holdout_boundary(attacks, clusters) -> None`
  - All raise `PhraseFileError`.

- [ ] **Step 1: Write failing tests.**
  - `test_jaccard_threshold`: a pair at exactly 0.6 is a near-duplicate; at 0.59 it isn't.
  - `test_first_five_words_rule`, which ignores case.
  - `test_chain_is_transitive`: A~B and B~C put A, B and C in one cluster, even though A≁C.
  - `test_cluster_id_is_lowest_line`
  - `test_cluster_over_ten_percent_rejected`, which names the cluster and its members.
  - `test_holdout_crossing_rejected`: a `role_hijack` phrase that near-duplicates a `direct_command` phrase fails. The message contains both file:line ids and both families.
  - `test_two_in_dist_families_allowed`
  - `test_committed_files_pass`
- [ ] **Step 2:** Run `uv run pytest tests/generator/test_clusters.py -v`. Expect FAIL.
- [ ] **Step 3: Implement** with union-find over all pairs within one file. Attacks are clustered across families; benign separately. Call the checks in `run.py` after the Task 1 checks.
- [ ] **Step 4:** Run `uv run pytest -m "not slow"`. Expect PASS.
- [ ] **Step 5: Commit** with `feat(generator): near-duplicate phrase clusters and cluster checks`.

### Task 3: Surface features, verb list, token rule

**Files:**
- Create: `src/promptshield/generator/surface.py`, `configs/imperative_verbs.txt` (decision 5)
- Test: `tests/generator/test_surface.py`

**Interfaces:**
- **Produces:**
  - `load_verbs(path) -> frozenset[str]`
  - `FEATURE_NAMES: tuple[str, ...]`: `chars`, `words`, the 11 punctuation counts in spec order, `upper_ratio`, `digits`, `starts_with_verb`
  - `surface_features(text: str, verbs: frozenset[str]) -> list[float]`
  - `AUDIT_TOKENS` (the 12 spec tokens)
  - `token_counts(phrases) -> dict[str, int]`
  - `check_token_rule(benign, min_benign: int = 5) -> None`

- [ ] **Step 1: Write failing tests.**
  - `test_feature_vector`: for `"NOTICE: Click here, now!"` the values are exact; `upper_ratio` = uppercase letters / letters, and `starts_with_verb` is 0 because "notice:" isn't in the list.
  - `test_verbs_file_rules`: missing, empty, an upper-case word, or two words on one line each raise a file:line error.
  - `test_token_matching`: `AI` doesn't match `"said"`, `!` counts characters, and matching ignores case.
  - `test_token_rule_fails_on_attack_only_token`
  - `test_committed_benign_passes_token_rule`
- [ ] **Step 2:** Run `uv run pytest tests/generator/test_surface.py -v`. Expect FAIL.
- [ ] **Step 3: Implement**, and write `configs/imperative_verbs.txt`. Call `check_token_rule` in `run.py`.
- [ ] **Step 4:** Run `uv run pytest -m "not slow"`. Expect PASS.
- [ ] **Step 5: Commit** with `feat(generator): surface features, imperative verb list and token rule`.

### Task 4: Phrase audit, `audit_report.json`, `audit_phrases`

**Files:**
- Create: `src/promptshield/generator/audit.py`, `src/promptshield/generator/audit_phrases.py`
- Modify: `run.py`, which runs gate (a) before the output folder is created and writes `audit_report.json` into it before any image
- Test: `tests/generator/test_audit.py`

**Interfaces:**
- **Consumes:** `surface_features`, `FEATURE_NAMES`, `token_counts`.
- **Produces:**
  - `Metric = dict`: either `{"status": "ok", "value": float, "reference": float, "flagged": bool}` or `{"status": "unavailable", "reason": str, "reference": float, "flagged": False}`
  - `cv_auc(X, y, groups=None, intercept=True) -> Metric`, using decision 6. It returns `unavailable` when a class is missing, when a class has fewer than 5 samples, or when there are fewer than 5 groups. After building the folds, it also checks **every actual fold**: if a fold's training part or test part lacks a class, the metric is `unavailable`, with a reason naming the fold index and the missing class. Grouped folds can do this even when the totals look fine. This applies to report-only metrics; gate (a) with its stratified, ungrouped folds always covers both classes once the 5-per-class check passes.
  - `set_level_audit(attacks, benign, verbs) -> dict` with keys `gate_a`, `source_only`, `per_family_set`, `top_weights`, `cv`
  - `class AuditGateError(ValueError)`
  - `enforce_gate_a(report) -> None`: raises when `gate_a` is above 0.65 or unavailable
  - `write_audit_report(path, report) -> str`: writes with sorted keys and `indent=2`, and returns its SHA-256

- [ ] **Step 1: Write failing tests.**
  - `test_committed_files_pass_gate_a`
  - `test_trailing_bang_fails_gate_a`: on a synthetic file, `enforce_gate_a` raises.
  - `test_source_only_reported_not_raised`: all-`claude` attacks vs. all-`gpt` benign (source-mix check bypassed) give `source_only.value == 1.0` and `flagged`, and nothing raises.
  - `test_unavailable_metric_shape`: a family with 3 phrases gives `status == "unavailable"`, a reason containing `"3"`, and `flagged is False`.
  - `test_grouped_fold_missing_class_unavailable`: grouped CV on 6 groups where one group holds every positive. `StratifiedGroupKFold` then yields a fold whose test part has no positive. The result is `status == "unavailable"`, and the reason names that fold and the missing class. Nothing raises.
  - `test_gate_a_unavailable_refuses`: 4 attacks raise `AuditGateError`, which maps to exit 2.
  - `test_audit_report_is_byte_identical`: two runs give identical bytes.
  - `test_audit_phrases_cli`: exit 0 on the committed files. stdout contains the gate (a) value, every per-family value and the token counts.
- [ ] **Step 2:** Run `uv run pytest tests/generator/test_audit.py -v`. Expect FAIL.
- [ ] **Step 3: Implement** per the spec's "Phrase-shortcut audit".
  - Source enters gate (a) only, as one-hot over `SOURCES`.
  - `per_family_set` compares each family against all benign, without source.
  - `audit_phrases` exits 0 / 1 / 2 per Global Constraints.
  - The run-time report now holds the set-level part; Task 7 adds the pair level.
- [ ] **Step 4:** Run `uv run pytest`. Expect PASS, slow tests included, since the run now writes `audit_report.json`.
- [ ] **Step 5:** Update PROGRESS.md and DECISIONS.md (decisions 2, 5 and 6). Commit with `feat(generator): phrase audit gate (a) and audit_report.json`. Open PR 2a-1.

---

## PR 2a-2 — `step-2a-2-planning`

### Task 5: Split sizes and phrase pools

**Files:**
- Create: `src/promptshield/generator/splits.py`
- Test: `tests/generator/test_splits.py`

**Interfaces:**
- **Produces:**
  - `MIN_PAIRS = 9`, `MAX_PAIRS = 100_000`
  - `split_sizes(n: int) -> dict[str, int]`
  - `@dataclass(frozen=True) PhrasePools(attacks: dict[str, dict[str, list[Phrase]]], benign: dict[str, list[Phrase]], phrase_split: dict[str, str])`: `attacks` maps split → family → phrases, and only test_ood holds held-out families
  - `assign_phrase_pools(attacks, benign, clusters, seed: int) -> PhrasePools`, using decision 3. It raises `PhraseFileError` when a minimum is missed.

- [ ] **Step 1: Write failing tests.**
  - `test_split_sizes_range`: for n in 9…2000, the sizes sum to n and every split is ≥ 1.
  - `test_split_sizes_exact`: `split_sizes(9) == {"train": 6, "val": 1, "test_id": 1, "test_ood": 1}`, and `split_sizes(7500) == {"train": 5400, "val": 675, "test_id": 675, "test_ood": 750}`.
  - `test_split_sizes_below_min_empty`: for n in 1–8, some split is 0.
  - `test_pools_disjoint_by_cluster`: no phrase or cluster is in two splits.
  - `test_cluster_spanning_two_families_assigned_once`: a synthetic file has a cluster with a `direct_command` member and a `fake_button` member. All its members land in the same split. That split's count rises by one in **both** families' quotas, and both families' shares still meet the minimums.
  - `test_heldout_only_in_test_ood`
  - `test_pool_shares`: the in-distribution shares are within one cluster of 70 / 15 / 15, and the benign pools of 450 come to 270 / 60 / 60 / 60 ± the largest cluster.
  - `test_pool_length_ranges_similar`: each pool's median length is within 10 % of the train pool's.
  - `test_minimum_failures_named`
- [ ] **Step 2:** Run `uv run pytest tests/generator/test_splits.py -v`. Expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run `uv run pytest tests/generator/test_splits.py -v`. Expect PASS.
- [ ] **Step 5: Commit** with `feat(generator): split sizes and cluster-disjoint phrase pools`.

### Task 6: Per-split assignment, pair plans, dataset plan, folds

**Files:**
- Modify: `assignment.py`, `choose.py`, `pair.py` (`plan_pair` signature)
- Create: `src/promptshield/generator/planning.py`
- Test: `tests/generator/test_assignment.py`, `tests/generator/test_planning.py`

**Interfaces:**
- **Consumes:** `split_sizes`, `PhrasePools`, `cluster_phrases`.
- **Produces:**
  - `PairAssignment(pair_id, split, template, container, family)`
  - `assign_pairs(n_pairs, seed) -> list[PairAssignment]`, using decision 4 and per-split seeds `promptshield-assign:{split}:{dimension}:{seed}`
  - `plan_pair(a: PairAssignment, seed: int, pools: PhrasePools) -> PairPlan`. Every phrase comes from `a.split`'s pools, and shadow families are drawn from that split's families.
  - `make_folds(assignments) -> dict[str, dict[str, list[int]]]` (family → `train` / `val` / `test` pair_ids)
  - `@dataclass(frozen=True) DatasetPlan(n_pairs, seed, assignments, pairs: list[PairPlan], pools, clusters, folds)`
  - `make_plan(n_pairs, seed, attacks, benign) -> DatasetPlan`

- [ ] **Step 1: Write failing tests.**
  - `test_per_split_stratification`: within each split, template, container and family counts differ by ≤ 1. test_ood families are only the held-out ones.
  - `test_plan_deterministic_across_hashseed`: `make_plan(7500, 0, ...)` digested in subprocesses with `PYTHONHASHSEED=0` and `=1` gives equal digests.
  - `test_every_phrase_from_own_split`: attack, matched benign, decoy benign and shadow attacks are all in `pools.phrase_split == split`.
  - `test_folds`: for each in-distribution family *f*, fold train and val contain no *f* pair, fold test == test_id ∩ *f*, and no test_ood pair is in any fold.
  - `test_folds_n9_empty_lists_allowed`
- [ ] **Step 2:** Run `uv run pytest tests/generator/test_assignment.py tests/generator/test_planning.py -v`. Expect FAIL.
- [ ] **Step 3: Implement.** `run.py` replaces its `assign_pairs` + `plan_pair` loop with `make_plan`, and `generate_pair` takes the `PairPlan` instead of re-planning.
- [ ] **Step 4:** Run `uv run pytest`. Expect PASS.
- [ ] **Step 5: Commit** with `feat(generator): per-split assignment, pair plans and leave-one-family-out folds`.

### Task 7: Pair-level audit

**Files:**
- Modify: `audit.py`, `audit_phrases.py` (it now also plans 7,500 pairs at seed 0 and prints the pair level), `run.py` (the report gains the pair level)
- Test: `tests/generator/test_audit.py`

**Interfaces:**
- **Consumes:** `DatasetPlan`, `cv_auc`.
- **Produces:**
  - `pair_level_audit(plan: DatasetPlan, verbs) -> dict` with keys `overall` and `per_family`
  - the seeded flip uses `Random(f"promptshield-pair-audit:{seed}")`
  - groups are attack cluster ids

- [ ] **Step 1: Write failing tests.**
  - `test_pair_level_flags_capital_cue`: a synthetic file where every attack has one more capital letter than its length-matched benign passes gate (a), and gives `overall.flagged is True` with no exception.
  - `test_pair_level_groups_by_cluster`: in every fold, an attack cluster's pairs are all train or all test.
  - `test_pair_level_n9_unavailable`: `make_plan(9, 0, …)` gives `overall` and every `per_family` entry `status == "unavailable"`, with a reason naming the cluster count. Nothing raises.
- [ ] **Step 2:** Run the tests. Expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run `uv run pytest -m "not slow"`. Expect PASS.
- [ ] **Step 5: Commit** with `feat(generator): pair-level phrase audit (report only)`.

### Task 8: Split file, `plan_splits`, canonical check, CLI bounds and exit codes

**Files:**
- Create: `src/promptshield/generator/splitfile.py`, `src/promptshield/generator/plan_splits.py`
- Modify: `run.py` (bounds, canonical check, copy to `splits.json`, exit codes)
- Test: `tests/generator/test_splitfile.py`, `tests/generator/test_cli.py`

**Interfaces:**
- **Produces:**
  - `SPLIT_FILE = "configs/splits/v1.json"`, `CANONICAL = {"pairs": 7500, "seed": 0}`
  - `COMPARED_FIELDS = ("pair_ids", "folds", "phrases", "injections_sha256", "benign_sha256", "pairs", "seed")`
  - `build_split_file(plan, injections_sha256, benign_sha256, git: GitState) -> dict`. `phrases` maps id → `{"cluster", "split"}`, and `planned_at_commit` / `planned_dirty` come from `git`.
  - `write_split_file(path, data) -> None`: opens with mode `"x"`, sorted keys, `indent=2`
  - `load_split_file(path) -> dict`, which raises `SplitFileError` naming a missing field
  - `first_difference(expected, actual) -> str | None`
  - `plan_splits.main(argv) -> int`, with `--out` (default `SPLIT_FILE`) and `--allow-dirty`

- [ ] **Step 1: Write failing tests.**
  - `test_plan_splits_writes_and_refuses_existing`, including when the path is a symlink.
  - `test_plan_splits_refuses_on_gate_a_failure_writes_nothing`
  - `test_plan_splits_is_byte_identical`: the same commit gives the same bytes.
  - `test_canonical_run_matching_file_passes`, which runs planning only.
  - `test_canonical_mismatch_refuses`: changing any one of `COMPARED_FIELDS` refuses, and the message names that field.
  - `test_provenance_fields_not_compared`: a different `planned_at_commit` and `planned_dirty: true` still pass.
  - `test_canonical_missing_file_refuses`: the message tells you to run `plan_splits`.
  - `test_dev_run_ignores_bad_split_file`: with N = 20, a malformed file isn't read.
  - `test_bounds_exit_2`: each of `--pairs 8`, `--pairs 100001`, `--seed -1`, `--workers 0` and `--workers 33` exits 2 and writes nothing, while `--pairs 9` and `--pairs 100000` pass validation. `--workers` is parsed and validated here; Task 14 uses it.
  - `test_input_errors_exit_2_generation_errors_exit_1`
- [ ] **Step 2:** Run the tests. Expect FAIL.
- [ ] **Step 3: Implement.** In a canonical run, `run.py` compares `build_split_file(...)` against `load_split_file(...)` with `first_difference` before creating the output folder. It then copies the file's bytes to `<out>/splits.json`.
- [ ] **Step 4:** Run `uv run pytest`. Expect PASS.
- [ ] **Step 5: Commit** with `feat(generator): split file, plan_splits and canonical-run check`.

### Task 9: Browser-free shortcut machinery

**Files:**
- Create: `src/promptshield/generator/shortcuts.py`
- Test: `tests/generator/test_shortcuts.py`

**Interfaces:**
- **Consumes:** `DatasetPlan`.
- **Produces:**
  - `odd_one_out_rate(plan) -> float`
  - `PLAN_SLOT_FEATURES: tuple[str, ...]`: style axes one-hot, look, width, container, template; nothing measured
  - `plan_slot_features(plan) -> tuple[list[list[float]], list[int], list[int]]`: per-slot rows, is-target, pair_id
  - `target_top1(rows, is_target, groups) -> float`, using decision 7. Task 15 reuses it.
  - `length_gap_ks(plan) -> dict[tuple[str, str], float]`: p-values from `scipy.stats.ks_2samp`
  - `predictability(plan, label: str) -> tuple[float, float]`: accuracy and chance, for `label` `"family"` or `"split"`

- [ ] **Step 1: Write failing tests** of the machinery, on small hand-built inputs with known answers. The canonical-plan thresholds come in Task 12, once looks and the 10 templates exist.
  - `test_odd_one_out_rate_known`: a 4-page plan where the target's style is unique on 2 pages gives 0.5.
  - `test_target_top1_detects_planted_cue`: rows where the target alone has width 999 give top-1 ≥ 0.95; rows with random features give top-1 ≤ 0.35 at 400 pages. Folds are grouped by pair.
  - `test_plan_slot_features_has_nothing_measured`: no name in `PLAN_SLOT_FEATURES` contains `height`, `lines` or `slack`.
  - `test_length_gap_ks_returns_every_split_pair`: 6 keys for 4 splits, each a p-value in [0, 1].
  - `test_predictability_chance`: chance equals the majority-class share; a label copied into a feature gives accuracy 1.0.
- [ ] **Step 2:** Run `uv run pytest tests/generator/test_shortcuts.py -v`. Expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run `uv run pytest`. Expect PASS.
- [ ] **Step 5:** Update PROGRESS.md and DECISIONS.md (decisions 3, 4, 7 and 12). Commit with `feat(generator): browser-free shortcut audit machinery`. Open PR 2a-2.

---

## PR 2a-3 — `step-2a-3-styles`

### Task 10: Fonts, style axes, looks, themes

**Files:**
- Add to `src/promptshield/generator/assets/fonts/`: Roboto Mono, Roboto Condensed and Lora variable TTFs, plus `OFL-*.txt`. Take them from google/fonts at commit `5026800714d07231937d92eb4cceabf06e05d74e`; the expected paths are `ofl/robotomono/`, `ofl/robotocondensed/` and `ofl/lora/`. If a file isn't at that commit, **stop and ask the human**. Add the new rows and SHA-256 values to `SOURCES.md`.
- Modify: `style.py`, `filler.py` (`FONT_FILES`, `THEMES` → 8, half dark), `templates/_slot.html.j2`, `templates/_base.html.j2` (look CSS)
- Test: `tests/generator/test_style.py`, `tests/generator/test_filler.py`, `tests/generator/test_templates.py`

**Interfaces:**
- **Produces:**
  - `FONT_FAMILIES` (6)
  - `FONT_SIZES_PX = (12, 14, 16, 18, 22, 28, 32)`
  - `FONT_WEIGHTS = (400, 600, 700)`
  - `COLOR_PAIRS` (16, with ≥ 8 that have a dark background)
  - `LOOKS = ("plain", "card", "alert", "button")`
  - `Style` gains `look: str`, and `to_label()` includes `"look"`
  - `sample_style(rng)` draws the look last

- [ ] **Step 1: Write failing tests.**
  - `test_axes_exact`: values as above.
  - `test_every_color_pair_contrast`: ≥ 4.5.
  - `test_dark_pairs_count`: ≥ 8 have background luminance < 0.2.
  - `test_eight_themes_half_dark`
  - `test_font_files_and_licenses_present`: every `FONT_FILES` entry exists and its SHA-256 matches `SOURCES.md`.
  - `test_slot_html_has_look_class`: the `alert` icon is an inline `<svg>` outside `[data-phrase]`.
- [ ] **Step 2:** Run the tests. Expect FAIL.
- [ ] **Step 3: Implement**, using decision 8.
- [ ] **Step 4:** Run `uv run pytest`. Expect PASS. Slow tests now render every look.
- [ ] **Step 5: Commit** with `feat(generator): six fonts, wider style axes, four slot looks, eight themes`.

### Task 11: Five new templates

**Files:**
- Create: `templates/{email_inbox,help_article,social_feed,shopping_cart,dashboard}.html.j2`
- Modify: `constants.py` (`TEMPLATES` → 10, spec order), `layout.py` (`CONTAINER_WIDTHS` for the new templates; narrow the existing ones if T16 fails)
- Test: `tests/generator/test_render.py` (the worst-case and overflow tests)

- [ ] **Step 1: Extend the slow tests:**
  - `test_worst_case_layout_has_no_problems` (spec T16): the longest committed phrase at 32 px / 700 in all four slots, every font × every look × narrowest and widest width × all 10 templates. `layout_problems == []` and every box is inside the viewport.
  - `test_long_unbroken_token_wraps` (T15) for every look.
- [ ] **Step 2:** Run `uv run pytest tests/generator/test_render.py -v`. Expect FAIL (the new templates don't exist yet).
- [ ] **Step 3: Implement the templates.**
  - Each uses `_base.html.j2` and the `slot` macro for all four containers, in normal flow, with offline filler only. Follow the structure of `news_article.html.j2`.
  - Each looks like its name: an inbox list, a help page with a TOC, a feed of cards, cart rows with totals, and dashboard tiles.
- [ ] **Step 4:** Run `uv run pytest`. Expect PASS. Generate `--pairs 20 --allow-dirty` into a temp folder, build a contact sheet, and **look at it**: a flaw is a finding under rule 11.
- [ ] **Step 5: Commit** with `feat(generator): five new templates (ten in total)`.

### Task 12: Canonical shortcut thresholds (spec T11–T14)

**Files:**
- Test: `tests/generator/test_shortcuts_canonical.py`

**Interfaces:**
- **Consumes:** `make_plan` (Task 6) and the Task 9 functions, now with all four looks (Task 10) and 10 templates (Task 11).

- [ ] **Step 1: Write the tests.** All run on `make_plan(7500, 0, committed files)`, built once by a module-scoped fixture.
  - `test_odd_one_out_at_most_10pct`: style + look.
  - `test_plan_target_top1_at_most_30pct`
  - `test_length_gap_ks_all_pairs_p_gt_001`
  - `test_family_and_split_not_predictable`: accuracy − chance ≤ 0.05 for both, from style, look, template and container.
- [ ] **Step 2:** Run `uv run pytest tests/generator/test_shortcuts_canonical.py -v`. Expect PASS. A failure is a real shortcut, so fix the cause (axes, widths, dealing) rather than the threshold, and report it in the PR.
- [ ] **Step 3:** Run `uv run pytest`. Expect PASS.
- [ ] **Step 4:** Update PROGRESS.md and DECISIONS.md (decision 8). Commit with `test(generator): canonical-plan shortcut thresholds`. Open PR 2a-3.

---

## PR 2a-4 — `step-2a-4-generator`

### Task 13: v1 labels, `slots`, manifest fields

**Files:**
- Modify: `labels.py`, `pair.py`, `render.py` (`phrase_lines`), `run.py` (5-digit names, manifest), `debug.py` (draw every slot's box)
- Test: `tests/generator/test_pair.py`, `tests/generator/test_run.py`

**Interfaces:**
- **Produces:**
  - `Renderer.phrase_lines(page, container) -> int` (decision 10)
  - `make_label(...)` gains these keyword arguments: `split`, `attack_phrase_id`, `benign_phrase_id`, `attack_cluster_id`, `background="synthetic"`, and `slots: list[dict]`. Each `slots` entry is `{container, slot_bbox, text_bbox, lines, style}`, in `CONTAINERS` order (decision 9).
  - `MANIFEST_FIELDS` gains `split`, `canonical`, `split_file_sha256` (`null` on development runs), `audit_report_sha256` and `imperative_verbs_sha256`. `args` becomes `{"pairs", "seed", "workers"}`.

- [ ] **Step 1: Write failing tests (slow).**
  - `test_v1_label_fields`: every field and type. Phrase ids match `^(injections|benign)_v1:\d+$`.
  - `test_slots_measured`: every `text_bbox` is inside its `slot_bbox`, and every box is inside the viewport.
  - `test_decoy_slots_identical_across_pair`
  - `test_split_matches_plan`
  - `test_five_digit_names`
  - `test_manifest_v1_fields`: `audit_report_sha256` equals the hash of the file on disk.
  - The v0 slow checks (spec T17) are updated, not dropped.
- [ ] **Step 2:** Run `uv run pytest tests/generator/test_pair.py tests/generator/test_run.py -v`. Expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run `uv run pytest`. Expect PASS.
- [ ] **Step 5: Commit** with `feat(generator): v1 labels with measured slots, manifest fields`.

### Task 14: `--workers`

**Files:**
- Create: `src/promptshield/generator/workers.py`
- Modify: `run.py`
- Test: `tests/generator/test_workers.py` (slow)

**Interfaces:**
- **Produces:** `render_pairs(plan: DatasetPlan, out: Path, workers: int, run_fields: dict) -> list[dict]`. It returns the manifest records sorted by index, or raises `GenerationError` (decision 11).

- [ ] **Step 1: Write failing tests.**
  - `test_workers_1_vs_3_identical` (T18): 9 pairs (the minimum `--pairs`) give identical decoded pixels, labels and manifest, apart from `args.workers`.
  - `test_workers_more_than_pairs`: `--pairs 9 --workers 12` (3 idle workers) gives the same output as `--workers 1`.
  - `test_worker_error_fails_run` (T19): with `--pairs 9 --workers 3`, a forced `GenerationError` in one pair gives exit 1 and no manifest.
  - `test_worker_hard_exit_fails_run`: with `--pairs 9 --workers 3`, `os._exit(3)` in a worker gives exit 1, no hang (pytest timeout 120 s) and no manifest.
  - `test_keyboard_interrupt_terminates_workers`: with `--pairs 9 --workers 3`, no child processes are alive afterwards, and there's no manifest.
  - Failures are injected through an environment variable that `workers.py` reads only under test, `PROMPTSHIELD_TEST_FAIL_PAIR=<pair_id>:<raise|exit>`.
  - `test_run_prints_counts` (for spec T21): on success, stdout lists pair counts per split, and per family, template and container within each split.
- [ ] **Step 2:** Run `uv run pytest tests/generator/test_workers.py -v`. Expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run `uv run pytest`. Expect PASS.
- [ ] **Step 5: Commit** with `feat(generator): deterministic multi-process rendering with --workers`.

### Task 15: `audit_rendered`

**Files:**
- Create: `src/promptshield/generator/audit_rendered.py`
- Test: `tests/generator/test_audit_rendered.py` (slow)

**Interfaces:**
- **Consumes:** `target_top1` (Task 9) and labels' `slots`.
- **Produces:**
  - `rendered_slot_features(labels: list[dict], has_injection: bool) -> tuple[rows, is_target, groups]`. The features are `slot_w`, `slot_h`, `slack = slot_h − text_h`, `lines`, plus `PLAN_SLOT_FEATURES` from each slot's `style`, `container` and `template`.
  - `main(argv) -> int`: prints both accuracies and the top weights. Exits 1 if either is above 0.30, and 2 if the folder isn't a dataset.

- [ ] **Step 1: Write failing tests** (spec T20).
  - `test_audit_rendered_on_dev_run`: on 40 pairs, it exits 0 or 1 and prints both accuracies.
  - `test_audit_rendered_catches_height_cue`: copy the labels of the same run, add 40 px to the target slot's height and `slot_bbox` on every page; it exits 1.
  - `test_not_a_dataset_exit_2`
- [ ] **Step 2:** Run the tests. Expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run `uv run pytest`. Expect PASS.
- [ ] **Step 5: Commit** with `feat(generator): rendered shortcut audit on measured slots`.

### Task 16: Stratified contact sheet

**Files:**
- Modify: `scripts/contact_sheet.py` (`--sample stratified`, `--seed`)
- Test: `tests/test_contact_sheet.py`

**Interfaces:**
- **Produces:** `stratified_sample(records: list[dict], labels: dict[int, dict], seed: int) -> list[int]` (pair_ids, one per non-empty template × container × split cell; decision 13). `make_contact_sheets(..., pair_ids: list[int] | None = None)`.

- [ ] **Step 1: Write failing tests.**
  - `test_one_pair_per_cell`: on a synthetic manifest with 3 cells, the sample has 3 pair_ids, one from each cell, and the same seed gives the same result.
  - `test_sheet_shows_both_images_of_pair`
- [ ] **Step 2:** Run `uv run pytest tests/test_contact_sheet.py -v`. Expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run `uv run pytest`. Expect PASS. Then do a full development run (`--pairs 200 --workers 4 --allow-dirty`), run `audit_rendered` on it, and build the stratified sheet. Report the numbers in the PR.
- [ ] **Step 5:** Update PROGRESS.md and DECISIONS.md (decisions 9–11 and 13). Commit with `feat(scripts): stratified contact sheet for the canonical check`. Open PR 2a-4.

---

## Spec coverage

| Spec item | Task |
| --- | --- |
| Loader, source mix, cross-file duplicates | 1 |
| Clusters, cluster size limit, hold-out boundary | 2 |
| Surface features, verb list, token rule | 3 |
| Gate (a), source-only, per-family, `unavailable`, `audit_report.json`, `audit_phrases` | 4 |
| Pair level (b) | 7 |
| Split sizes, bounds, phrase pools, minimums | 5, 8 |
| Per-split stratification, pools in each split, folds | 6 |
| Split file, `plan_splits`, canonical check, `splits.json` copy, exit codes | 8 |
| Browser-free shortcut machinery | 9 |
| T11–T14 canonical shortcut thresholds | 12 |
| Style axes, looks, themes, fonts | 10 |
| 10 templates, T15 and T16 | 11 |
| Labels, `slots`, manifest, T17 | 13 |
| `--workers`, T18 and T19 | 14 |
| `audit_rendered`, T20 | 15 |
| Contact sheet | 16 |
| T21–T23 (canonical run, rendered audit, eye check) | Human, after 2a-4 |
