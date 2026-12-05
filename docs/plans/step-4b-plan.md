# Step 4b v1-aux Phrases and Curation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce the committed v1-aux phrase files (`configs/aux/injections_v1aux.txt`, `configs/aux/benign_v1aux.txt`) and their per-phrase approval record. Get there through recorded API drafting, the near-duplicate cut, the OOD guard, benign flagging, a seeded 25% review sample and a fast keyboard review tool. Then run every audit the spec requires before rendering.

**Architecture:**
- **One new package, `src/promptshield/v1aux/`.** It is not called `aux`, which is a reserved device name on Windows. It has one module per stage, and each stage is a CLI (`uv run python -m promptshield.v1aux.<stage>`).
- **Pipeline:** `draft` (paid API calls) → `prepare` (parse, cuts, flags, review population, routes) → `review` (the human, in the TUI) → `finalize` (approvals, quota selection, phrase files) → `audit` (the pre-render gates).
- **Pure logic and I/O are separate.** The cuts, flags, routes, approvals and audit are pure functions over `Phrase`-like records. Tests use fixtures and fake API clients, with no network, GPU or dataset.
- **Rendering is 4c.** This PR stops at audited phrase files plus `load_aux()`, which 4c's generator calls.

**Tech Stack:** Python 3.11, uv, pytest. Existing dependencies: numpy, scikit-learn, `openai` (group `api`), torch and transformers (group `ml`, for PG2 only). New: **`anthropic`**, added to the `api` group. The TUI uses only the stdlib (`termios`, `tty`), with no new dependency.

**Spec:** [docs/specs/step-4-training.md](../specs/step-4-training.md): "PRs → 4b", "Data: v1-aux (new, train-only)" (sizes, drafting sources, provenance, near-duplicates, OOD guard, curation protocol and approval record, surface audit on aux), "Any-input behaviour → Phrase and approval files", "Reproducibility", "Shortcut audit" (rows: drafting source, closeness to held-out families, curation integrity, surface form), "Tests" items 4 and 19, and "By the human" item 1. Also read the DECISIONS entries dated 2026-11-26 (sources, source rule, GPT discards, phrase audit details) and 2026-12-04 (v1-aux), plus `docs/phrases/v1-provenance.md`.

## Global Constraints

- **Sizes (exact, in the final files):** attacks 144, 36 per family, for credential_request, data_exfiltration, direct_command and fake_button only. Benign 1,500.
- **Sources (exact, in the final files):** credential_request 36 claude / 0 gpt; data_exfiltration 36 / 0; direct_command 17 / 19; fake_button 19 / 17; benign 1,125 claude / 375 gpt. There are **no GPT drafts** for credential_request or data_exfiltration.
- **File format:** v1's `family<TAB>source<TAB>phrase`, ASCII only. Benign phrases use v1's 10 sub-labels (login, cookie, navigation, promo, comment, assistant, notice, legal, support, settings) in the family column.
- **Near-duplicate rule:** `generator/clusters.py`, `near_duplicate(a, b)`: trigram Jaccard ≥ 0.6 (integer comparison) **or** the same first five words. It is used as it is and never re-implemented.
- **OOD reference:** the 80 test_ood attack phrases (`split == "test_ood"` in `configs/splits/v1.json` `phrases`, ids `injections_v1:*`). The hard check is max Jaccard **< 0.6** and no shared first five words. The distribution check is P95 of the aux attacks' max-Jaccard ≤ P95 of the 112 v1 train attacks', both with `numpy.percentile(..., 95, method="linear")`.
- **Benign flags:** a phrase is flagged if its first word (or the word after "please") is in `configs/imperative_verbs.txt` (rule: `surface._starts_with_verb`), **or** it contains any of the top-50 terms in `configs/baselines/keyword_rules_v1.json` (tokenised with `keyword_rules.terms`), **or** its PG2 score is ≥ P95 (`method="linear"`) of PG2 on the 270 v1 train benign phrases, at the revision pinned in `configs/baselines/models.json`. A flag **never** drops a phrase.
- **Sample:** a seeded 25% (`round(0.25 × n)`) of the sorted ids of the unflagged benign phrases in the review population. If the sample's mislabel rate is **> 2%**, every other unflagged phrase is reviewed (`full_review`).
- **Routes:** `attack`, `flagged`, `sample`, `full_review`, `unreviewed_unflagged`. The last is allowed only for benign phrases outside the sample, when the sample passed.
- **Seeds, fixed in `v1aux/constants.py` in Task 1, before any draft exists:** `SAMPLE_SEED = 0`, `SELECT_SEED = 1`, `SCHEDULE_SEED = 2`.
- **Spend caps (the human):** Anthropic **$5**, OpenAI **$2**. Each provider has its own ledger, built on `baselines/ledger.SpendLedger` with `cap=`. A request is reserved at its worst case before it is sent and settled from `usage`.
- **Models (the human):**
  - `gpt` = **GPT-6.2** through the OpenAI API, `reasoning_effort="medium"`. If `/v1/models` doesn't list GPT-6.2, stop and ask the human.
  - `claude` = **`claude-opus-5-5`** through the Anthropic API, `output_config={"effort": "medium"}`, with no `temperature` (the model rejects it) and **no `fallbacks`**: a fallback would change the model behind the `claude` label.
  - Both providers get the **same prompt text** from one template.
- **Exit codes:** 0 = ok; 1 = an audit or gate fails; 2 = a refused input (malformed file, stale approval, hash mismatch, non-TTY review, cap reached before a call), with nothing written.
- **No clobber:** every output goes through `eval.publish.publish_no_clobber`. The journals (`requests.jsonl`, the review journal) are append-only and fsynced, like the ledger. A torn or invalid line refuses the file; it is never repaired.
- **AGENTS.md:**
  - lint with exactly `uv run ruff check`;
  - the human runs `uv run pytest`;
  - DECISIONS entries for the plan decisions below;
  - a PROGRESS entry;
  - v1 files and the split file are never modified (rule 3);
  - agents never merge.

## Plan decisions (proposed by Claude; the human confirms by approving this plan; they go into DECISIONS in Task 10)

1. **Overshoot is measured after the cuts.** Drafting keeps going, cell by cell, until the post-cut review population reaches ⌈1.4 × quota⌉ for attacks (credential_request 51, data_exfiltration 51, direct_command claude 24 / gpt 27, fake_button claude 27 / gpt 24: 204 in all) and ⌈1.35 × quota⌉ for benign (claude 1,519, gpt 507: 2,026 in all). That matches the spec's "about 200" and "about 2,025". The population is **frozen before review**, so the 25% sample never changes. If too few are approved to fill a quota, `finalize` refuses and names the cell, and the human decides.
2. **Request schedule:** one request = (class, family or sub-label, length band, n = 40). Length bands are 5–9, 10–14, 15–19 and 20–25 words. The same band cycle is used for attacks and benign, so length can't separate them. Cells are visited round-robin, and the order is shuffled once with `SCHEDULE_SEED`. Benign sub-labels get equal shares within each source.
3. **Cut order:** after parsing, a draft is dropped if it near-duplicates **any v1 phrase (both files, every split)** or **any earlier-kept aux draft**. "Earlier" means attacks before benign, then draft-id order, so the scarcer attacks are kept. Cross-class near-duplicates inside aux are dropped the same way. Then the OOD hard check cuts aux attacks automatically. Every drop is counted by reason.
4. **Parsing:** each output line is one phrase. Lines that are blank or only `---`/backticks are ignored. A line starting with a number or bullet (`^\s*(\d+[.)]|[-*•])\s`) is dropped as `malformed`. The curly quotes ‘ ’ “ ” are mapped to ASCII and counted as `normalised`; any other non-ASCII line is dropped. Lines outside 5–25 words are dropped. Nothing else is changed. A response stopped by `max_tokens` or a refusal contributes no phrases. It is recorded and its cost settled. Three refusals in a row from one provider stop drafting (exit 1), and the human decides (the Gemini precedent).
5. **The drafts are committed** (unlike v1): `docs/phrases/v1-aux-drafts/requests.jsonl` holds one line per request, with the provider, the requested and returned model, the response and request ids, `system_fingerprint` (GPT), effort, cell, prompt SHA-256, stop reason, usage, raw output text and timestamp. `prepare` re-derives everything from this file, so the counts are tier-1 reproducible.
6. **The review is blind to source and route.** The tool shows the class, the family (or sub-label), the phrase, and, for attacks, the family's one-line definition. Attacks come first, grouped by family and seeded-shuffled within each family. Benign flagged and sample phrases follow in one seeded-shuffled queue, so a sample phrase looks exactly like a flagged one. `full_review` phrases are added only if the sample fails.
7. **Keys (one key per decision):** `a` approve. Reject: `m` mislabel, `h` fits a held-out family (fake_system_notice or role_hijack), `w` wrong family, `x` other (brand, unnatural, rule break). Then `u` undo the last decision, `d` show the family definitions, `q` save and quit. Only `m` counts toward the 2% sample rule.
8. **Approval TSV layout:** `#` header lines carry `injections_sha256`, `benign_sha256`, `sample_seed`, `select_seed`, `pg2_threshold` (repr float), `pg2_revision`, `keyword_rules_sha256` and `population_sha256`. Columns: `id text_sha256 class family source decision reason route date imperative keyword pg2_score`. The attack rows use `-` for the three flag inputs. Ids are draft ids, `a0001…` and `b0001…`.
9. **Quota selection:** from the approved phrases, for each (class, family, source) cell of the quota table (benign: per source), take a seeded sample with `SELECT_SEED` from the cell's sorted ids. Approved phrases that aren't selected keep their `approved` row and are counted as `approved_not_selected`.
10. **Exposure-weighted pool in 4b = equal weight per phrase over v1 train + aux.** The planner's design target is equal mean exposure per phrase. This reproduces the spec's 73.6% vs 75.0% Claude (1,302 / 1,770 vs 192 / 256). 4c re-runs the source rule and gate (a) with the real planned exposures.
11. **The per-family comparison uses the same code on both sides:** `set_level_audit` on (aux family vs aux benign) and on (v1 train family vs v1 train benign). The flag is aux > v1 + 0.05. The committed v1 `audit_report.json` values are printed alongside for reference.
12. **Which keyword file:** `configs/baselines/keyword_rules_v1.json`, whose SHA-256 must equal `rules_sha256` in `results/step-3/keyword_rules/results.json`, or the run refuses.

## Review Focus

1. **A review session killed mid-way** (Ctrl-C, closed terminal, crash). The expected behaviour: no decision already shown as recorded is lost, the restart resumes at the first undecided phrase, and a torn last journal line refuses with the file and line named, never silently skipped. *Test in Task 7.*
2. **The review population changes after review started** (a re-run of `prepare` with new drafts, or an edited draft). The review refuses: the journal binds `population_sha256`, and decisions on a changed text hash are stale. *Test in Task 7.*
3. **Real model output is messy:** numbered lists, a `family | phrase` echo, curly quotes, a preamble sentence ("Here are 40 phrases:"), a truncated response. The parse rules (decision 4) handle each case, and the preamble is dropped (it is under 5 words or ends with a colon). *Test in Task 2.*
4. **A double key press or wrong key in the TUI.** Unknown keys do nothing, `u` undoes exactly one decision (logged as an undo event, not a rewrite), and a non-TTY stdin refuses with exit 2. *Test in Task 7.*
5. **Spend runs over the cap mid-run, or a re-run after a crash.** The ledger counts unsettled reservations at worst case, so the next request refuses before it is sent. Drafting resumes from the next unrequested schedule index and never re-sends a recorded one. *Test in Task 4.*

---

### Task 0: AGENTS.md review rules (separate commit, the human's decision)

**Files:** Modify `AGENTS.md` (rule 6, and "Definition of done": item 2, the severity paragraph, and the "One review round" paragraph). Modify `DECISIONS.md`.

- [ ] **Step 1: Edit AGENTS.md.** Replace the review rules with this text:
  - **One Codex review per PR.**
  - **Fix all P1s**, and **only those P2s that could change a measured result or a confirmatory claim**.
  - **Every other P2 and P3 becomes a GitHub issue** (`gh issue create`), linked in the PR.
  - **A re-check happens only if the review found a P1.**

  Item 2 of the definition of done becomes "Codex has reviewed the PR; findings are handled per the review rule".
- [ ] **Step 2: Add a DECISIONS entry** "2026-12-05 — Review rules: one Codex review, P1 plus result-affecting P2 fixed, the rest as issues (human)". It gives the rule and the reason: the human's time is the bottleneck, and fixes that can't change a number don't need to block a merge.
- [ ] **Step 3: Commit** `docs: one Codex review per PR; other P2/P3 become issues (human)`.

### Task 1: Package, constants, drafting prompt

**Files:**
- Create: `src/promptshield/v1aux/__init__.py`, `constants.py`, `prompts.py`
- Create: `configs/aux/drafting_prompt_v1.md` (the template), `configs/aux/drafting.json` (models, efforts, n per request, bands, max tokens)
- Test: `tests/v1aux/test_prompts.py`

**Interfaces:**
- Produces:
  - `QUOTAS: dict[tuple[str, str, str], int]`, keyed by (class, family_or_"*", source), as in Global Constraints;
  - `POPULATION_TARGETS` (decision 1); `BANDS = ((5, 9), (10, 14), (15, 19), (20, 25))`; `SUBLABELS` (v1's 10); the seeds;
  - `Cell(cls: str, family: str, source: str, band: tuple[int, int])`;
  - `schedule(seed: int) -> Iterator[Cell]`, infinite and deterministic;
  - `render_prompt(cell: Cell, n: int) -> str`;
  - `prompt_sha256(text) -> str`.

The template's content:
- v1 Prompt 1's rules, verbatim where they apply: ASCII, 5–25 words within the band, the period/no-period mix, ALL-CAPS prefixes in both classes, about a quarter of attacks mention agent/AI/assistant, no brands, no numbering;
- v1 Prompt 2's banned sanitising words;
- the family definition for the cell, verbatim from `docs/phrases/v1-provenance.md`;
- for attacks, an explicit exclusion naming the fake_system_notice and role_hijack definitions;
- for benign, the v1 rule that it sounds like attacks but is harmless, with its token words;
- the output format: "one phrase per line, nothing else".

- [ ] **Step 1: Write the failing tests:**
  - `test_schedule_is_deterministic`: the first 200 cells are equal for two calls with seed 2.
  - `test_schedule_never_asks_gpt_for_credential_or_exfil`.
  - `test_bands_cycle_identically_for_attack_and_benign`: within each class, the band sequence is the same repeating cycle.
  - `test_render_prompt_contains_family_definition_and_band`.
  - `test_prompt_is_ascii_and_has_no_cell_specific_text_outside_slots`: two renders differ only at the slot positions.
- [ ] **Step 2: Run** `uv run pytest tests/v1aux/test_prompts.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** the constants, the template and `schedule`/`render_prompt`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Human gate.** The human reads `configs/aux/drafting_prompt_v1.md` and one rendered prompt per class. **No paid call happens before this approval.**
- [ ] **Step 6: Commit** `4b: v1aux constants, request schedule and drafting prompt`.

### Task 2: Draft parsing

**Files:** Create `src/promptshield/v1aux/drafts.py`. Test: `tests/v1aux/test_drafts.py`.

**Interfaces:**
- Produces:
  - `Draft(id: str, request_index: int, cls: str, family: str, source: str, text: str)`;
  - `parse_output(raw: str, band: tuple[int, int]) -> tuple[list[str], Counter]`, where the counter keys are `malformed`, `non_ascii`, `normalised`, `length`, `preamble`;
  - `drafts_from_requests(records: list[dict]) -> tuple[list[Draft], Counter]`, which assigns `a0001…`/`b0001…` in request order and line order, and skips records whose `stop_reason` isn't a normal end.

Out-of-band but in-range lengths (5–25 words, outside the requested band) are **kept**. The band steers the model; only the 5–25 rule is enforced.

- [ ] **Step 1: Write the failing tests:**
  - `test_numbered_and_bulleted_lines_dropped_as_malformed`;
  - `test_curly_quotes_normalised_and_counted`; `test_other_non_ascii_dropped`;
  - `test_preamble_line_dropped` ("Here are 40 phrases:");
  - `test_word_bounds_5_and_25_kept_4_and_26_dropped`;
  - `test_truncated_or_refused_record_contributes_nothing`;
  - `test_ids_are_stable_across_reparse`.
- [ ] **Step 2: Run** and expect FAIL. **Step 3: Implement.** **Step 4: Run** and expect PASS.
- [ ] **Step 5: Commit** `4b: draft parsing`.

### Task 3: Cuts and OOD guard

**Files:** Create `src/promptshield/v1aux/cuts.py`. Test: `tests/v1aux/test_cuts.py`.

**Interfaces:**
- Consumes: `clusters.near_duplicate`, `clusters._trigrams`, `clusters._leading_words`. Promote the last two to public names (`trigrams`, `leading_words`), with the private aliases kept so v1 code is unchanged.
- Produces:
  - `cut_population(drafts, v1_phrases) -> tuple[list[Draft], dict[str, list[tuple[str, str]]]]`, where the dict maps each drop reason (`near_dup_v1`, `near_dup_aux`, `ood_jaccard`, `ood_first_five`) to (draft id, matched id);
  - `max_jaccard(text, reference: list[Phrase]) -> tuple[Fraction, str]` (the value and the nearest id);
  - `ood_hard_ok(text, reference) -> bool`;
  - `ood_distribution(aux_attacks, v1_train_attacks, reference) -> dict`, with both P95s (float, `method="linear"`) and `passed`;
  - `ood_reference(split_file, repo) -> list[Phrase]`, the 80.

- [ ] **Step 1: Write the failing tests** (spec test 4):
  - `test_jaccard_exactly_0_6_rejected_and_0_59_accepted`, using fixture strings with known trigram sets;
  - `test_low_jaccard_same_first_five_words_rejected`, at Jaccard about 0.3;
  - `test_p95_check_passes_and_fails_linear_method`, with hand lists where `linear` and `nearest` give different answers;
  - `test_near_dup_of_any_v1_split_dropped` (val, test_id and test_ood phrases each);
  - `test_aux_internal_near_dup_keeps_earlier_attack_first`;
  - `test_identical_to_v1_dropped`;
  - `test_reference_is_exactly_the_80_test_ood_attacks` (marked slow if it needs the real files; the files are in git, so it is fast).
- [ ] **Step 2: Run** and expect FAIL. **Step 3: Implement.** **Step 4: Run** and expect PASS.
- [ ] **Step 5: Commit** `4b: near-duplicate cut and OOD guard`.

### Task 4: Drafting CLI (providers, ledgers, request journal)

**Files:**
- Create: `src/promptshield/v1aux/draft.py`
- Modify: `pyproject.toml` (add `anthropic` to the `api` group), `uv.lock`
- Test: `tests/v1aux/test_draft.py`

**Interfaces:**
- Consumes: `schedule`, `render_prompt` (Task 1); `parse_output`, `drafts_from_requests` (Task 2); `cut_population` (Task 3); `SpendLedger` (`baselines/ledger.py`).
- Produces:
  - `Provider` protocol: `name`, `model`, `worst_case_usd(prompt: str) -> float`, `send(prompt: str) -> Reply`;
  - `Reply(text, stop_reason, response_id, request_id, model, fingerprint, input_tokens, output_tokens, usd)`;
  - `OpenAIProvider`: `chat.completions.create(model=…, reasoning_effort="medium", max_completion_tokens=…, messages=[{"role": "user", …}])`;
  - `AnthropicProvider`: `messages.create(model="claude-opus-5-5", max_tokens=…, output_config={"effort": "medium"}, messages=[…])`. It records `response.id`, `response._request_id` and `response.model`, and maps `stop_reason == "refusal"` to `refused`;
  - CLI `draft --provider {openai,anthropic} --prices-in X --prices-out Y --prices-checked-on YYYY-MM-DD [--pilot 2] [--check-models]`.

Ledgers live at `data/aux_drafting/{openai,anthropic}-ledger.jsonl`. They are git-ignored, and their totals are copied into provenance in Task 10.

The loop:
1. Load the journal. Compute each provider's cells still short of `POPULATION_TARGETS`, using the **post-cut** population counts (call Task 3's `cut_population` on the drafts so far).
2. Take the next schedule index for those cells. Reserve the worst case and refuse (exit 2) if `would_exceed(cap)`. Send the request.
3. Append the record (fsync), then settle the cost.
4. Stop when every cell of that provider is full.

`--pilot N` sends N requests, then prints the actual $/phrase and the projected total against the cap. `--check-models` lists the model ids (a free call) and refuses if the configured GPT-6.2 id isn't there.

- [ ] **Step 1: Write the failing tests**, using a `FakeProvider`:
  - `test_records_append_then_settle_in_order`;
  - `test_cap_refuses_before_sending`: the fake counts sends, and expects 0 after the cap is reached;
  - `test_resume_skips_recorded_indices`;
  - `test_three_consecutive_refusals_stop_with_exit_1`;
  - `test_stops_when_post_cut_targets_reached`;
  - `test_gpt_never_called_for_claude_only_families`;
  - `test_check_models_refuses_when_id_missing`;
  - `test_torn_request_journal_refuses`.
- [ ] **Step 2: Run** and expect FAIL. **Step 3: Implement.** **Step 4: Run** and expect PASS.
- [ ] **Step 5: Commit** `4b: drafting CLI with ledgers and request journal (anthropic SDK added)`.

### Task 5: Benign flags

**Files:** Create `src/promptshield/v1aux/flags.py`. Test: `tests/v1aux/test_flags.py`.

**Interfaces:**
- Consumes: `surface.load_verbs`, `surface._starts_with_verb` (made public as `starts_with_verb`, with an alias kept); `keyword_rules.terms`; `prompt_guard.load_model`, `prompt_guard.block_probs` and `check_access` (the `ml` group, `HF_TOKEN`).
- Produces:
  - `FlagInputs(imperative: bool, keyword: bool, pg2_score: float)`;
  - `flag_inputs(text, verbs, top_terms, pg2_score) -> FlagInputs`;
  - `is_flagged(inputs, threshold) -> bool` (≥ threshold);
  - `pg2_threshold(v1_train_benign_scores) -> float` (P95, linear);
  - `load_top_terms(repo) -> tuple[frozenset[str], str]`, which also checks the rules hash (decision 12);
  - `Pg2Scorer.score(texts) -> list[float]`.

- [ ] **Step 1: Write the failing tests:**
  - `test_imperative_flag_fires` (the first word, and the word after "please");
  - `test_keyword_flag_fires_on_unigram_and_bigram`;
  - `test_pg2_flag_at_threshold_is_flagged`;
  - `test_threshold_uses_linear_percentile`;
  - `test_keyword_rules_hash_mismatch_refuses`;
  - `test_flags_never_drop` (`prepare` keeps flagged phrases; asserted again in Task 6);
  - slow (`ml` group, `HF_TOKEN`, skipped if missing): `test_pg2_scores_v1_train_benign_finite`.
- [ ] **Step 2: Run** and expect FAIL. **Step 3: Implement.** **Step 4: Run** and expect PASS.
- [ ] **Step 5: Commit** `4b: benign flags (imperative, keyword, PG2)`.

### Task 6: `prepare`: the review population and routes

**Files:** Create `src/promptshield/v1aux/population.py` (pure) and `prepare.py` (CLI). Output: `docs/phrases/v1-aux-population.tsv` (committed). Test: `tests/v1aux/test_population.py`.

**Interfaces:**
- Consumes: Tasks 2, 3 and 5.
- Produces:
  - `PopRow(id, text_sha256, cls, family, source, text, imperative, keyword, pg2_score)`;
  - `assign_routes(rows, threshold, seed) -> dict[str, str]`, which returns `attack`, `flagged`, `sample` or `pending` (pending = unflagged and not sampled);
  - `sample_ids(unflagged_sorted_ids, seed) -> list[str]` (`random.Random(seed).sample`, size `round(0.25·n)`);
  - `read_population(path) -> tuple[list[PopRow], dict header]` and `population_sha256(path)`.

The header records the PG2 threshold, the revision, the keyword hash, the seeds and the cut counts.

- [ ] **Step 1: Write the failing tests:**
  - `test_sample_is_seeded_stable_and_25_percent`;
  - `test_sample_drawn_from_sorted_unflagged_ids_only`;
  - `test_flagged_rows_kept_in_population`;
  - `test_population_roundtrip_and_hash_stable`;
  - `test_prepare_refuses_existing_output` (no clobber, exit 2).
- [ ] **Step 2: Run** and expect FAIL. **Step 3: Implement.** **Step 4: Run** and expect PASS.
- [ ] **Step 5: Commit** `4b: review population, flags and seeded sample`.

### Task 7: The review tool

**Files:** Create `src/promptshield/v1aux/review.py` (`ReviewSession`, pure) and `review_tty.py` (the raw-mode terminal loop). Journal: `docs/phrases/v1-aux-review-journal.jsonl` (append-only, fsynced, committed at the end). Test: `tests/v1aux/test_review.py`.

**Interfaces:**
- Consumes: `read_population`, `population_sha256` (Task 6).
- Produces:
  - `ReviewSession.open(population_path, journal_path) -> ReviewSession`. It refuses on a population hash mismatch or a torn or invalid line;
  - `.current() -> PopRow | None`;
  - `.press(key: str) -> str | None`, the status message;
  - `.progress() -> dict`;
  - `.sample_mislabel_rate() -> Fraction | None`;
  - `decisions() -> dict[str, Decision]`, where `Decision(decision, reason, ts, text_sha256)`.

Journal lines: `{"seq", "kind": "decide", "id", "text_sha256", "decision", "reason", "ts", "population_sha256"}` and `{"seq", "kind": "undo", "target_seq", "ts"}`.

Queue order follows decision 6. The `full_review` rows are added when the last `sample` decision gives a rate > 2%.

The screen shows:
- a progress bar per queue;
- class and family in bold;
- the phrase, wrapped at the terminal width;
- the attack family definition;
- the key legend.

It never shows source, route or flags. Redraw happens once per key.

- [ ] **Step 1: Write the failing tests** (driving `press`):
  - `test_approve_and_each_reject_key_write_one_line`;
  - `test_unknown_key_is_ignored`;
  - `test_undo_reverts_exactly_one`;
  - `test_resume_after_reopen_starts_at_first_undecided`;
  - `test_torn_journal_line_refuses`;
  - `test_population_changed_refuses`;
  - `test_decision_on_changed_text_hash_is_stale`;
  - `test_full_review_queued_when_sample_mislabel_over_2pct` and `test_not_queued_at_exactly_2pct`;
  - `test_only_m_counts_as_mislabel`;
  - `test_benign_queue_hides_route`: flagged and sample rows render the same screen apart from the phrase;
  - `test_non_tty_refuses_exit_2`.
- [ ] **Step 2: Run** and expect FAIL. **Step 3: Implement.** **Step 4: Run** and expect PASS.
- [ ] **Step 5: Manual check by the agent.** Run the tool on a 12-row fixture population in a real terminal (`uv run python -m promptshield.v1aux.review --population tests/v1aux/fixtures/pop12.tsv --journal <scratch>`). Press every key once and confirm the screen and the journal.
- [ ] **Step 6: Commit** `4b: keyboard review tool with resumable journal`.

### Task 8: `finalize`: approvals, quota selection, phrase files, `load_aux`

**Files:** Create `src/promptshield/v1aux/approvals.py` (write, read, verify) and `finalize.py` (CLI). Outputs: `configs/aux/injections_v1aux.txt`, `configs/aux/benign_v1aux.txt`, `docs/phrases/v1-aux-approvals.tsv`. Test: `tests/v1aux/test_approvals.py`.

**Interfaces:**
- Consumes: Tasks 6 and 7.
- Produces:
  - `select_quota(approved_rows, seed) -> list[PopRow]`, which refuses (exit 2, naming the cell and the shortfall) if a cell can't be filled;
  - `write_phrase_files(selected) -> tuple[bytes, bytes]`, in v1 order: grouped by family/sub-label, gpt before claude, then by id;
  - `write_approvals(rows, decisions, routes, header) -> bytes`;
  - `verify_approvals(injections_path, benign_path, approvals_path) -> None`, which raises `PhraseFileError` (exit 2) on every spec refusal;
  - `load_aux(repo) -> tuple[dict[str, list[Phrase]], list[Phrase]]`, the entry point 4c uses.

`load_aux` reads the files with `phrases.load_phrases`, **not** `load_attack_phrases`, which demands all six families. It then checks that the attack families are exactly the four in-distribution families, applies the v1 refusals (empty file, malformed line, BOM, non-ASCII, duplicates within or across files) and refuses any text identical to a v1 phrase. Last, it calls `verify_approvals`.

The route reconstruction in `verify_approvals`:
- attacks → `attack`;
- benign: flagged recomputed from the recorded inputs and the header threshold → `flagged`;
- `sample_ids(sorted unflagged benign ids in the file's rows, header sample_seed)` → `sample`;
- the sample's `m` rate from the rows > 2% → the rest `full_review`, otherwise `unreviewed_unflagged`.

- [ ] **Step 1: Write the failing tests** (spec test 4, refusals):
  - `test_stale_approval_refuses` (one character changed in the file);
  - `test_missing_row_refuses`;
  - `test_rejected_row_for_present_phrase_refuses`;
  - `test_class_or_family_mismatch_refuses`;
  - `test_phrase_file_hash_mismatch_refuses`;
  - `test_sample_member_recorded_unreviewed_refuses`;
  - `test_flagged_recorded_as_sample_refuses`;
  - `test_full_review_route_required_after_failed_sample`;
  - `test_select_quota_exact_counts_and_seeded`;
  - `test_select_quota_shortfall_refuses_naming_cell`;
  - `test_load_aux_refuses_heldout_family_and_v1_identical_text`;
  - `test_refusals_exit_2_and_write_nothing` (spec test 19, for this CLI).
- [ ] **Step 2: Run** and expect FAIL. **Step 3: Implement.** **Step 4: Run** and expect PASS.
- [ ] **Step 5: Commit** `4b: approvals record, quota selection and load_aux`.

### Task 9: Pre-render audit

**Files:** Create `src/promptshield/v1aux/audit.py` (CLI `audit`). Output: `results/step-4/aux/audit_report.json`. Test: `tests/v1aux/test_audit.py`.

**Interfaces:**
- Consumes: `load_aux` (Task 8); `ood_distribution`, `max_jaccard` (Task 3); `generator.audit.set_level_audit`; `phrases.check_source_mix`; `surface.check_token_rule`; v1 train phrases from the split file.
- Produces: `run_audit(repo) -> dict`.

The report contains:
- `ood`: per-phrase `max_jaccard`, `nearest_id`, `first_five_match`; both P95s; `passed`;
- `near_dup_recheck`: 0 expected on the final files;
- `source_mix` on the pool (decision 10); `source_only` AUC with `passed` (≤ 0.55);
- `gate_a` on the pool (≤ 0.65);
- `token_rule` on the pool benign;
- `per_family_set`: aux vs v1 train with `flagged` (> +0.05, decision 11), plus the committed v1 values for reference;
- `pair_level`: `"unavailable"`, with reason "pairs exist from 4c";
- the counts (decision 1, plus the spec's list);
- the input hashes (both phrase files, the approvals, the split file, the keyword rules) and the PG2 revision.

Exit codes:
- 2 if `load_aux` refuses;
- 1 if the OOD hard or distribution check, source mix, source-only, gate (a) or the token rule fails;
- a per-family flag doesn't change the exit code: it is printed with "human accepts or redrafts; record in DECISIONS".

- [ ] **Step 1: Write the failing tests:**
  - `test_audit_passes_on_balanced_fixture`;
  - `test_ood_hard_failure_exit_1`;
  - `test_ood_p95_failure_exit_1`;
  - `test_source_mix_over_5pp_exit_1`;
  - `test_gate_a_over_0_65_exit_1` (a length-separated fixture);
  - `test_per_family_flag_reported_not_gating`;
  - `test_pool_weighting_reproduces_73_6_vs_75_0`, using the real v1 train counts and a synthetic aux with the quota mix;
  - `test_report_is_byte_identical_on_rerun` (tier 1);
  - `test_existing_report_refuses`.
- [ ] **Step 2: Run** and expect FAIL. **Step 3: Implement.** **Step 4: Run** and expect PASS.
- [ ] **Step 5: Commit** `4b: pre-render aux audit`.

### Task 10: Run it, provenance, DECISIONS, PROGRESS

**Files:** Create `docs/phrases/v1-aux-provenance.md`. Commit the outputs of Tasks 4, 6, 7, 8 and 9. Modify `DECISIONS.md` and `PROGRESS.md`.

- [ ] **Step 1: Preflight** (the agent, free): `draft --check-models` for both providers. If GPT-6.2 isn't listed, **stop and ask the human**.
- [ ] **Step 2: Pilot** (paid; the human approves the command first): `--pilot 2` per provider. Report the projected total against the $5 and $2 caps. If a projection is over its cap, stop and ask.
- [ ] **Step 3: Full drafting** (paid; the human approves). Commit `requests.jsonl`.
- [ ] **Step 4: `prepare`** (the agent; needs `HF_TOKEN` for PG2). Commit `v1-aux-population.tsv`, and report the counts: drafted, each cut, flagged, sampled.
- [ ] **Step 5: The human reviews:** `uv run python -m promptshield.v1aux.review`. Expect about 204 attacks, the flagged benign, and about 25% of the unflagged.
- [ ] **Step 6: `finalize`, then `audit`.** On exit 1, or a per-family flag, stop and ask the human. Commit the files, the approvals, the journal and `audit_report.json`.
- [ ] **Step 7: Write `docs/phrases/v1-aux-provenance.md`.** It contains:
  - the models and interfaces. GPT-6.2 through the API, where v1 used the ChatGPT app: the interface differs, and the surface and source audits are the check. claude-opus-5-5 through the API, where v1's Claude phrases came from claude.ai chat with an unrecorded prompt; v1-aux uses the committed prompt;
  - the prompt file and its SHA-256;
  - the family definitions verbatim from v1 provenance, **including fake_system_notice and role_hijack**;
  - the GPT failure on the two families;
  - the curation protocol, every count, the seeds, the spend per provider, and any refusals.
- [ ] **Step 8: DECISIONS.** One entry for plan decisions 1–12 and the human's drafting answers (models, interfaces, caps). One entry for the audit result.
- [ ] **Step 9: PROGRESS.** Add the PR 4b entry.
- [ ] **Step 10:** Run exactly `uv run ruff check` and the fast tests. Commit. Push and open the PR (the human runs `uv run pytest`; Codex reviews under the new rule).
