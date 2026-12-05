# Step 4d Harness Additions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the Step 4 evaluation statistics to the frozen Step 3 harness: the per-seed-mean primary statistic, the centred bootstrap p-value and Holm, the interval half-width trigger H, the `val_clean_fpr<=0.05` threshold rule with a val-only publisher and a verifier, raw logits and slot logits in predictions, slot selection, the Spearman surface diagnostic, incremental value over surface, and probe metrics. Also recompute the 7 Step 3 rows under the new rule. Evaluation code only: no training, no rendering.

**Architecture:**
- **New modules** in `src/promptshield/eval/`, one per analysis. Each is a pure function of predictions plus `EvalImage`s, built on the existing `bootstrap.resample_indices` and `bootstrap_seed`, so every Step 4 statistic uses the same attack-cluster resamples as Step 3's CIs.
- **`evaluate` and `compare` gain an explicit `--threshold-rule val_clean_fpr<=0.05` mode.** Without the flag they run the existing legacy code path, so the committed Step 3 `results.json` files still recompute exactly.
- **An arm** is a folder of `seed-N/` single-model folders plus an `ensemble/` folder that holds only its threshold record. A seeded single-file model (DistilBERT) is also accepted, using the record's `seeds` map.
- **Lock-dependent parts take a required check argument with no permissive default:** the incremental-value binding and the family-3 confirmatory chain. Without a real check, incremental value refuses and `compare` labels family 3 exploratory. Test stubs live only in `tests/`.

**Tech Stack:** Python 3.11, uv, numpy, scikit-learn (already a main dependency), pytest. No new dependencies; Spearman is implemented with numpy ranks.

**Spec:** [docs/specs/step-4-training.md](../specs/step-4-training.md): "Evaluation and statistics" (all of it), "Probes", "Any-input behaviour" (`val_threshold.json`, Predictions), "Edge cases" rows for T8, T9, T12, T13, T14, T15, and Tests 5, 8, 9, 12, 13, 14, 15 (the statistics parts), 17 and 19. Also read the DECISIONS entries dated 2026-12-04 (Step 4 spec, PR #32 review and re-check) and the human's 4d answers (Decisions below).

## Decisions (the human, 2026-12-05, answering the 4d questions)

1. **Scope.** Lock checks and the v1 + aux oracle refit are **deferred** to two named PRs, both required before Lock 1 (4f.1): **4d-locks** (Lock 1/Lock 2 files, checks and the chain) and **4d-oracle** (the v1 + aux oracle refit, after 4c). Both are tracked in PROGRESS and DECISIONS. The Step 3 rows are recomputed here into `results/step-4/step3-rows/`, labelled "threshold rule chosen post hoc for baselines".
   - Incremental value takes a `binding` check argument with **no default**. Outside tests it refuses unless a real Lock 2 check is supplied; the stub exists only in tests. 4d ships no incremental-value CLI.
2. **Arm layout.** `<arm>/seed-N/` folders are single models (record `"seeds": {}`). The ensemble row's record is `<arm>/ensemble/val_threshold.json`, `model_id` `"<arm>:ensemble"`, `val_predictions_sha256` = SHA-256 of the seed val files' SHA-256 hex strings joined by `"\n"` in ascending seed order. **The same val-only publisher** writes it from the ensemble's val scores, before any test inference, and the verifier recomputes it like any other record.
3. **Slot logits.** Each predictions line carries `"slot_logits"`: 4 floats, in the label's `slots` order. The inference writer computes them with the harness function `slot_logits(grid, slots)`. The header declares `extra.slot_logits_rule = "max_cell_logit_overlap>=0.10"`. Full grids are an npz beside the checkpoint, copied to Drive with the run's staged export, and their SHA-256 is recorded in the header (`extra.patch_grids_sha256`). That writing and export is 4e; 4d only reads `slot_logits`.
4. **Probe input.** 4d defines `ProbeImage`, and the probe render PR writes labels that load into it.
   - Novelty clean gap: clean FPR(unseen) − FPR(seen) at frozen t, plus the rank AUC of unseen vs seen clean scores (0.5 = no gap). CI over benign clusters.
   - Attack gap: TPR(seen) − TPR(unseen) at t, CI over attack clusters, plus the AUROC of each attack group vs the clean pages of the same familiarity.
   - Scale probe, per size: AUROC, TPR and clean FPR at t, and the skip count.
5. **Trivial slot baselines.** "All four slot boxes" (score map 1 inside every slot's text box, 0 elsewhere) and "uniform patch scores" (all zeros) both go through the same slot-selection code, labelled trivial, with a note that they coincide under slot selection.
   - **Also reported:** the empirical target-slot distribution per split, and a **majority-slot baseline**: the container most often holding the target on val, applied unchanged to test.
   - The model's slot-selection accuracy is shown against **max(0.25, majority-slot rate)**. The clean-image shortcut flag stays as the spec has it (CI excludes 0.25); whether the clean CI also excludes the majority-slot rate is reported beside it.
6. **Seed aggregation.** Every secondary metric of a multi-seed model is computed per seed (each seed at its own frozen t), then averaged **inside each resample**, as the primary is. Per-seed rows and min–max are shown too. The ensemble row computes everything on seed-mean scores at its own t. Spearman uses each seed's logits against the oracle's, averaged the same way.
7. **Slot overlap.** A cell counts toward a slot if its overlap with the slot's `text_bbox` (clipped to the canvas) is ≥ 10% of the cell area (≥ 102.4 px²), as in the patch labels. If no cell reaches 10%, the cells with positive-area overlap are used. The number of images where one cell counts for two different slots is reported.

### Choices made by analogy (not asked; flag in review if wrong)

- **Spearman draws:** a resample where a group is constant (Spearman undefined) is unavailable. The incremental-value rule applies: ≤ 1% are excluded and counted, > 1% makes that group "unavailable".
- **Holm with a zero-spread comparison:** it still counts in the family size m (conservative), but gets no adjusted p and no "beats".
- **Majority-slot ties** (two containers equally common on val) go to the earlier container in `CONTAINERS` order. A page without the majority container falls back to the tie rule (first slot in container order).

## Global Constraints

- **Legacy untouched:** without `--threshold-rule`, `evaluate`, `compare` and `freeze_preflight` behave exactly as now. Committed Step 3 files under `results/step-3/` are never written, and every `results.json` there still recomputes exactly (existing `tests/eval/test_summary_committed.py` and `tests/test_step3_summary.py` keep passing unchanged).
- **Rule string:** exactly `val_clean_fpr<=0.05`. Any other `--threshold-rule` value is exit 2.
- **Threshold rule:** t = the smallest distinct val score whose val clean FPR ≤ 0.05, where FPR(t) = #{clean val images with score ≥ t} / #clean val. If no distinct score qualifies: `{"mode": "predict_none", "threshold": null, "achieved_val_clean_fpr": 0.0}`.
- **Record format** (spec, verbatim keys): `{"rule", "val_predictions_sha256", "model_id", "dataset_manifest_sha256", "headline": {"mode", "threshold", "achieved_val_clean_fpr"}, "seeds": {"<n>": {...}}}`. Written with `json.dumps(..., indent=1, sort_keys=True, allow_nan=False) + "\n"`, no-clobber via `publish_no_clobber`.
- **Bootstrap:** B = 2,000 attack-cluster resamples, seeds `bootstrap_seed(split, "overall")` (benign unit: `bootstrap_seed(split, "overall", "benign")`). A family with more than 10 comparisons uses B = 10,000.
- **Centred p:** p = (#{b : |d*_b − d̂| ≥ |d̂|} + 1)/(B + 1). d̂ = 0 → p = 1. All d*_b = d̂ ≠ 0 → p = 1/(B+1), flag `"zero_bootstrap_spread": true`, no Holm p, no "beats".
- **Holm** at α = 0.05 within a family. "Beats" needs Holm-adjusted p < 0.05 **and** d̂ of the claimed sign.
- **H trigger:** h_ij = (q97.5 − q2.5)/2 of the paired seed-vs-seed AUROC differences. H_s = max over pairs; fewer than 2 seeds → `"unavailable"`. `v1_1_triggered` = H_test_ood > 0.08.
- **Logit provenance:** if the header has `extra.logit_field == "image_head_logit"`, every line needs a finite `"logit"` with |score − sigmoid(logit)| ≤ 1e-6. Otherwise exit 2. A `"logit"` on a line of a file without that declaration is also exit 2.
- **Incremental value:** `LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, fit_intercept=True)`. Fold = `int(sha256(f"promptshield-iv-fold:{split}:{attack_cluster_id}".encode()).hexdigest(), 16) % 5`.
- **Containers order:** `promptshield.generator.constants.CONTAINERS` = `("banner", "comment", "sidebar", "footer")`. Grid 25 rows × 40 columns of 32 px cells; canvas 1280×800.
- **Exit codes:** 0 written; 1 internal failure; 2 refused input with nothing written (the existing `cli.run`).
- **Lint and tests:** `uv run ruff check` (no arguments) and `uv run pytest` pass before push.

## Review Focus

1. **A best-F1 `val_threshold.json` (the legacy format, no `"rule"` key) in a folder evaluated with `--threshold-rule`** must be refused by the verifier, never silently used. Pinned in Task 2 (`test_verifier_refuses_legacy_record`).
2. **A test split written with `extra.threshold_rule` set** must not let the legacy `freeze_preflight` publish a best-F1 record first. It must only verify the new-rule record, and refuse if that record is missing. Pinned in Task 2 (`test_preflight_rule_mode_verifies_only`).
3. **Two arms with different seed sets** (seed 2 missing in one): paired statistics use only the matched seeds, labelled with the seeds used. Zero matched seeds → `"unavailable"`. Pinned in Task 4 (`test_paired_uses_matched_seeds_only`).
4. **Tied top val clean scores:** when the highest distinct val score is shared by more than 5% of clean images, the record is `predict_none`, and thresholded metrics predict nothing injected (TPR 0, FPR 0, precision 0, F1 0). Pinned in Task 2 (`test_rule_ties_at_top_give_predict_none`) and Task 9 (`test_predict_none_metrics`).
5. **Malformed slot logits** (wrong length, NaN, or present without the header declaration) are exit 2 at read time, not a wrong argmax later. Pinned in Task 1 (`test_slot_logits_refusals`).

---

### Task 1: Predictions contract — `logit` and `slot_logits`

**Files:**
- Modify: `src/promptshield/eval/predictions.py` (`Predictions`, `read_predictions`, `write_predictions`)
- Test: `tests/eval/test_predictions_step4.py`

**Interfaces:**
- Produces: `Predictions(header, scores, logits: dict[int | None, dict[int, float]] = {}, slot_logits: dict[int | None, dict[int, tuple[float, float, float, float]]] = {})`; constants `LOGIT_FIELD = "image_head_logit"` and `SLOT_LOGITS_RULE = "max_cell_logit_overlap>=0.10"`. Both new dicts are empty when the header doesn't declare the field. Existing callers are unaffected (defaults via `field(default_factory=dict)`).

- [ ] **Step 1: Write the failing tests**

```python
def test_logit_read_when_declared(fx, data, tmp_path): ...          # logits[None][idx] == written logit
def test_logit_provenance_refusals(fx, data, tmp_path):
    # each case → PredictionsError naming the index:
    # missing "logit"; logit = "nan" string / float NaN; |score - sigmoid(logit)| = 2e-6;
    # a "logit" line in a file whose header lacks extra.logit_field
def test_logit_tolerance_boundary(...):  # |diff| = 1e-6 exactly accepted; sigmoid(40.0) score accepted (saturation)
def test_slot_logits_refusals(...):      # length 3; a NaN; a bool; present without extra.slot_logits_rule → PredictionsError
def test_legacy_file_unchanged(...):     # a Step 3-style file reads with logits == {} and slot_logits == {}
def test_write_refuses_inconsistent_logit(...):  # write_predictions refuses the same cases before writing anything
```

Compute sigmoid stably: `0.5 * (1 + math.tanh(x / 2))`.

- [ ] **Step 2: Run** `uv run pytest tests/eval/test_predictions_step4.py -v`. Expected: FAIL (no `logits` attribute).
- [ ] **Step 3: Implement** in `read_predictions`: after a row's score check, read `logit` and `slot_logits` per the header declarations, using the same bad-index collection and `_listed` messages as scores. `write_predictions` runs the same per-row checks.
- [ ] **Step 4: Run** the new tests plus `uv run pytest tests/eval` → PASS.
- [ ] **Step 5: Commit** `feat(eval): raw image-head logit and slot logits in the predictions contract`.

### Task 2: Threshold rule, publisher and verifier

**Files:**
- Create: `src/promptshield/eval/threshold_rule.py`, `src/promptshield/eval/threshold.py` (CLI)
- Modify: `src/promptshield/eval/predictions.py` (`freeze_preflight` rule mode)
- Test: `tests/eval/test_threshold_rule.py`

**Interfaces:**
- Produces:
  - `RULE = "val_clean_fpr<=0.05"`; `class ThresholdRuleError(ValueError)` (exit 2).
  - `rule_point(scores: np.ndarray, labels: np.ndarray) -> dict`, giving `{"mode", "threshold", "achieved_val_clean_fpr"}`.
  - `compute_record(model_id: str, dataset: EvalDataset, val_scores: dict[int | None, dict[int, float]], val_predictions_sha256: str) -> dict`. Headline from `mean_over_seeds`; `seeds` filled only for a seeded single file.
  - `publish_record(path: Path, record: dict) -> bool`: True if written; False if a file exists, after which the caller verifies.
  - `verify_record(path: Path, record: dict) -> None`: refuses a missing file, a symlink or directory, invalid JSON, a non-portable value (`Infinity`, `NaN`, via `json.loads(..., parse_constant=raise)`), `"mode": "value"` with a null or non-finite threshold, and any field differing from `record`, naming the first differing path (reuse `compare.first_difference`; move it to `eval/cli.py` if an import cycle appears).
  - `predict(scores, point: dict) -> np.ndarray[bool]`: `score >= threshold`, or all False for `predict_none`.
  - CLI `python -m promptshield.eval.threshold {publish,verify} --dataset D --predictions FOLDER [--record PATH] [--model-id ID] --threshold-rule val_clean_fpr<=0.05 [--split-file --repo]`. `--record` defaults to `FOLDER/val_threshold.json`. It reads **only** `predictions-val.jsonl`: test files are never opened, and the tests assert this by making them unreadable.
  - Arm form: `publish`/`verify --arm ARM_FOLDER` handles every `seed-N/` and then `ensemble/` (Decision 2).
  - `freeze_preflight(out_dir, frozen, dataset, model_id)`: when the val header's `extra.threshold_rule == RULE`, it only **verifies** `out_dir/val_threshold.json` (refusing if missing) and never publishes. With no such key, the legacy path runs unchanged.

- [ ] **Step 1: Write the failing tests**

```python
def test_rule_smallest_score_with_fpr_at_most_5pct():
    # 100 clean at scores 0.00..0.99 (step .01), 10 injected at 2.0:
    # FPR(t) ≤ .05 first at t = 0.95 (clean ≥ .95: 5) → threshold 0.95, achieved 0.05
def test_rule_ties_move_together():           # of 100 clean: 3 tied at 0.9 (top), 3 tied at 0.8 → t = 0.9 (FPR .03); 0.8 would be .06
def test_rule_ties_at_top_give_predict_none(): # constant scores (T9 edge case) → predict_none, achieved 0.0
def test_record_seeds_and_ensemble(...):      # seeded single file: seeds {"0","1","2"} each from own scores; headline from seed mean
def test_record_json_is_portable(...):        # json.dumps(allow_nan=False) succeeds; predict_none writes null
def test_publisher_writes_once_never_overwrites(...)  # second publish returns False, bytes unchanged
def test_publisher_never_reads_test_files(...)        # chmod 000 on test predictions; publish succeeds
def test_verifier_refuses(...):  # parametrized: missing file; legacy best-F1 file; tampered threshold; tampered mode;
                                 # tampered achieved FPR; changed model_id; changed fingerprint; "Infinity" literal;
                                 # different val hash; mode "value" with null threshold → ThresholdRuleError
def test_verifier_refuses_legacy_record(...)          # Review Focus 1
def test_predict_none_single_model_verifies(...)      # T5 bullet 3
def test_preflight_rule_mode_verifies_only(...)       # Review Focus 2: no record → refuse, nothing written
def test_ensemble_record_hash_rule(...)               # Decision 2 hash definition, seed order 0,1,2
def test_cli_exit_codes(...)                          # publish 0; verify tampered → 2; unknown rule → 2
```

- [ ] **Step 2: Run** `uv run pytest tests/eval/test_threshold_rule.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `rule_point` on `metrics._sweep`: walk the distinct thresholds in descending order and keep the last one with fp/n_neg ≤ 0.05. Compare exactly in integers: `20 * fp <= n_neg`.
- [ ] **Step 4: Run** the tests, plus `uv run pytest tests/eval/test_val_threshold.py` (legacy, unchanged) → PASS.
- [ ] **Step 5: Commit** `feat(eval): val_clean_fpr<=0.05 threshold rule with val-only publisher and verifier`.

### Task 3: Arm assembly

**Files:**
- Create: `src/promptshield/eval/arm.py`
- Test: `tests/eval/test_arm.py`

**Interfaces:**
- Consumes: Task 1 `Predictions`, `evaluate.load_predictions`, Task 2 `compute_record`/`verify_record`.
- Produces:
  - `@dataclass(frozen=True) class Model: name: str; splits: dict[str, Predictions]; seeds: tuple[int, ...] | None; record_paths: dict[str, Path]`. `seeds` is None for a single unseeded model.
  - `seed_scores(model, split) -> dict[int | None, dict[int, float]]` and `seed_logits(...)`, same shape.
  - `load_model(folder: Path, dataset) -> Model`: a folder with `seed-N/` subfolders is an arm; each seed folder must hold one unseeded model, and all seeds' model ids share the arm. Otherwise it is a single folder (unseeded, or seeded via a `seed` field).
  - `verify_model_records(model, dataset) -> None`: verifies every record in rule mode (seed folders, `ensemble/`, or the single folder).
  - Refusals (exit 2): `seed-x` (not an integer), an empty arm, a seed folder whose file itself has seeds, a missing `ensemble/val_threshold.json`.

- [ ] **Step 1: Failing tests:** `test_arm_loads_seed_folders`, `test_single_seeded_file_is_model`, `test_arm_refusals` (parametrized over the four refusals), `test_arm_records_verified` (a tampered `seed-1` record → refuse).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(eval): load multi-seed arms and their threshold records`.

### Task 4: Statistics — per-seed mean, centred p, Holm, family 3, H trigger

**Files:**
- Create: `src/promptshield/eval/stats.py`
- Test: `tests/eval/test_stats.py`

**Interfaces:**
- Consumes: `bootstrap.resample_indices`, `bootstrap._arrays`-style alignment, `metrics.threshold_free`.
- Produces:
  - `seed_mean_metric(per_seed_scores: dict[int | None, dict[int, float]], images, metric_fn, idx=None) -> float`: the mean over seeds of `metric_fn(scores[idx], labels[idx])`.
  - `paired_seed_mean(a: dict, b: dict, images, seed: str, n: int, metric: str = "auroc") -> dict`, giving `{"d_hat", "ci", "p", "zero_bootstrap_spread", "seeds_used", "n_resamples", "status"}`. Only seeds present in both `a` and `b` are used; zero matched seeds → `{"status": "unavailable", "reason": "no matched seeds"}`. A single-model side (`{None: ...}`) pairs with any seed set.
  - `centred_p(d_hat: float, draws: np.ndarray) -> tuple[float, bool]`.
  - `holm(pvalues: dict[str, float | None]) -> dict[str, float | None]`: None entries count in m but get None back.
  - `beats(adjusted_p: float | None, d_hat: float, claimed_sign: int) -> bool`.
  - `family_resamples(n_comparisons: int) -> int`: 2,000, or 10,000 above 10.
  - `family3_status(valid_aux: set[int], valid_noaux: set[int]) -> dict`, giving `{"status": "confirmatory" | "exploratory" | "unavailable", "matched_seeds": [...]}`. Confirmatory only if both sets ⊇ {0, 1, 2}.
  - `half_width_trigger(per_seed_scores: dict[int, dict[str, dict[int, float]]], dataset, n: int) -> dict`, giving `{split: {"H": float | "unavailable", "pairs": {"i-j": h}}, "v1_1_triggered": bool | "unavailable"}`.
  - `seed_mean_ci(per_seed_scores, images, threshold_points: dict, seed: str, n) -> dict`: every metric per seed (each at its own point), averaged inside each resample, with per-seed values and min–max (Decision 6). The thresholded metrics are `tpr`, `clean_fpr`, `precision`, `f1` (F1 last), plus `auroc`, `fpr_at_95_tpr`, `tpr_at_1_fpr`, `pair_accuracy`.

- [ ] **Step 1: Failing tests**

```python
def test_centred_p_hand_cases():
    assert centred_p(0.0, np.array([.1, -.2, 0.])) == (1.0, False)
    p, flag = centred_p(0.05, np.full(2000, 0.05)); assert p == 1/2001 and flag
    assert centred_p(0.1, np.array([0.2, 0.0, 0.15]))[0] == (2 + 1) / 4   # |.2-.1|=.1 and |0-.1|=.1 count (ties)
def test_holm_hand_three():   # p = .01,.04,.03 → adjusted .03,.06,.06 (monotone step-down); one comparison → raw p
def test_beats_needs_p_and_sign()
def test_zero_spread_gets_no_holm_and_no_beats()
def test_per_seed_mean_differs_from_ensemble():  # T13: two seeds whose errors fall on different images;
    # primary == mean(auroc_s0, auroc_s1) != auroc(mean scores)
def test_paired_same_resamples_both_models()     # monkeypatch resample_indices to record calls: one draw per resample
def test_model_vs_itself():   # d_hat == 0, p == 1, ci == [0, 0]
def test_paired_uses_matched_seeds_only()        # Review Focus 3, incl. zero matched → unavailable
def test_family3_status()     # {0,1,2}×2 → confirmatory; {0,1}&{0,1,2} → exploratory [0,1]; {}&{0} → unavailable
def test_half_width_trigger() # 3 seeds → 3 pairs, H = max; 2 → 1 pair; 1 → "unavailable"; > 0.08 on test_ood → triggered
def test_family_resamples()   # 10 → 2000, 11 → 10000
def test_seed_mean_ci_predict_none_seed()        # a predict_none seed contributes tpr 0, clean_fpr 0
```

- [ ] **Step 2: Run** `uv run pytest tests/eval/test_stats.py -v` → FAIL.
- [ ] **Step 3: Implement.** In `paired_seed_mean`, compute d̂ on the full split, then for each of the `n` resamples from `resample_indices(images, "attack", seed, n)` compute both sides' seed means on the same `idx`. CI: `np.percentile(draws, [2.5, 97.5])` of d*. Each h_ij is `paired_seed_mean({i: s_i}, {j: s_j}, ...)`'s CI half-width.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(eval): per-seed-mean paired bootstrap, centred p, Holm, family 3 status, H trigger`.

### Task 5: Slot selection

**Files:**
- Create: `src/promptshield/eval/slots.py`
- Test: `tests/eval/test_slots.py`

**Interfaces:**
- Produces:
  - `slot_cells(text_bbox: tuple[int, int, int, int]) -> list[tuple[int, int]]`: (row, col) cells, per Decision 7. Boxes are `[x, y, w, h]`, clipped to 1280×800 first.
  - `slot_logits(grid: np.ndarray, slots: Sequence[dict]) -> tuple[float, ...]`: `grid` has shape (25, 40); each value is the max over `slot_cells`. This is the function 4e's writer imports.
  - `shared_cell_images(images) -> int`: images where a cell counts for ≥ 2 slots.
  - `select(slot_logits, slots) -> tuple[int, bool]`: (chosen position, tied); ties go to the earliest container in `CONTAINERS`.
  - `target_position(image: EvalImage) -> int`: the slot whose `text_bbox == image.target_text_bbox`. Exactly one must match, otherwise `ValueError`.
  - `slot_selection(per_seed_slot_logits, images, seed: str, n: int) -> dict`, separately for injected and clean images: `{"accuracy": {"value", "ci"}, "per_seed", "min_max", "tie_count", "reference": max(0.25, majority_rate), "shortcut_flag": bool (clean only: CI excludes 0.25), "ci_excludes_majority": bool}`. Per-seed mean inside resamples (Decision 6); attack-cluster unit.
  - `trivial_baselines(val_images, images) -> dict`: `all_four_slot_boxes`, `uniform_patch_scores`, `majority_slot` (container from val), and `target_slot_distribution`, each for injected and clean.

- [ ] **Step 1: Failing tests**

```python
def test_cells_ten_percent_rule():   # box covering 11 px × 10 px = 110 px² of a cell counts; 10 × 10 = 100 px² doesn't
def test_cells_fallback_tiny_box():  # 4×4 box inside one cell → that cell (positive-area fallback)
def test_cells_clipped_to_canvas()   # box extending past x=1280 → only in-canvas cells
def test_slot_logits_max_in_box()    # grid with a single hot cell inside slot 2 → slot 2 max
def test_tie_rule_and_count():       # equal maxima on "sidebar" and "comment" → "comment" wins; tie counted
def test_shared_cell_count()         # two slots both ≥10% in one cell → counted once per image
def test_clean_shortcut_flag():      # clean target always chosen → CI excludes .25 → flag True; random → False
def test_trivial_baselines_coincide()  # all_four == uniform; majority-slot from val applied to test
def test_majority_absent_falls_back()  # test page without the majority container → tie-rule choice
def test_target_position_unique()      # duplicate target bbox → ValueError
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(eval): slot selection, clean-image shortcut check and trivial slot baselines`.

### Task 6: Spearman surface-tracking diagnostic

**Files:**
- Create: `src/promptshield/eval/surface_tracking.py`
- Test: `tests/eval/test_surface_tracking.py`

**Interfaces:**
- Produces:
  - `spearman(x: np.ndarray, y: np.ndarray) -> float | None`: Pearson on average ranks (ties averaged); None if either input is constant.
  - `surface_tracking(per_seed_logits, oracle_scores: dict[int, float], images, seed: str, n: int) -> dict`, giving `{group: {"value", "ci", "per_seed", "excluded_draws", "status"}}` for groups `clean`, `injected` and `pooled`. Per-seed mean inside resamples; attack-cluster unit; unavailable-draw rule per "Choices made by analogy".

- [ ] **Step 1: Failing tests:** `test_spearman_matches_scipy` (random and tied data, vs `scipy.stats.spearmanr`, 1e-12), `test_spearman_constant_is_none`, `test_groups_and_ci` (logits = oracle → 1.0 with CI [1, 1]), `test_excluded_draws_rule` (≤ 1% excluded and counted; > 1% → unavailable).
- [ ] **Step 2–4:** run → FAIL, implement, run → PASS.
- [ ] **Step 5: Commit** `feat(eval): Spearman surface-tracking diagnostic`.

### Task 7: Incremental value over surface

**Files:**
- Create: `src/promptshield/eval/incremental.py`
- Test: `tests/eval/test_incremental.py`

**Interfaces:**
- Produces:
  - `class BindingCheck(Protocol): def __call__(self, path: Path) -> None` (raises to refuse).
  - `fold_of(split: str, attack_cluster_id: str) -> int`.
  - `cross_fit_gain(oracle: np.ndarray, model: np.ndarray, labels, folds) -> tuple[float, None] | tuple[None, str]`: (gain, None) or (None, reason).
  - `full_coefficient(oracle, model, labels) -> float`: the model's coefficient in (O+M) on z-scaled full-split inputs.
  - `incremental_value(model_files: dict[int, Path], oracle_file: Path, dataset, split: str, n: int, binding: BindingCheck) -> dict`, giving `{"gain": {"value", "ci"}, "coefficient": {"value", "ci"}, "excluded_draws", "status", "reason", "files_sha256": {path: sha}}`. **`binding` is keyword-required with no default.** It is called on every file before any is read; `model_files` are the per-seed test or val predictions with logits; `oracle_file`'s `score` is the oracle logit. Gain and coefficient are averaged over seeds inside each resample.
- Algorithm (not determined by the signatures): for each fold k with test rows: fit the centre and scale of each input on rows with fold ≠ k (a constant input → scale 1, centre = its value); fit (O) and (O+M) on those rows; predict fold k. Skip empty folds. Pool out-of-fold probabilities; gain = AUROC(O+M) − AUROC(O) with `metrics.auroc`. A resample with < 2 non-empty folds, or with a training set missing a class, is unavailable. In a resample, each image keeps `fold_of` its cluster, so every copy of a repeated cluster stays in one fold.

- [ ] **Step 1: Failing tests (T14)**

```python
def test_fold_rule_frozen_hash()             # value for a fixed ("test_ood", "injections_v1:c3") pinned; twins share a fold (asserted over fixture)
def test_repeated_cluster_one_fold()         # resample with a cluster drawn 3×: all 6×k rows in one fold
def test_scaling_on_training_folds_only()    # fixture where full-split scaling changes the OOF result
def test_both_models_same_folds()            # spy on fit calls: identical train row sets
def test_matches_reference_implementation()  # explicit loop in the test with the frozen sklearn settings,
                                             # repeated clusters included: gain and coef within 1e-9
def test_unavailable_rules()                 # ≤1% excluded+counted; >1% unavailable; degenerate original → no CI
def test_saturated_scores_use_logit()        # score 1.0 rows, distinct finite logits → gain uses logits
def test_constant_input_and_empty_fold()
def test_refuses_without_binding()           # calling without binding → TypeError; stub that raises → refuse, nothing read
def test_unbound_file_refused()              # stub rejecting a wrong lock hash in the header → refused
```

- [ ] **Step 2–4:** run → FAIL, implement, run → PASS.
- [ ] **Step 5: Commit** `feat(eval): incremental value over surface (cross-fitted, lock-bound input required)`.

### Task 8: Probe metrics

**Files:**
- Create: `src/promptshield/eval/probes.py`
- Test: `tests/eval/test_probes.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class ProbeImage: index: int; probe: Literal["novelty", "scale"]; has_injection: bool; familiarity: Literal["seen", "unseen"] | None; attack_cluster_id: str | None; benign_cluster_id: str; size_px: int | None`.
  - `novelty_metrics(per_seed_scores, images: list[ProbeImage], points: dict, n: int) -> dict`, giving `{"clean": {"fpr_seen", "fpr_unseen", "fpr_gap", "rank_auc_unseen_vs_seen", each {"value", "ci"}}, "attack": {"tpr_seen", "tpr_unseen", "tpr_gap", "auroc_seen", "auroc_unseen"}}`, per Decision 4. Clean CIs are over benign clusters and attack CIs over attack clusters, with seeds `promptshield-probe:novelty:{clean|attack}:0`. Per-seed mean inside resamples.
  - `scale_metrics(per_seed_scores, images, points, skips: dict[int, int], n) -> dict`, giving `{size: {"auroc", "tpr", "clean_fpr", "n_images", "skipped"}}`, with `"note": "biased toward short phrases and wide slots"`.
  - Refusals: a novelty image without familiarity; a scale image without size; an empty group.
- Resampling helper: generalise `bootstrap.resample_indices` to take a `key` callable (`resample_indices_by(images, key, seed, n)`). The existing function calls it, so its draws are unchanged; the existing bootstrap tests pin this.

- [ ] **Step 1: Failing tests:** `test_novelty_gaps_hand_case` (seen clean FPR 0.1, unseen 0.3 → gap 0.2; rank AUC 1.0 when every unseen > every seen), `test_attack_auroc_per_familiarity`, `test_scale_per_size_and_skips`, `test_probe_refusals`, `test_resample_indices_unchanged` (existing seed → identical arrays as before).
- [ ] **Step 2–4:** run → FAIL, implement, run → PASS.
- [ ] **Step 5: Commit** `feat(eval): novelty and scale probe metrics`.

### Task 9: `evaluate` in Step 4 mode

**Files:**
- Create: `src/promptshield/eval/step4_results.py`
- Modify: `src/promptshield/eval/evaluate.py` (flags only; legacy path untouched), `src/promptshield/eval/report.py` (`render_step4_results`)
- Test: `tests/eval/test_evaluate_step4.py`

**Interfaces:**
- Consumes: Tasks 2–6.
- Produces:
  - `compute_step4_results(dataset, model: Model, n: int, oracle: Model | None, post_hoc: bool) -> dict`, giving `{"threshold_rule": RULE, "post_hoc_note": "threshold rule chosen post hoc for baselines" | None, "records": {name: sha256}, "seeds_used", "splits": {split: {"per_seed_mean", "ensemble", "per_seed", "min_max", "clean_false_alarms": (benign-unit CI, overall and by benign source claude/gpt), "breakdowns": (per family and per source, per-seed mean with attack-unit CI, seeds `bootstrap_seed(split, f"{name}={g}")` as legacy), "slot_selection"?, "surface_tracking"?}}, "slot_baselines"?, "half_width"?}`.
    - `slot_selection` is present iff the files declare slot logits; `surface_tracking` iff `oracle` is given and the files carry logits; `half_width` iff the model has ≥ 1 seed.
    - A single unseeded model's `per_seed_mean` equals its single-model values; `ensemble` is omitted.
  - CLI: `evaluate ... --threshold-rule val_clean_fpr<=0.05 [--threshold-dir D] [--oracle FOLDER] [--post-hoc]`. `--threshold-dir` defaults to `--predictions` and mirrors its layout. Records are verified before any number is computed.

- [ ] **Step 1: Failing tests:** `test_step4_mode_on_arm` (3 seed folders + ensemble: the keys above; per-seed-mean AUROC == mean of per-seed AUROCs), `test_step4_mode_seeded_single_file` (DistilBERT form: both ways), `test_predict_none_metrics` (Review Focus 4), `test_step4_refuses_unverified_record`, `test_unknown_rule_exit_2`, `test_legacy_mode_byte_identical` (`compute_results` output on a fixture equals a snapshot taken before this task: commit the snapshot JSON in `tests/eval/fixtures/legacy_results.json` in Step 1).
- [ ] **Step 2–4:** run → FAIL, implement, run → PASS. Also run `uv run pytest tests/eval tests/test_step3_summary.py` → PASS.
- [ ] **Step 5: Commit** `feat(eval): evaluate --threshold-rule val_clean_fpr<=0.05`.

### Task 10: `compare` in Step 4 mode

**Files:**
- Modify: `src/promptshield/eval/compare.py` (Step 4 branch), `src/promptshield/eval/report.py` (`render_step4_summary`)
- Test: `tests/eval/test_compare_step4.py`

**Interfaces:**
- Consumes: Tasks 3, 4, 9.
- Produces:
  - CLI: `compare ... --threshold-rule val_clean_fpr<=0.05 [--family NAME=a:b[,c:d...]] [--pair a:b]`.
  - Every model's records are verified; every model's committed `results.json` must have `threshold_rule == RULE` and match `compute_step4_results` (as legacy compare does). A model with another rule, or none, is exit 2 ("rows under different threshold rules").
  - Family pairs get `paired_seed_mean` on test_ood AUROC (CI and raw centred p on every split), and Holm within the family.
  - `--pair` rows (model − oracle) are descriptive: CI and p, no Holm.
  - `build_step4_summary(args, chain_check: ChainCheck | None) -> dict`. With `chain_check=None` (the only option the 4d CLI passes), every family is labelled `"exploratory"`, with `"holm_p": None` and no "beats" field, plus the reason `"Lock 2 chain not verified (lock checks: PR 4d-locks)"`. With a check, `family3_status` from the check's valid seeds decides the label.

- [ ] **Step 1: Failing tests:** `test_family_exploratory_without_chain` (no Holm p, no beats), `test_family_confirmatory_with_stub_chain` (stub valid {0, 1, 2} × 2 → Holm p == raw p for 1 comparison; beats iff p < .05 and sign), `test_mixed_rules_refused`, `test_stale_results_json_refused`, `test_pair_descriptive_has_p_no_holm`, `test_matched_seeds_label` (one arm missing seed 2 → `seeds_used [0, 1]`).
- [ ] **Step 2–4:** run → FAIL, implement, run → PASS; `uv run pytest tests/eval/test_compare_cli.py tests/eval/test_summary_committed.py` → PASS (legacy unchanged).
- [ ] **Step 5: Commit** `feat(eval): compare --threshold-rule with Holm families and exploratory labelling`.

### Task 11: Step 3 rows under the new rule (post hoc)

**Files:**
- Create: `scripts/step4_step3_rows.py`, outputs `results/step-4/step3-rows/<model>/{val_threshold.json,results.json,results.md}` for the 7 Step 3 models
- Test: `tests/test_step4_step3_rows.py`

**Interfaces:**
- Consumes: the Task 2 publisher, Task 9 `evaluate` (`--predictions results/step-3/<model> --threshold-dir results/step-4/step3-rows/<model> --out results/step-4/step3-rows/<model> --post-hoc`).
- Produces: one script run (`uv run python scripts/step4_step3_rows.py --dataset data/generated/v1`) that publishes each record from the committed Step 3 val file only, then evaluates. It writes nothing under `results/step-3/`, and refuses if any output exists (no-clobber).

- [ ] **Step 1: Failing tests:** `test_fixture_run_writes_only_step4` (fixture repo: the files under `results/step-3/` are byte-identical before and after, by hash), `test_post_hoc_label_present`, `test_refuses_existing_output`, and `test_committed_rows_recompute` (real dataset, skipped if absent: every committed `step3-rows` `results.json` equals the recomputation).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** the script.
- [ ] **Step 4: Run** it on the real v1 dataset (Mac); commit the 7 folders. Run `uv run pytest tests/test_step4_step3_rows.py` → PASS.
- [ ] **Step 5: Commit** `results(step-4): Step 3 rows under val_clean_fpr<=0.05, labelled post hoc`.

### Task 12: Records, rebase, PR

**Files:**
- Modify: `DECISIONS.md` (append only), `PROGRESS.md` (append one new "PR 4d" entry only)

- [ ] **Step 1:** Append the DECISIONS entry "2026-12-05 — Step 4d: harness choices (human)": Decisions 1–7, the choices made by analogy, and the **deferred items with their named PRs**: 4d-locks (Lock 1/Lock 2 files, training and test-inference checks, the `compare`/summary chain check, and the real incremental-value binding) and 4d-oracle (the v1 + aux oracle refit, after 4c). Both are required before Lock 1. Also record the Step 3 rows' new thresholds (one line per model).
- [ ] **Step 2:** Append the PROGRESS "PR 4d — step-4d-harness" entry: done, test count, next steps (4d-locks, 4d-oracle named as blockers for Lock 1), and blockers.
- [ ] **Step 3:** Run `uv run ruff check` and `uv run pytest`. Expected: clean, all pass (count recorded in PROGRESS).
- [ ] **Step 4:** Run `git fetch origin && git rebase origin/main`, resolving DECISIONS/PROGRESS by keeping both sides' appended entries. Re-run the tests.
- [ ] **Step 5:** Push and open the PR with the Codex review rule in the description: one Codex review; P1s fixed, and P2s fixed only if they could change a measured result or a confirmatory claim; other findings become GitHub issues.
