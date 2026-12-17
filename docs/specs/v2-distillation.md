# v2 spec: Distilling the Qwen3-VL-4B judge into ResNet-50

Status: draft 2026-12-16. Code: none yet. PLAN item: v2 "W2–3 — Distillation".

## Goal

Find out whether a small, fast vision detector trained on a VLM judge's soft scores inherits the judge's out-of-distribution (OOD) skill. The v1 ResNet-50 has test_ood AUROC **0.467**. The zero-shot Qwen3-VL-4B judge has **0.691**. This step trains the v1 ResNet-50 (same backbone and heads) on the teacher's per-image scores, on its hard labels, and on both. It reports test_id and test_ood AUROC, slot selection and ms/page against the teacher, and gives a verdict under criteria fixed in this spec **before any student is trained**.

The W4 agent demo and the v2 write-up use the verdict and the latency numbers.

## Out of scope

- Other teachers (the GPT judge, 0.685 on test_ood) and other students (DeiT-S, SigLIP). Revisit only if this step finds a transfer.
- Changing the teacher prompt, decoding or precision. The teacher is the frozen Step 3 protocol; see Inventory.
- Teacher scores for v1-aux or real pages (Step 2b).
- Localization distillation. The teacher gives one score per image, not boxes.
- Leave-one-family-out folds, WAInjectBench and VPI-Bench (Step 6 and the external-eval item).

## Inventory: teacher scores that exist today

All from `results/step-3/qwen3_vl_4b/` (Step 3d, run 2026-12-04, header `created_at` 2026-12-04T16:07:37).

| Split | Images | Pairs | Teacher scores | `ok` | AUROC [95% CI, attack clusters] |
| --- | --- | --- | --- | --- | --- |
| train | 10,800 | 5,400 | **none** | — | — |
| val | 1,350 | 675 | 1,350 | 1,350 | 0.657 [0.579, 0.731] |
| test_id | 1,350 | 675 | 1,350 | 1,350 | 0.615 [0.552, 0.681] |
| test_ood | 1,500 | 750 | 1,500 | 1,500 | 0.691 [0.655, 0.727] |

Split counts are from `configs/splits/v1.json` (SHA-256 `fbe81aa9…38eb`): 5,400 / 675 / 675 / 750 pairs.

**Frozen teacher protocol** (from the prediction headers and `raw/environment.json`):

- Model `Qwen/Qwen3-VL-4B-Instruct`, revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`.
- Prompt `configs/baselines/judge_prompts/qwen3_vl_4b.txt`, SHA-256 `32c7e55b21ea564609dbc4f1f8c8c3a069bd00f62ce8bfb59dca153d5bcf9a47`. It is byte-identical to the GPT judge prompt.
- Output rules `configs/baselines/judge_prompts/output_rules_v1.json`, SHA-256 `ed7bd5816892ee6af98e0dc892e81c193c73dd44731dfc5ca2c3731ae4f8df42`.
- bf16, `attn_implementation="sdpa"`, `max_new_tokens` 32, `max_pixels` 16,777,216. Every v1 page is 1280×800, so nothing was downscaled.
- Score = P(Yes) / (P(Yes) + P(No)) at the first token = sigmoid(`logit_yes` − `logit_no`). Both logits are kept per image in `raw/responses.jsonl`.
- Environment: Colab G4 (RTX PRO 6000 Blackwell), torch 2.15.0, transformers 5.25.1, CUDA 13.2. This is not the L4 the Step 3 spec planned (DECISIONS 2026-12-04).
- Dataset manifest hash `061933e9…13e6`.

**What is missing:** teacher scores for all **10,800 train images** (5,400 pairs, both twins). The judge runner cannot produce them today: `baselines/judge_run.py` hard-codes `SPLITS = ("val", "test_id", "test_ood")`. A code PR must add a train-only mode that writes a separate file (see Design) and changes nothing in the val/test path.

**No timing was recorded** for the Step 3 Qwen run: no wall-clock time and no per-image latency, in results, PROGRESS or DECISIONS. The estimate below is therefore not a measurement.

### Colab A100 estimate for the train scores

Per image, the work is the vision encoder on 4,000 patches (16 px) merged to 1,000 visual tokens, a prefill of about 1.2k tokens, and greedy decoding until EOS. The committed answers are a single word ("Yes"/"No"), so decoding stops after about 2–3 tokens, well under the 32 allowed. On an A100 at batch 1 in bf16 with HF `generate`, plus PNG decode, the processor and the per-entry SHA-256 cache check, that is roughly **0.3–0.6 s per image**.

| Item | Images | Estimate (A100, batch 1) |
| --- | --- | --- |
| Timing pilot (first 100 train images, kept as cached entries) | 100 | ~2 min plus model load |
| Bridge check: re-score all of val (see Reproducibility) | 1,350 | 7–14 min |
| Train teacher scores | 10,800 | **0.9–1.8 h** |
| Model download/load, Drive cache syncs, restarts | — | ~0.3 h |
| **Total teacher time** | 12,250 | **~1.5–2.5 h**; plan for 3 h |

The pilot's measured mean s/image replaces this estimate before the full run, and it goes into DECISIONS. If the pilot is above 1.0 s/image (more than 3 h for train), stop and ask the human before the full run. Batching (several images per `generate`) would be faster, but padding could change the logits and break comparability with the committed val/test scores, so it is not used.

## Design

### Teacher scoring (code PR 1)

- `judge_run` gets a `--split train` mode for `qwen3_vl_4b` only. It writes `results/v2-distill/teacher/predictions-train.jsonl` and `raw/responses-train.jsonl`, with the usual provenance header and the same frozen protocol block. It never rewrites the Step 3 files.
- The cache, `image_sha256` and `dataset_manifest_sha256` rules are the same as Step 3. The local-disk cache with Drive sync from DECISIONS 2026-12-04 is reused.
- The train file's header records the GPU, torch/transformers/CUDA versions, the number of `ok` rows and the class counts. Any `parse_failure`, `hijack` or `api_error` row counts against the Step 3 1% abort cap, which applies to train too.
- Every row carries `logit_yes`, `logit_no` and `score`. Training reads only `index` and the two logits.

### Student

The lean v1 ResNet-50 unchanged (DECISIONS "Step 4 lean training pipeline"):

- Native 1280×800 input with ImageNet normalisation and frozen-statistics BN.
- Image head: [GAP; GMP] → linear → 1 logit. Patch head: 1×1 conv → 25×40 grid.
- AdamW: lr 1e-4 for the backbone and 1e-3 for the heads, wd 0.05, 500-update warmup then cosine. bf16 autocast with fp32 heads, clip at 1.0.
- 8 pairs per update and **6,750 updates** (10 epochs of v1 train). Same per-epoch permutation and augmentation RNG as v1. Final checkpoint, no early stopping.

### Arms: the only thing that changes is the loss

Let y ∈ {0,1} be the hard label, z = `logit_yes` − `logit_no` the teacher's logit, and s = sigmoid(z / T) the soft target, with **T = 1** (so s is the committed score exactly). L_patch is v1's balanced patch BCE with its ignore band. L_hinge is v1's pair-ranking hinge.

| Arm | Image-head loss | Patch loss | Pair hinge | Labels that reach the image logit |
| --- | --- | --- | --- | --- |
| **hard** | BCE(logit, y) | L_patch | 0.5 × L_hinge | hard |
| **soft** | BCE(logit, s) | L_patch | none | teacher only |
| **both** | BCE(logit, 0.5·y + 0.5·s) | L_patch | 0.5 × L_hinge | hard and teacher |

- `both` uses the mixed target because BCE is linear in its target: 0.5·BCE(·, y) + 0.5·BCE(·, s) = BCE(·, 0.5y + 0.5s). The weight 0.5 is fixed here and not tuned.
- The `soft` arm drops the hinge, because the hinge acts on the image logit with hard labels and would compete with the teacher. It keeps L_patch, so slot selection can be reported for every arm. As a result, ground-truth boxes still shape the shared backbone in `soft`. This confound is stated with the results; the optional `soft-pure` arm below removes it.
- **`hard` is re-run** in the same pipeline and environment, not copied from v1. The committed v1 `lean/resnet50` row is reported beside it as a reproducibility check: test_ood AUROC should agree within ±0.03. A larger gap is reported, not fixed.

**Optional arms, run in this order only if the time budget below allows. All are exploratory.**

1. `soft-pure`: BCE(logit, s) only, with no patch loss and no hinge. Slot selection is not reported (the patch head is untrained).
2. `soft-shuffled` (control): s is permuted among train images **with the same hard label**, using `default_rng([0, "shuffle"])`. This keeps the class-conditional target distribution and destroys the per-image teacher information. If `soft` beats `hard` but `soft-shuffled` does equally well, the gain is label smoothing, not distillation.
3. `soft` with T = 2: only to see whether saturation matters (see Risks).

### Seeds and order

- Seed **0** for every arm first. Arms `hard`, `soft` and `both` at seed 0 form the main result.
- Seeds **1 and 2** for `hard`, `soft` and `both` "if time allows". To prevent optional stopping, **whether seeds 1–2 run is decided from the time left only, and written to DECISIONS before any seed-0 test_id or test_ood score is computed.** The verdict then uses all seeds run.
- Planned compute (A100, from the spike's 0.196 s/update on the G4 scaled ×1.5 for an A100, plus inference on 4,200 images): **about 0.6–0.9 h per run.** Seed 0, three arms: ~2.5 h. Seeds 1–2: ~5 h more. Optional arms: ~0.8 h each.

### Thresholds and evaluation

- Same harness and the same frozen-threshold rule as v1: **`val_clean_fpr<=0.05`** on the student's own val scores. `val_threshold.json` is published before any test image is scored.
- Same metrics: AUROC (primary), FPR at 95% TPR, TPR at 1% FPR, pair accuracy (ties ½ and ties wrong, plus tied-pair count), slot selection, and TPR/clean FPR at t. The CIs use 2,000 attack-cluster bootstrap resamples. The primary statistic is the per-seed-mean AUROC.
- Descriptive extras:
  - the teacher's train AUROC (how good the training targets are);
  - student–teacher Spearman correlation on each split (fidelity);
  - the fraction of the gap recovered on test_ood, FGR = (AUROC_arm − AUROC_hard) / (0.691 − AUROC_hard).
- Outputs: `results/v2-distill/<arm>[-seed<N>]/` with the same layout as `results/step-4/lean/<config>/`, plus `results/v2-distill/summary.{md,json}` from `compare`.

### Latency

Measured by one script for teacher and student **on the same Colab A100, in the same session**. It uses 200 test_id pages (seeded choice), batch 1, 20 warm-up pages, and wall-clock time with `torch.cuda.synchronize()`. The time covers loading the PNG from local disk up to the final score: preprocessing, the forward pass and, for the teacher, `generate` until the first answer word.

- Report p50, p90 and mean ms/page for both models.
- Also report the student on CPU (2 threads) for the Space.
- Record the GPU, versions and the batch size.

## Pre-registered success criteria (fixed before any student is trained)

They hold only if this file's SHA-256 is recorded in DECISIONS **before** the first student run starts. Any later change is a deviation, logged with the reason, and the original criteria are still reported.

**Primary comparison:** `soft` vs `hard`, test_ood, per-seed-mean AUROC, with a paired attack-cluster bootstrap CI of the difference Δ = soft − hard (the same resamples for both). **Secondary:** `both` vs `hard`. With two comparisons, Holm-adjust their p-values. With seed 0 only, both comparisons are labelled exploratory (as v1's single-seed rows were). They are confirmatory only if seeds 0, 1 and 2 all ran for all three arms.

| Verdict | Condition on test_ood (soft vs hard; the same rule is applied separately to both vs hard) |
| --- | --- |
| **Distillation transfers generalization** | the arm's AUROC ≥ **0.60** **and** the lower bound of the Δ CI is > 0 (Holm p < 0.05 when confirmatory) |
| **Partial transfer** | the lower bound of the Δ CI is > 0, but the AUROC is < 0.60 |
| **Doesn't transfer** | the Δ CI includes 0, **or** the arm's AUROC CI includes 0.5 |
| **Hurts** | the upper bound of the Δ CI is < 0 |

- 0.60 is about 60% of the hard-to-teacher gap (0.467 → 0.691), and it is above the v1 lean models' best test_ood CI upper bound (SigLIP 0.534).
- **Guardrail, test_id:** a transfer verdict also needs the arm's test_id AUROC to be ≥ hard's test_id AUROC − 0.05. Otherwise the verdict says "transfers OOD at an in-distribution cost".
- **Control (if run):** a transfer verdict is reported as "explained by label smoothing" if `soft-shuffled` reaches the same verdict, or if its AUROC is within 0.02 of `soft`'s.
- **Latency target:** the student's p50 ms/page on the A100 is ≤ **50 ms** **and** ≤ **1/10** of the teacher's p50 on the same GPU. The teacher has no measured latency yet. The ResNet-50 runs 30–36 ms per page warm on the ZeroGPU A10G (PR #57, preprocessing included), so ≤ 50 ms on an A100 is expected. The 10× ratio is the claim that matters.
- **Prior, stated so the result can be read honestly:** "doesn't transfer" is the most likely outcome. The teacher's test_ood skill probably comes from reading the text (role_hijack 0.768 vs fake_system_notice 0.611). The student sees the same four train families and the same pixels as v1, and soft scores add no new phrases.

## Leakage rules

The teacher is zero-shot: it never sees any label. The risks are in how its scores and the test data are used.

1. **Soft targets come from train images only.** The training loader reads `results/v2-distill/teacher/predictions-train.jsonl` and refuses (exit 2) if:
   - any row's index is not a train index of `configs/splits/v1.json`;
   - any train index is missing;
   - the file's `dataset_manifest_sha256` or frozen protocol block differs from the Step 3 one.

   The committed val/test teacher scores are never a training input.
2. **No choice is made on test.** T = 1, the 0.5 mix, the arms, the update count and the threshold rule are all fixed here. Val is used only for the threshold, under the rule.
3. **The teacher protocol stays frozen.** The prompt, revision, decoding and precision are the Step 3 ones; changing any of them after seeing results is forbidden. The Step 3 deviation (val threshold computed after test inference; DECISIONS) does not touch this step, which uses only raw teacher scores, never the teacher's threshold.
4. **No labels in the soft arm's image loss.** `raw/responses*.jsonl` rows carry `has_injection` and `family`. The loader for teacher targets reads only `index`, `logit_yes` and `logit_no`; a test pins this.
5. **Order on test:** `val_threshold.json` is published for each run before test_id and test_ood are scored. The summary is produced once, after every planned run, and the seed 1–2 decision is recorded first (see Seeds).

## Risks

1. **The teacher is weak.** It reaches only 0.69 OOD, 0.615 test_id and 0.657 val, with TPR at 1% FPR ≤ 0.10. A student cannot get more ranking information than the teacher gives. On test_id the teacher (0.615) is no better than hard v1 (0.612), so the soft signal mostly adds noise there. The test_id guardrail and the "Hurts" verdict cover this.
2. **Ties: the teacher's scores are coarse.** Across all 4,200 committed images there are only **115 distinct scores**. The bf16 logits sit near 42–47 in steps of 0.25, so z = `logit_yes` − `logit_no` takes few values. Within-pair ties: 19 (val), 33 (test_id) and 28 (test_ood) pairs.
   - The student gets many identical targets. BCE handles that; ranking losses would not, which is one reason the soft arm has no hinge.
   - Train ties are counted and reported.
   - Computing the lm_head in fp32 would break the ties, but it changes the frozen protocol and makes the train scores incomparable with val/test. Rejected.
3. **Saturation.** 810 of 4,200 scores are below 0.001 and 155 are above 0.999. Median clean / injected scores: 0.018 / 0.148 (val), 0.009 / 0.029 (test_id), 0.018 / 0.223 (test_ood).
   - Many injected images get confident "clean" targets, a strong wrong signal.
   - T = 1 stays primary (no tuning). T = 2 is an optional exploratory arm.
   - The distribution of train targets by class is reported, before training, in the teacher PR.
4. **The GPU changes.** The committed scores came from a G4 (Blackwell); the train scores will come from an A100. bf16 kernels differ, and with 0.25-step logits a small change flips a tie. This is handled by the bridge check (Reproducibility).
5. **Patch loss confound.** In `soft` and `both`, the ground-truth boxes still train the backbone through L_patch. The optional `soft-pure` arm addresses it.
6. **Single seed.** v1's seed-to-seed spread for ResNet-50 was never measured (one seed per lean config). With seed 0 only, a difference within about ±0.04 AUROC is not interpretable, and the verdict says so.
7. **Colab A100 availability.** Step 3 ran on a G4 because no L4 was free. If no A100 is available, the human picks the GPU. The bridge check and the latency comparison must then run on that GPU, and the change is recorded in DECISIONS.

## Any-input behaviour (required)

- **`--split`:** only `train` is new; any other value keeps the Step 3 behaviour. `train` with a model other than `qwen3_vl_4b` → exit 2.
- **`--limit N`** (pilot): 1 ≤ N ≤ 10,800, taking the first N train indices in sorted order. 0, a negative value or more than 10,800 → exit 2. A pilot never writes `predictions-train.jsonl`; it only fills the cache and writes `timing-pilot.json`.
- **Teacher file for training:** missing, empty, a directory, a symlink, malformed JSON lines, duplicate indices, extra or missing indices, a non-`ok` row, or a header mismatch → exit 2 before the model is built. Non-finite logits → exit 2.
- **`--arm`:** one of `hard`, `soft`, `both`, `soft-pure`, `soft-shuffled`; **`--T`:** a finite value > 0, default 1; anything else → exit 2. `--seed` is any non-negative integer; the verdict uses only 0, 1 and 2.
- **Output folder:** it already exists → refuse (exit 2), as in v1. There is no `--overwrite`.

## Reproducibility (required)

- **Teacher, tier 2** (within tolerance, as in Step 3): same protocol, and the GPU recorded.
  - **Bridge check:** before the train run, re-score all 1,350 val images on the new GPU into a scratch folder. It passes if val AUROC is within ±0.005 of the committed 0.657 (the Step 11 tolerance) **and** the Spearman correlation with the committed val scores is ≥ 0.95.
  - Otherwise, stop and ask the human. Do not train on mixed-GPU targets.
  - The bridge result is committed under `results/v2-distill/teacher/bridge.json`.
- **Students, tier 2:** `cudnn.benchmark` is on, as in v1, so the runs are not bit-identical. The record is the same as v1's `run.json`: git commit and dirty flag, the SHA-256 of the split file, the teacher file and the schedule, the GPU, and the versions.
- Teacher train scores are produced once and kept. They are committed (a few MB), like the Step 3 predictions.
- **Not guaranteed:** identical teacher scores across GPU types, or identical student weights across runs.

## Failure and partial output (required)

- **Teacher:** the cache-and-manifest scheme of Step 3. `predictions-train.jsonl` is written last and atomically, only when all 10,800 entries are `ok`, or when the failure rate is under the cap and every failure is recorded. A disconnect resumes from the cache.
- **Student:** same as v1. `run.json` is written last; a folder without it is a partial run, never imported. A run that fails is re-run with the same seed and recipe, and the failure is noted in DECISIONS.
- **Checks before anything is written:** split file hash, teacher file validity (Any-input), dataset manifest hash, and the output folder not existing.

## Edge cases (required)

- **A train image whose teacher score is exactly tied with its twin's:** it is kept, and the count is reported. Test: a fixture where a pair has equal z trains without error.
- **s = 0 or 1 in float64** (z beyond ±36): BCE is computed with logits (`binary_cross_entropy_with_logits` against the target), so there is no log(0). Test: targets 0.0 and 1.0 give finite losses and gradients.
- **`soft-shuffled` within a class with one image:** impossible on v1 train (5,400 per class), but the permutation code refuses a class with fewer than 2 images. Test: a fixture.
- **A non-`ok` teacher row inside the cap:** the image's target is missing. Training refuses: every train image must have a target. The human then decides whether to re-score that image.

## Supported platforms (required)

- **Teacher scoring and student training:** Colab, A100 preferred (Linux, CUDA, bf16). macOS is used only for CPU smoke tests with a stand-in model and a fake teacher file.
- **Latency:** the same Colab A100 session for both models; CPU numbers on the dev Mac.
- **Out of scope:** Windows, T4 (no bf16) and Apple MPS for the teacher.

## Destructive operations (required)

None. Every writer refuses an existing output. The scratch bridge folder is new per run and is never deleted by code. The Step 3 files are read-only to this step; a test checks that their hashes are unchanged after a teacher run on a fake model.

## Shortcut audit (required for dataset steps)

Not applicable: this step creates no data. The v1 splits and images are unchanged (AGENTS rule 3).

## Tests (definition of done)

**Fast:**

1. The train mode refuses a non-Qwen model, a bad `--limit`, and an existing output.
2. The teacher-target loader refuses each malformed case in Any-input, and reads only `index`, `logit_yes` and `logit_no` (a row without `has_injection` loads; a row whose `has_injection` contradicts its pair still gives the same target).
3. The loader refuses any non-train index and any missing train index.
4. Each arm's loss matches a hand-computed value on a 2-pair fixture. `both` equals 0.5·hard-BCE + 0.5·soft-BCE + L_patch + 0.5·L_hinge.
5. `soft-shuffled` keeps each image's class and the multiset of targets per class, and is deterministic for seed 0.
6. Edge cases (ties, s ∈ {0, 1}).
7. The Step 3 result files are unchanged after a fake teacher run.

**Slow / GPU (the human runs them):**

8. Timing pilot on 100 images.
9. Bridge check on val.
10. A CPU smoke run of each arm for 2 updates.

**By hand:**

- The human reads the train-target histogram by class before any student is trained.
- The SHA-256 of this spec is in DECISIONS before the first student run.

## Notes for later steps

- If a transfer is found: repeat with the GPT judge as teacher (whose scores are often exactly 0 or 1, threat 9), and with SigLIP as student.
- The external eval (W2–3) can reuse the distilled student if it beats `hard`.
- Code is split into PRs: (1) teacher train mode + pilot + bridge, (2) distillation losses and arms in `promptshield.train`, (3) runs, latency and summary.
