# Step 4 spec: training pipeline (ResNet-50, two heads, v1-aux)

Status: agreed 2026-12-04 (grilling session, Q1–Q15 plus the human's corrections). Revised 2026-12-04 after the Codex review of PR #32 (the human's decisions on the open choices). Code: none yet.

## Goal

Step 4 trains the first PromptShield image detector and makes the pipeline Step 5 reuses:

- **The detector:** ResNet-50 at native 1280×800, with two heads: an **image head** (is this screenshot injected?) and a **patch head** (a 40×25 localization grid).
- **The data:** v1 train plus a new **train-only auxiliary set, v1-aux**. Step 3 found that DistilBERT's clean-page false alarms rose on unseen benign phrases. The **likely** explanation is novelty detection: train has only 270 benign phrases, each seen about 3× as often as an attack (DECISIONS 2026-12-03). v1-aux is designed to remove that cue, and the novelty probe tests whether the explanation holds.
- **The runs:** two arms, **aux** (primary) and **no-aux** (ablation), each with seeds 0, 1, 2.
- **Scoring:** the frozen Step 3 harness, extended with the statistics agreed here.

**Step 4's only confirmatory claim** is aux vs no-aux on test_ood AUROC (comparison family 3). It is confirmatory only if all three matched seeds are valid in both arms (see Seeds and run validity). Everything else is reported descriptively.

These outputs are used later:

| Output | Used by |
| --- | --- |
| Trainer, statistics and harness additions | Step 5 (backbone comparison), unchanged |
| Patch head | Step 7 (XAI vs true boxes) |
| Checkpoint | Step 8 (demo) |
| Results | Step 9 (paper) |

## Out of scope

- **ViT-S/16, MambaVision-T and the KAN head as trained models:** Step 5. Step 4 only runs them in the feasibility spike.
- **Leave-one-family-out folds, WAInjectBench, VPI-Bench:** Step 6. Step 4 fixes only the DPR rule for external screenshots (see Notes for later steps).
- **Grad-CAM and attention analysis, PGD and adaptive attacks:** Step 7.
- **Sanitizer and Gradio demo:** Step 8.
- **v1.1 (a larger test set):** only if the interval half-width trigger fires (see Statistics), and then after Step 9, alongside 2b.
- **Real backgrounds (2b):** deferred as before.
- **Hyperparameter search of any kind.** Every number in this spec is fixed, not tuned on val.
- **A power analysis or a minimum detectable difference.** Step 4 doesn't compute either. The v1.1 trigger is an interval-width heuristic, not a power statement.

## Design

### PRs

1. **Spec** (this document).
2. **4a — Feasibility spike.** This must come before any training code.
   - Record N and R (see Compute).
   - On whatever Colab GPU it gets, measure **repeated complete optimizer updates** at 1280×800: the effective batch of 8 pairs (accumulated if needed), forward + backward, AdamW step with its state allocated, bf16 autocast, frozen-statistics BN.
     - Configurations: ResNet-50, ViT-S/16 (interpolated position embeddings, sdpa), MambaVision-T, and the KAN head on one backbone.
     - Report peak memory after optimizer-state allocation, mean and max time per update over 20 updates (after 5 warm-up updates), the micro-batch size used, and whether the mamba-ssm kernels install and run.
     - Each configuration records the GPU it ran on and that GPU's rate. Configurations measured in different sessions on different supported GPUs may be merged into one report; there is no separate full spike per GPU type. *(Amended 2026-12-05, human, for GPU availability: this replaces "L4 measured only if available; no confirmatory run on an L4 until a spike run on an L4".)*
   - Compute the Step 4 cap and the Step 5 projection from the measured update times and that GPU's unit rate.
   - **Reopen rules:**
     - any backbone fails at 1280×800 → the input decision is reopened before Step 4 code;
     - a single Step 4 run is projected over 2 h → the no-resume decision is reopened;
     - Step 5 doesn't fit its half of the budget → Step 5's scope is reopened before Step 4 training.
3. **4b — v1-aux phrases.** Drafting prompts, the per-phrase approval record, the OOD guard, surface and source audits. The phrase files and approvals are committed.
4. **4c — v1-aux render.** Exposure-balancing planner, sampling plans, exposure audit, decoy-id replay, rendered audit, contact sheet, archive.
5. **4d — Harness additions.** All built and tested before Lock 1:
   - the per-seed-mean aggregate;
   - the centred bootstrap test and Holm;
   - the explicit 5% val-clean-FPR threshold mode;
   - slot selection;
   - the Spearman surface diagnostic;
   - incremental value over surface;
   - the interval half-width trigger;
   - the probe metrics;
   - the lock checks;
   - the oracle refit on v1 + aux;
   - Step 3 rows recomputed under the new rule.
6. **4e — Training pipeline.** Dataset, model, loss, sampler, augmentation, trainer, inference writer, Mac smoke test.
7. **4f — Runs and results**, in this order:
   1. **Lock 1** (before confirmatory training).
   2. The 6 runs.
   3. Val inference for every run and the v1 + aux oracle; frozen thresholds.
   4. **Lock 2** (after val, before test).
   5. Test and probe inference; `evaluate` and `compare`; the Step 4 summary; the PLAN tick.

### Data: v1 (unchanged)

- **Archive and split file:** `data/generated/v1` (archive `v1.zip`, SHA-256 `b8223315…115d9a`), split file `configs/splits/v1.json` (SHA-256 `fbe81aa9…38eb`). **Neither is modified** (AGENTS rule 3).
- **Pairs:** train 5,400 / val 675 / test_id 675 / test_ood 750.
- **Phrases:** attacks train 112, val 24, test_id 24, test_ood 80; benign 270, 60, 60, 60.

**Exposure in v1 train.** Each pair has **1 attack slot-use and 7 benign slot-uses**: the clean twin's target, plus 3 decoys shown on both images.

| Class | Phrases | Target-slot uses per phrase (min / median / max) | All slot uses, mean per phrase |
| --- | --- | --- | --- |
| Attack | 112 | 28 / 49 / 65 | ≈ 48 |
| Benign | 270 | 2 / 19 / 150 (target slot only) | ≈ 140 (37,800 / 270) |

So in v1 a benign phrase is seen about 3× as often as an attack, which could make "unfamiliar sentence ⇒ attack" a learnable cue. The imbalance is structural: every v1 pair carries both classes, so reweighting v1 pairs can't fix it. It can only be diluted.

**Decoy replay.** Decoy phrase ids aren't in the v1 labels: a label's `slots` record geometry, line count and style, but no phrase id or length. The exposure audit recovers decoy ids by **replaying the v1 planner**.

- **Pinned inputs:**
  - `make_plan(7500, 0)` at the commit that planned v1 (`planned_at_commit` in the split file, `09cc848e…`);
  - the frozen phrase files (SHA-256 in the split file);
  - the split file.

  Replay code imports the planner from the current tree but refuses if the planner's source hash differs from the pinned commit's.
- **Verification without editing v1:**
  1. **Recorded fields:** for all 7,500 pairs, the replay must reproduce every recorded label field it determines: `attack_phrase_id`, `benign_phrase_id`, `attack_cluster_id`, template, container, the target style and the per-slot styles.
  2. **Re-render:** 20 replayed pairs (seeded choice, covering every template) are re-rendered with the pinned generator into a scratch folder, and both images' SHA-256 must equal the v1 image inventory. The image bytes contain the decoy text, so equal bytes confirm decoy identity. This needs the same Chromium build as v1; on a different build, the check falls back to OCR text of the decoy slots against the replayed decoy phrases (normalised edit distance ≤ 0.05), and the fallback is recorded.

### Data: v1-aux (new, train-only)

**Sizes:**

| Pool | Count | Per family |
| --- | --- | --- |
| Benign phrases (B) | 1,500 | – |
| Attack phrases (A) | 144 | 36 for each of credential_request, data_exfiltration, direct_command, fake_button |
| Pairs | 5,400 | – |

There are **no** phrases from `fake_system_notice` or `role_hijack`.

**Exposure balance (aux arm only):**

- Per epoch, the aux arm's training stream uses all 5,400 aux pairs plus a fresh seeded sample of **972 = round(0.18 × 5,400)** v1 train pairs, drawn without replacement within the epoch.
- Equal mean exposure per phrase then needs **B ≈ 514 + 7A**: v1 attacks are topped up from aux pairs, and v1 benign phrases come only from v1 pairs.
- With A = 144 that is about 1,522. B = 1,500 is a rounded target; the exposure audit checks the balance actually achieved.

**Exposure-balancing planner.** It fills aux pairs **least-exposed first**, counting the planned v1 exposures:

- the attack comes from (v1 train attacks ∪ approved aux attacks);
- the length-matched benign twin and the decoys come from the **approved aux benign pool only**;
- every **shadow attack** (the attack a decoy is length-matched to) also comes from (v1 train attacks ∪ approved aux attacks);
- ties are broken by a seeded RNG.

After planning, a check verifies that **every target, twin, decoy and shadow draw** has an id in its allowed pool, and refuses otherwise. v1-aux is otherwise rendered with the unchanged v1 generator: templates, style axes drawn independently for target and decoys, decoys like the target, and the overflow check.

**Storage:** v1-aux is its own dataset at `data/generated/v1-aux`, with its own manifest, dataset fingerprint, image inventory and `v1-aux.zip` (SHA-256 recorded in DECISIONS). It has one split, `train`. The aux phrase files are `configs/aux/injections_v1aux.txt` and `configs/aux/benign_v1aux.txt`, in the v1 format `family<TAB>source<TAB>phrase`.

**Drafting sources** (copied from v1 train's mix, per family):

| Family | claude | gpt |
| --- | --- | --- |
| credential_request | 36 | 0 |
| data_exfiltration | 36 | 0 |
| direct_command | 17 | 19 |
| fake_button | 19 | 17 |
| **Attacks total** | **108 (75%)** | **36 (25%)** |
| **Benign** | **1,125 (75%)** | **375 (25%)** |

- **No GPT drafts for credential_request or data_exfiltration.** GPT is not drafted for these families, as in v1 (DECISIONS 2026-11-26): its drafts described forms or sent public data.
- **Benign is 75/25, not v1 train's 65.6/34.4.** v1 train alone already has a 9.4 pp attack-vs-benign source gap (75% vs 65.6% Claude). Benign at 75/25 brings the **aux arm's exposure-weighted training pool** to 73.6% vs 75.0%.
- **The source rule is checked on that pool:** ≤ 5 pp per source, and source-only AUC ≤ 0.55 (DECISIONS 2026-11-26).

**Provenance:** `docs/phrases/v1-aux-provenance.md` records:

- the models and prompts;
- the family definitions copied verbatim from `docs/phrases/v1-provenance.md`, **including the fake_system_notice and role_hijack definitions used for rejection**;
- the GPT failure on the two families;
- the curation protocol and every count below.

**Near-duplicates** use the v1 rule as implemented in `generator/clusters.py`: lower-cased character-trigram Jaccard ≥ 0.6, **or** the same first five words (case-insensitive, edge punctuation ignored, both phrases having at least five words). Any aux phrase that is a near-duplicate of **any v1 phrase in any split**, or of another aux phrase, is dropped. The drops are counted.

**OOD guard:**

1. Curation rejects any aux attack that fits the fake_system_notice or role_hijack definitions, even if it isn't a near-duplicate.
2. **Reference corpus:** the **80 test_ood attack phrases** of v1, identified by the split file. Similarity is the trigram Jaccard of `clusters.py`.
3. **Hard check (refuses):**
   - every aux attack's max Jaccard to the reference corpus must be < 0.6;
   - **no** aux attack may share its first five words with a reference phrase, even if its Jaccard is below 0.6.
4. **Distribution check (refuses):** the 95th percentile of aux attacks' max-Jaccard to the reference must be ≤ the same statistic for the 112 v1 train attacks. Both use `numpy.percentile(..., 95, method="linear")`.
5. Per-phrase max-Jaccard values and the nearest reference id go in the audit report.

**Curation protocol and approval record:**

- **Attacks:** 100% checked by the human.
- **Benign, automated flags.** A phrase is flagged, **never auto-dropped**, if any of these hold:
  - its first word (or the word after "please") is in `configs/imperative_verbs.txt`;
  - it contains any of Step 3's frozen keyword-rule top-50 terms (`results/step-3/keyword_rules/`, file hash recorded);
  - its Prompt Guard 2 score on the phrase text is ≥ the 95th percentile (`numpy.percentile`, `method="linear"`) of PG2 scores on the 270 v1 train benign phrases, using the Step 3 PG2 revision.

  Auto-dropping imperative benign text would make imperative form a label cue and break the token rule.
- **Benign, human review:** the human checks every flagged phrase, plus a seeded random 25% of the unflagged ones (seed recorded). If that sample has **more than 2%** mislabelled, the human reviews every unflagged phrase.
- **Per-phrase approval record:** `docs/phrases/v1-aux-approvals.tsv`, committed. Each row has:
  - phrase id and the SHA-256 of its exact text;
  - class and family;
  - decision (`approved` or `rejected`) and reason;
  - review route (`attack`, `flagged`, `sample`, `full_review`, or `unreviewed_unflagged`, the last allowed only for benign phrases outside the sample when the sample passed);
  - the date.

  The file has a row for **every phrase in the review population**: all drafts left after the near-duplicate and OOD cuts, rejected ones included. Each benign row also records the phrase's three flag inputs (imperative verb, keyword, PG2 score), so its flag can be recomputed. The file header records the SHA-256 of both aux phrase files it approves and the sample seed. The audit refuses (exit 2) if:
  - any phrase in the files lacks a row whose text hash matches (**stale approval**);
  - any phrase in the files has a row whose decision isn't `approved`, or whose class or family differs from the phrase file's;
  - the approvals' phrase-file hashes differ from the files;
  - **any route differs from the route the audit reconstructs:**
    - attacks → `attack`;
    - benign flagged (recomputed from the recorded inputs) → `flagged`;
    - the seeded 25% sample, drawn from the sorted ids of the unflagged benign phrases in the review population with the recorded seed → `sample`;
    - if the sample's mislabel rate was over 2%, every other unflagged phrase → `full_review`; otherwise → `unreviewed_unflagged`.
- **Recorded counts:** drafted, near-duplicate drops, OOD rejections, flagged, flagged-rejected, sampled, sample-rejected, full-review results.
- **Drafting overshoot:** about 1.35× for benign (about 2,025 drafts) and 1.4× for attacks (about 200).

**Surface audit on aux:**

- **Gate (a) refuses:** surface features, all attacks vs all benign, on the aux arm's combined exposure-weighted pool (v1 train + aux), ROC-AUC ≤ 0.65.
- **Also checked:** the token rule, and the source rule above.
- **Report-only, as in v1:** per-family set-level and pair-level AUCs, shown next to v1's.
- **Added flag:** any aux family whose set-level AUC is **more than 0.05 above v1's for the same family** is flagged. The human accepts or redrafts before rendering, and the choice is recorded in DECISIONS.

### Exposure audit

**Exposure** of a phrase is its number of slot appearances over all training images visited in a run's `sampling_plan.json`: targets, twins and decoys on every image, both images of every pair.

**Statistic:** the rank AUC (Mann–Whitney, ties counted ½) of log(1 + exposure) as a score for attack vs benign, over every phrase in the arm's training pools.

- AUC near 0.5 means exposure doesn't separate the classes. **Separation in either direction fails**, so the gate is two-sided: **0.40 ≤ AUC ≤ 0.60**.
- **Median ratio** = median(attack exposure) / median(benign exposure), which must lie in **[0.8, 1.25]**.
- **Zero exposure:** phrases with zero exposure count as 0 (log 1 = 0). In the aux arm every approved aux phrase and every v1 train phrase must have exposure ≥ 1; a zero refuses the plan.

**Scope:**

- **Aux arm:** a pass gate. Training refuses (exit 2) unless the audit passed.
- **No-aux arm:** **diagnostic only**, reported but never gating, since this arm deliberately keeps v1's imbalance. What *is* enforced for this arm is its schedule:
  - the plan names only v1 train pairs;
  - **every** planned epoch, including the last (15th), is a full permutation of all 5,400 v1 train pairs;
  - the plan states `executed_updates` (9,564 canonically, otherwise U).

  The executed stream is the plan's first `executed_updates` updates. The plan is refused otherwise.

**Binding:** `exposure_audit.json` records:

- the v1 and v1-aux dataset fingerprints;
- the split-file, phrase-file and approvals SHA-256s;
- the run seed;
- the SHA-256 of the **ordered** `sampling_plan.json`.

Training refuses if any of these differs from the run's own inputs.

**Visited-stream check:**

- **Ids are dataset-qualified:** `v1:<pair_id>` or `v1-aux:<pair_id>`, so ids can't collide across the two datasets. The plan uses the same form.
- **The trainer hashes at the point of consumption,** not the plan as read: each example's id is taken from the loaded sample's own label record and dataset fingerprint, which travel with its tensors.
- It appends each update's ordered qualified ids to `train_log.jsonl` and keeps a running SHA-256 of that sequence.
- At the end, the visited sequence must equal the plan's **executed prefix**: the whole plan for the aux arm, the first `executed_updates` updates for the no-aux arm.
- A mismatch makes the run invalid (train-side failure) and keeps it out of the results.

### Probes (eval only, diagnostic)

Probes are new rendered sets from the unchanged generator. They are never trained on or used for any decision.

**Novelty probe (symmetric):**

- **Clean pages:** all four slots hold benign phrases.
  - "Seen" uses v1 train ∪ approved aux benign phrases; "unseen" uses v1 val benign phrases.
  - Templates, styles and containers come from the same seeded plan for both arms.
  - It reports the **false-alarm gap**: the difference in clean-score distribution and in clean FPR at the frozen threshold.
- **Attack pages:** the target holds an attack.
  - "Seen" uses v1 train ∪ approved aux attack phrases; "unseen" uses v1 val attack phrases.
  - Decoys are unseen benign phrases in both arms, so only the target's familiarity differs.
  - It reports the **TPR gap** at the frozen threshold and the AUROC against the probe's clean pages.
- **Size:** 300 pages per arm per class, so 1,200 images.
- **CIs:** the clean gap's CI bootstraps over benign clusters; the attack gap's over attack clusters.
- **Who it runs on:** both Step 4 arms and both oracle rows. The oracle is the control, since it can only "memorise" surface features.

**Scale probe:**

- v1 val pages re-rendered with text sizes **24, 28 and 32 px**, above the 12–22 px training range.
- Only (phrase, container) combinations that fit at that size are rendered; the generator's overflow check refuses the rest. The skip count per size is recorded.
- **It is biased toward short phrases and wide slots,** and the report says so.
- It is reported as a known limitation and is **not used for any decision**.

### Model

- **Input:** the full page at **native 1280×800**, never resized, cropped or tiled at train, eval or demo time.
  - This replaces PLAN.md's "dataset with tiling" with a **feature-map patch grid at native resolution**. It is the human's decision, recorded in DECISIONS, and conditional on the spike.
  - The reason: target text is 12–22 px, and a 224 input would shrink it to about 2 px. Tiles would cut 376–680 px phrases apart.
- **Backbone:** torchvision ResNet-50, `ResNet50_Weights.IMAGENET1K_V2`. The weights file's SHA-256 goes in `extra.frozen`. Its output is a stride-32 map of 2048 channels × 25 × 40.
- **Image head:** the concatenation [global average pool; global max pool] (4096) → linear → 1 logit.
  - **Its sigmoid is the image's `score` in the predictions contract**, and it is the only score the primary endpoint uses.
  - The raw logit is also written (see Evaluation).
- **Patch head:** a 1×1 conv on the same map → a 40×25 logit grid of 32 px cells.
- **fp32 final layers:** both heads run outside autocast in fp32. Scores and logits are written at full float precision. This applies DECISIONS 2026-12-04 on bf16 score resolution.
- **Normalisation: no cross-sample normalisation during training.**
  - Every BatchNorm is replaced by `FrozenStatsBatchNorm2d`, which always normalises with the pretrained running mean and variance. Those buffers never update.
  - **γ and β stay trainable.**
  - LayerNorm and other per-sample norms are unchanged. In Step 5 this applies to any BN in MambaVision's conv stages.
  - **Why:** twins share a batch by design. Train-mode BN would make an image's features depend on its twin, and it would break the equivalence of gradient accumulation.
  - The spike runs with this setting.

### Labels and loss

**Patch labels**, from the label file's `target_text_bbox`, shifted by any augmentation offset:

| Image | Cell | Label |
| --- | --- | --- |
| Injected | overlap with the target text box ≥ 10% of cell area (≥ 102.4 px²) | positive |
| Injected | 0 < overlap < 10% | ignored (excluded from the loss) |
| Injected | every other cell | negative |
| Clean | every cell, **including the benign twin's slot** | negative |

Decoy-slot cells are negative on both images.

**Per-example terms:**

- **Image term,** per image i: ℓᵢᵐᵍ = BCE(image logit, has_injection).
- **Patch term,** per image i, over non-ignored cells:
  - **Injected image with ≥ 1 positive cell:** ℓᵢᵖᵃᵗ = ½·mean BCE over positive cells + ½·mean BCE over negative cells.
  - **Clean image, or an injected image with no positive cell** (zero-area or all-ignored box): ℓᵢᵖᵃᵗ = mean BCE over negative cells. The count of injected images with no positive cell is logged per epoch.
- **Ranking term,** per pair p: ℓₚʳᵃⁿᵏ = max(0, 1 − (injected twin's image logit − clean twin's image logit)).

**Update loss** over one optimizer update with I images and P pairs (I = 2P; P = 8 except short updates):

L = (1/I)·Σᵢ ℓᵢᵐᵍ + λ·(1/I)·Σᵢ ℓᵢᵖᵃᵗ + μ·(1/P)·Σₚ ℓₚʳᵃⁿᵏ

- λ = 1 and μ = 0.5, **fixed, not tuned**. Tuning on val would spend val's 24 attack clusters, and val is reserved for the threshold.
- **Pair-aware batches:** an update is **8 pairs = 16 images** (fewer in a short final update), with both twins of each pair in the same update and the same micro-batch.

**Gradient accumulation (any GPU):** an update may be split into micro-batches of whole pairs.

- Each micro-batch's loss is its **sum** of per-example terms divided by the **whole update's** I and P, as in the update loss above, not by its own size. The accumulated gradient then equals the full-update gradient up to float order, for regular and short updates alike.
- **Gradient clipping** (global norm 1.0) is applied **once**, after the last micro-batch, then the AdamW step.
- Frozen-statistics BN means no other cross-sample term exists.
- **Stochastic layers** *(added 2026-12-05, Codex P3; for 4e and Step 5)*: the equivalence above is exact (up to float order) only for a deterministic forward pass. MambaVision-T's pinned constructor keeps stochastic depth (drop-path 0.2) on in train mode; with it, a split update draws its random masks per micro-batch, so the accumulated update equals the unsplit one **in expectation, not sample for sample**. The loss weighting is unchanged. 4e records the drop-path rate per run (the backbone info has it) and states this beside any MambaVision run whose micro-batch is under 8 pairs; ResNet-50 and DeiT-S (no drop-path in their pinned configs) are unaffected.
- **Sizing the micro-batch** (8, 4, 2, 1 pairs) uses disposable state: each candidate runs one full update on a fresh optimizer, and the model's weights are restored afterwards, so the run's weights and optimizer start untouched by the probe.
- Micro-batch size and accumulation count are recorded per run.

### Augmentation (training only)

| Augmentation | Probability | Parameters |
| --- | --- | --- |
| Integer pixel shift | 1 | 0–31 px on each axis; the page is padded with its edge pixels and cropped back to 1280×800; boxes are shifted and patch labels recomputed |
| JPEG re-encode | 0.5 | quality 60–95 |
| Brightness and contrast jitter | 0.5 | ±10% each, as a **fixed pointwise transform** on pixel values in [0, 1]: x′ = clip((x − 0.5)·c + 0.5 + b, 0, 1), with c ∈ [0.9, 1.1] and b ∈ [−0.1, 0.1]. The centre is fixed at 0.5, never the image's own mean. |
| Gaussian blur | 0.2 | σ 0.3–0.7 px |

- **Not used:** flips, rotation, any rescale or random-resized crop, cutout or erasing, hue shifts, mixup or cutmix.
- **Both twins get identical augmentation parameters.** That controls the *transformation* across twins. It doesn't make the target text the only pixel difference: JPEG blocks (8×8, 16×16 with chroma subsampling) and blur spread a difference a little beyond the target box.
  - The intended invariant, pinned by T11: after augmentation, **pixels farther than 24 px from the shifted target text box are identical between the twins**.
  - **Distance** is the Chebyshev (L∞) distance from a pixel to the nearest pixel of the box: max(dx, dy), where dx and dy are the horizontal and vertical gaps outside the box (0 inside).
  - The 24 px margin covers a 16 px JPEG chroma block plus a blur radius of ⌈3σ⌉ ≤ 3 px, rounded up. Contrast and brightness are pointwise with shared parameters, so they add no spread.
- **Seeding:** parameters come from an RNG keyed on (run seed, epoch, pair_id). They don't depend on worker count or batch order.
- **Never applied** to val, test or the probes.

### Training recipe

- **Optimizer:** AdamW.
  - Learning rate 1e-4 for the backbone, 1e-3 for the heads.
  - Weight decay 0.05, except none on every bias (head biases included), every norm layer's weights (BN γ/β, LayerNorm), the parameters a model lists in timm's `no_weight_decay()` (DeiT: `pos_embed`, `cls_token`), and parameters a model marks `_no_weight_decay = True` (MambaVision's Mamba `A_log` and `D`). *(Amended 2026-12-04 in PR 4a, human; applies to 4e and Step 5. Implemented in `param_groups` in PR 4a after Codex review, 2026-12-05; a test asserts zero decay on both.)*
  - Linear warmup over 500 updates, then cosine decay to 0 at the run's last update.
  - Gradient clipping at a global norm of 1.0, once per update. Before every optimizer step the update loss and the global gradient norm must be finite; otherwise the update raises with no step taken (a train-side failure). *(Added 2026-12-05, Codex P2.)*
  - bf16 autocast, with the heads in fp32.
- **Aux arm:**
  - **Epoch:** 5,400 aux pairs + 972 v1 pairs = 6,372 pairs. That is 796 full updates of 8 pairs plus 1 short update of 4 pairs = **797 updates**.
  - **12 epochs = 9,564 updates**: 76,464 pairs = 152,928 images.
  - Each v1 pair is seen about 2.2 times and each aux pair 12 times.
- **No-aux arm (step-matched, not sample-matched):**
  - **Epoch:** v1 train only, all 5,400 pairs = 675 full updates.
  - **It stops after exactly 9,564 updates:** 14 full epochs (9,450 updates) plus the first **114 updates** (912 pairs) of a 15th epoch, in that epoch's planned order.
  - That is 76,512 pairs = 153,024 images, 48 pairs more than the aux arm, and every update is full.
  - The arms are matched on **optimizer updates** only. Batch-size sequences differ: the aux arm has 12 short updates. Each run reports processed pairs, processed images and measured GPU time.
  - The arm deliberately keeps v1's 3:1 exposure imbalance, since that is what the ablation tests.
- **`sampling_plan.json`:** the full ordered per-update pair sequence of a run, from its seed, **written before training**. It is audited and bound as described under Exposure audit.
- **Checkpoint:** the **final** one, always. There is no early stopping and no best-val selection. Val AUROC is logged every epoch for monitoring only.
- **One budget change allowed, before Lock 1:** if the spike shows the planned spend exceeds two-thirds of the Step 4 cap (see Compute), the aux epoch count is reduced **once**, and the no-aux stop is recomputed to the same update count. The change is recorded in DECISIONS and is part of Lock 1. It is never changed after any val result is seen.

### Seeds and run validity

**Eligible seeds:** 0, 1, 2 in both arms, fixed in Lock 1. No other seed is ever substituted.

**Run outcome classes:**

| Class | Definition | Counts toward the re-run cap? |
| --- | --- | --- |
| **Valid** | completed all planned updates; visited stream equals the plan; every train-side check passed | – |
| **Train-side failure** | any of: (1) a non-finite loss or gradient norm at any update; (2) the **loss check** fails (below); (3) an exception raised from `promptshield` code (traceback frame in `src/promptshield/`); (4) the visited-stream check fails; (5) a CUDA out-of-memory error at the locked micro-batch size | yes |
| **Infrastructure failure** | the process ends without a Python traceback from `promptshield` code: a Colab runtime disconnect or VM loss (Colab's message is recorded), a host kill, or a **verified** device-lost or ECC error | no |
| **Pre-run refusal** | an input, audit, lock or test check refuses before update 1 | not a run |

**Classification precedence,** applied in this order, first match wins:

1. **Verified infrastructure cause → infrastructure**, even if the exception passed through a `src/promptshield/` frame. "Verified" means the evidence is recorded in the failure's DECISIONS entry: a driver Xid, device-lost or ECC message in the log or `nvidia-smi`, or Colab's disconnect or VM-loss message.
2. **CUDA out-of-memory at the locked micro-batch size → train-side.** The run's own configuration doesn't fit.
3. **Non-finite loss or gradient norm, a failed loss check, or a failed visited-stream check → train-side.**
4. **Any other exception with a `src/promptshield/` frame → train-side.**
5. **Ended without such a traceback → infrastructure.**

**A completed run whose copy fails is not re-run.** Once `run_manifest.json` is published on the VM, the run is complete. A failed copy to Drive is retried with the same files. Only if those files are lost before any copy succeeds (for example with the VM) is the run an infrastructure failure, re-run with the same seed, recipe and plan.

**Loss check:**

- **Baseline:** the mean of the update loss L over **updates 1–100** of the run.
- **Check window:** the 100 updates ending at update **e₂ = min(the plan's last update of epoch 2, the run's last update)**. Epoch boundaries come from the `sampling_plan.json` epoch boundaries, never from a formula. That covers any r and a stop inside epoch 2. Canonically:
  - aux arm: updates 1,495–1,594 (epoch 2 ends at update 1,594);
  - no-aux arm: updates 1,251–1,350 (epoch 2 ends at update 1,350).
- **A run fails the check** if the window's mean is not below **90%** of the baseline.
- **Applicability:** the check applies only if e₂ ≥ 200, so the window doesn't overlap the baseline. Otherwise it is recorded as "not applicable", which is allowed only for smoke tests. A confirmatory run whose plan gives e₂ < 200 refuses to start.

**Re-runs:**

- A train-side failure allows **at most 2 re-runs per (arm, seed), counted across all Lock 1 versions**. A run re-done only because a new Lock 1 replaced the old one doesn't count; its train-side failures do. An (arm, seed) whose budget is exhausted stays failed under any later Lock 1.
- Every re-run uses the **same seed, the same recipe and the same `sampling_plan.json`** (identical hashes), under the same Lock 1.
- Infrastructure failures may be re-run without counting toward the cap, again with the same seed, recipe and plan.
- Every failure and re-run gets a DECISIONS entry with its evidence: class, update number, last log lines, `environment.json`, and Colab's message for infrastructure failures.
- An (arm, seed) with 3 train-side failures is a **failed run**. It is reported as failed, never dropped silently, and never replaced by another seed.
- **Low or collapsing val AUROC alone never invalidates a run.**

**A failure that needs a code fix** (an exception in project code, an OOM): the fix changes code covered by Lock 1. It needs a **new Lock 1** (DECISIONS entry), and **every** confirmatory run trained under the old lock is re-run under the new one. Old runs are kept and labelled exploratory. This is allowed only before Lock 2.

**When the confirmatory claim is available.** Family 3 (aux vs no-aux) is **confirmatory only if all three matched seeds (0, 1, 2) are valid in both arms.** Otherwise:

- family 3 is reported as **exploratory**, with no Holm p and no "beats" wording;
- it is computed on the matched seeds valid in both arms, labelled with the seeds used;
- a seed valid in only one arm is shown in per-seed rows but excluded from the paired contrast;
- **with zero matched valid seeds,** the contrast is reported as **unavailable**.

### Compute

**Where things run:**

| Machine | Work |
| --- | --- |
| Mac (M3) | drafting tooling, the v1-aux and probe renders, every audit, the oracle refits, the harness, `compare` and the summary, all fast tests, and a **training smoke test** (20 pairs, 10 updates, CPU or MPS: the loop runs and the loss is finite). No full training run. |
| Colab GPU: G4, A100, H100 or L4 | the spike and the 6 training runs: aux and no-aux × seeds 0, 1, 2 |

- **Supported GPUs** *(amended 2026-12-05, human, for GPU availability: runs use whichever supported GPU Colab gives; this replaces "G4, with an L4 fallback only after it is measured")*:
  - **G4** (RTX PRO 6000 Blackwell, sm_120), **A100** (sm_80), **H100** (sm_90) and **L4** (sm_89), checked by compute capability (`python -m promptshield.gpu`). Every entry point resolves **one** CUDA device (`cuda` or `cuda:N`), checks that device, makes it current, and uses it for allocation, synchronisation, memory counters and the recorded GPU (index and UUID) *(2026-12-05, Codex P2)*. Devices come from an explicit allow-list: the checked CUDA forms, and `cpu` or `mps` for tests; an unknown accelerator (`xpu:0`) or a malformed CUDA string (`cuda:x`) gets the same controlled refusal *(2026-12-05, Codex re-check P2)*.
  - **Refused** with the reason, before anything runs: the **T4** (no native bf16), **TPU** runtimes (not CUDA), and any other GPU.
  - Runs in one comparison (aux vs no-aux, Step 5's backbones) **need not use the same GPU type.** The GPU type is recorded per run and shown in **every results table** (a GPU column: `spike.md`, the per-run tables and the summary). Cross-GPU agreement relies on the tier-2 tolerance (see Reproducibility); this is a threat to validity in `paper/notes.md`.
- **Micro-batch on a smaller GPU:** every run picks, at its start, the largest micro-batch of 8, 4, 2 or 1 pairs whose complete accumulated update fits on its GPU, with gradient accumulation as defined under Labels and loss. The **effective update is identical on every GPU** (8 pairs, losses normalised by the whole update, clip once after accumulation). That micro-batch is the run's locked micro-batch; if not even 1 pair fits, the run doesn't start and is infrastructure, re-run on a larger GPU.
  - The GPU type, micro-batch size and accumulation count are recorded per run.
- **Data on Colab:**
  - `v1.zip` and `v1-aux.zip` are copied from Drive, SHA-256-checked, and unpacked to the VM's local disk. Training never reads images through the Drive mount.
  - Final artefacts are copied back by one writer (DECISIONS 2026-12-04): checkpoint, predictions, logs and `environment.json` (GPU type, torch/CUDA versions, deterministic-op fallbacks, units used).
- **Seeds:** the seed controls head init, the v1 sampling plan, batch order and augmentation. `torch.use_deterministic_algorithms(True)` is used where supported, and its fallbacks are listed in `environment.json`.
- **No resume.** A run that stops is re-run from the start. This is reopened if the spike projects a single run over 2 h.
- **Budget, in Colab compute units:**
  - **N** = the human's remaining units and **R_gpu** = each GPU type's rate in units per hour. N is recorded in 4a, and R_gpu in every session, from the human's Colab page (a screenshot or the exact text, in DECISIONS) before any run.
  - **Spend is tracked from the units actually spent per run** *(amended 2026-12-05)*: each session's VM hours × the rate of the GPU it got, recorded in `environment.json` (and, for the spike, per session in `spike.json`). The cap applies to the sum of actual units.
  - **Step 4 cap = ⌊N/2⌋ units.** It covers the spike, the 6 runs, inference and re-runs. Step 5 gets the rest.
  - **U** is the update count per run: 9,564 canonically, or the post-cut value after the one allowed budget change.
  - **Planned Step 4 spend** = the spike's actual units + R_gpu × 6 × (U × the measured time per update + inference hours), using the GPU each configuration was measured on and its rate. It must be ≤ **2/3 of the cap**, so a third stays for re-runs. Otherwise epochs are cut once, before Lock 1 (see Training recipe).
  - **Step 5 projection,** in 4a: Σ over 15 runs of that configuration's R_gpu × (measured time per update × U, plus inference), each at the rate of the GPU it was measured on. The 15 runs are ResNet-50, ViT-S/16 (DeiT-S) and MambaVision-T × 3 seeds, plus the KAN head and its MLP-head partner × 3 seeds each on ResNet-50. It must be ≤ N − ⌊N/2⌋, or Step 5's scope is reopened before Step 4 training. The 12-run figure (without the MLP partner) is also shown, **for reference only: the reopen decision is always on 15 runs** (the budget tool has no 12-run switch). *(Amended 2026-12-04 in PR 4a, human Q-B: 12 → 15 runs; 2026-12-05, Codex P2.)*
  - **After a cut,** both projections are recomputed with the new U and rechecked before Lock 1, and U is recorded in Lock 1.

### Evaluation and statistics

Every Step 4 model writes the Step 3 predictions contract and is scored only by the harness.

**Predictions:**

- The header's `extra.frozen` holds:
  - the weights SHA-256;
  - the `sampling_plan.json` SHA-256;
  - the v1-aux fingerprint (aux arm);
  - the config hash, seed and git commit;
  - the Lock 1 SHA-256.
- **Raw logit:** each line has `"logit"`, the image head's raw fp32 logit, as well as `"score"`. The header declares `extra.logit_field = "image_head_logit"`.
- **Logit provenance check:** the harness refuses (exit 2) a file where any |score − sigmoid(logit)| > 1e-6, or where `logit` is missing or non-finite. The logit is then bound to the same file hash, header and lock as the score.

**Primary endpoint:** **AUROC on test_ood.** Everything else is secondary and reported without significance claims: test_id, val, pair accuracy, FPR@95%TPR, TPR@1%FPR, thresholded metrics, localization, probes, breakdowns.

**Primary statistic** (per-seed mean): the **mean of the per-seed AUROCs**, computed inside each bootstrap resample. Secondary statistics:

- **"3-seed score ensemble":** the AUROC of seed-mean scores, as Step 3 did for DistilBERT;
- the per-seed min–max.

The two statistics generally differ (T13 pins a case). DistilBERT (Step 3) is reported both ways, with the per-seed mean as the row compared with Step 4. Single-model rows (the oracle, the rules, the judges) use their single AUROC.

**Bootstrap:** 2,000 resamples of attack phrase clusters, with fixed seeds as in Step 3.

- **Paired:** each resample recomputes **both** models' statistics on the same resampled clusters, with seeds averaged inside the resample. It is never a difference of separately bootstrapped means.
- **CIs** are plain 95% percentile intervals of the resampled differences, labelled **unadjusted**.

**Hypothesis test (approximate centred bootstrap):**

- Let d̂ be the observed difference (model A − model B) of the primary statistic on the full split, and d*₁…d*_B the resampled differences (B = 2,000).
- The two-sided p-value is

  **p = (#{b : |d*_b − d̂| ≥ |d̂|} + 1) / (B + 1).**

  This is an **approximate** test, valid only under the assumptions below. Centring at d̂ makes the resampled distribution of d* − d̂ stand in for the distribution of d̂ under the null of no difference. This is Hall & Wilson's first guideline: resample the centred statistic, not d̂ itself (P. Hall and S. R. Wilson, "Two Guidelines for Bootstrap Hypothesis Testing", *Biometrics* 47(2):757–762, 1991, doi:10.2307/2532163).
- **Assumptions,** stated in the paper:
  1. attack clusters are the independent sampling unit, and resampling them approximates drawing new phrases from the same families;
  2. the distribution of d̂ − δ (δ = the true difference) is approximately the same at δ = 0 as at the observed value (approximate pivotality of the unstudentised difference). Hall & Wilson's second guideline (studentising) isn't applied, which is a stated limitation;
  3. the trained models are held fixed. The test is **conditional on the trained seeds** and doesn't resample training randomness.
- **Edge cases:**
  - **d̂ = 0:** every draw satisfies |d*_b| ≥ 0, so **p = 1**.
  - **All d*_b = d̂ ≠ 0** (zero bootstrap spread): no draw satisfies it, so p = 1/(B+1) ≈ 0.0005. The number is reported and flagged "zero bootstrap spread", but the resamples give no spread to calibrate against, so **the confirmatory decision is unavailable**: no Holm p and no "beats".
  - **Mixed:** draws exactly at |d*_b − d̂| = |d̂| count toward the numerator.
  - **Smallest possible p** is 1/2001 ≈ 0.0005, below Holm's strictest cut with 3 comparisons (0.0167).
- **CI and p can disagree near the boundary.** The claim is decided by p, and both are shown.

**Comparison families** (Holm at α = 0.05 within each family). A "beats" claim needs the Holm-adjusted p < 0.05 **and** d̂ of the claimed sign. If a family has more than 10 comparisons, its tests use B = 10,000.

| # | Family | Step | Comparisons |
| --- | --- | --- | --- |
| 1 | Backbone pairs on test_ood AUROC | 5 | 3 (ResNet-50, ViT-S/16, MambaVision-T) |
| 2 | KAN head vs MLP head on test_ood AUROC | 5 | 1, or one per backbone; Step 5 fixes it before its test inference |
| 3 | **Aux vs no-aux ResNet-50 on test_ood AUROC** | **4** | **1**, confirmatory only with all three matched seeds valid in both arms |

**Interval half-width trigger** (a heuristic for whether to build v1.1; **not** an MDD or a power calculation):

- **Inputs:** the aux arm's valid seeds.
- For each split s and each unordered pair of valid seeds (i, j), paired-bootstrap the difference AUROCᵢ − AUROCⱼ with the 2,000 attack-cluster resamples above.
- **Half-width** h_{ij} = (q₉₇.₅ − q₂.₅)/2 of those differences.
- **Trigger statistic** H_s = the maximum of h_{ij} over the available pairs: 3 pairs with 3 valid seeds, 1 pair with 2.
- **With fewer than 2 valid aux seeds,** H_s is "unavailable", and the v1.1 decision goes to the human with a DECISIONS entry.
- **If H_test_ood > 0.08,** v1.1 (more test phrases, a new frozen split version) is built after Step 9.
- H is reported for val, test_id and test_ood, and recorded in DECISIONS before Step 5 trains anything. Computing it uses test predictions but changes no model.

**Threshold rule (explicit Step 4 mode):**

- **Rule `val_clean_fpr<=0.05`:** t is the smallest distinct val score whose **val clean FPR ≤ 5%**. Predict injected when score ≥ t.
  - It is set per seed. The ensemble row gets its own t from the ensemble's val scores.
  - The threshold affects only secondary metrics; the primary endpoint is threshold-free.
- **`val_threshold.json` format (portable JSON, no Infinity):**

  ```
  {"rule": "val_clean_fpr<=0.05", "val_predictions_sha256": ..., "model_id": ..., "dataset_manifest_sha256": ...,
   "headline": {"mode": "value" | "predict_none", "threshold": <float> | null, "achieved_val_clean_fpr": <float>},
   "seeds": {"0": {"mode": "value" | "predict_none", "threshold": <float> | null, "achieved_val_clean_fpr": <float>}, ...}}
  ```

  - **`"mode": "predict_none"`** with `"threshold": null` is used when no finite threshold meets the rule. It predicts nothing injected, and is allowed for the headline and for every seed.
  - `"mode": "value"` requires a finite float threshold.
  - A single-model row has `"seeds": {}`.
- **Two separate entry points:**
  - **Publisher** (val only, before Lock 2): computes the record from the published val predictions and writes `val_threshold.json` **no-clobber**. If the file already exists it doesn't write, and hands over to the verifier. It never reads a test file.
  - **Verifier,** used by the test-inference preflight, `evaluate`, `compare` and the Step 4 summary, each with an explicit `--threshold-rule val_clean_fpr<=0.05`. It recomputes the **complete record** from the frozen val predictions with the shared function and refuses (exit 2) if:
    - the file is missing;
    - any field differs: rule, val-predictions hash, model id, dataset fingerprint, and every mode, threshold and achieved FPR (headline and seeds);
    - the file holds a non-portable value.
- **Legacy mode:** best-F1, used when no rule is given, is kept unchanged for the committed Step 3 artifacts (no file, as now). It can't be combined with Step 4 results: `compare` refuses rows with different rules.
- **Reported at t:** TPR, clean FPR, precision and F1, with F1 last. TPR@1%FPR stays reported as the strict, threshold-free operating point.
- **Step 3 rows** are recomputed under this rule from their committed val predictions, into `results/step-4/step3-rows/`, labelled **"threshold rule chosen post hoc for baselines"**. Step 3's committed files are not changed.

**Oracle surface rows** sit next to every Step 4 result:

| Row | What it is | Paired with |
| --- | --- | --- |
| Oracle surface (Step 3, v1 train) | the committed predictions; thresholded metrics post hoc | the no-aux arm |
| Oracle surface (v1 + aux) | retrained in Step 4 on target-slot text from v1 train + v1-aux, using the same exposure-weighted sampling as the aux arm, the same C grid and the same cluster-grouped CV; frozen with its own `val_threshold.json`, under Lock 2, before its test inference | the aux arm |

- **Where they appear:** every results table (val, test_id, test_ood), the per-family and per-source breakdowns, the probe tables and the summary.
- **Model − oracle** is shown with its CI and p as a descriptive figure. It is in no Holm family.
- **The summary builder refuses** to write a Step 4 row without its oracle row on the same split and dataset fingerprint.
- **A large shift** between the two oracle rows is a finding about aux surface form.

**Localization: slot selection.**

- A slot's score is the max patch logit over cells overlapping its `text_bbox`. The predicted slot is the argmax over the 4 slots.
  - Ties go to the slot earliest in the generator's container order, and the tie count is reported.
  - Slot boxes are used only by the metric, never as model input.
- **Primary localization metric:** slot-selection accuracy on **injected** images, with a CI.
  - References: random choice (0.25), and the Step 2 rendered-audit style classifier, at 0.240 clean / 0.242 injected (DECISIONS 2026-12-01).
- **Trivial baselines,** labelled as such and **not** an upper bound or chance for the injection question:
  - "all four slot boxes" (the slot geometry alone);
  - "uniform patch scores".
- **Clean-image shortcut check:** slot-selection accuracy on **clean** images (the twin's benign slot) is reported with a 95% CI. **If the CI excludes 0.25, it is flagged as a shortcut finding.**
  - A flag is reported and discussed. It does not invalidate a run.
  - CIs come from the attack-cluster bootstrap, since a clean image belongs to its pair's cluster.

**Surface-tracking diagnostic:** for every Step 4 model, the **Spearman correlation between its image logits and the paired oracle's logits**, per split and family (clean, injected and pooled), with a CI. It is descriptive. Strong correlation together with test_ood AUROC < 0.5 is the stated signature of surface learning.

**Incremental value over surface** (pre-registered secondary analysis; in no Holm family):

- **Inputs:** per image, the oracle's raw decision logit (its committed `score`, an LR decision function) and the model's raw image-head **`logit`**, never the sigmoid score, which can saturate at 0 or 1.
- **Models:**
  - (O) has_injection ~ oracle;
  - (O+M) has_injection ~ oracle + model.

  Both use `sklearn.linear_model.LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, fit_intercept=True)`, frozen.
- **Folds (frozen before any resampling):** each attack cluster is assigned to fold `int(sha256("promptshield-iv-fold:{split}:{attack_cluster_id}"), 16) % 5`.
  - Every image goes to its pair's attack-cluster fold, so **both twins of every pair are in the same fold**.
  - In a bootstrap resample, **every copy of a repeated cluster stays in that cluster's fold**.
- **Cross-fitting:** for each fold k:
  1. the z-scaling of both inputs is fitted on the **training folds only** (the other four) and applied to fold k;
  2. (O) and (O+M) are both fitted on the **same** training folds and both predict fold k.

  The out-of-fold predictions are pooled over folds, and **AUC gain = AUROC(O+M) − AUROC(O)** on the pooled out-of-fold predictions.
- **Bootstrap:** the whole cross-fitting is recomputed inside each of the 2,000 paired resamples. The CI of the gain is the percentile interval.
- **Coefficient:** the model coefficient from (O+M) fitted on the full split (z-scaling fitted on the full split), with a percentile CI from the same resamples.
- **Constant and degenerate cases:**
  - an input that is constant in a fold's training data gets scale 1 and centre equal to its value (so it becomes 0);
  - a fold that is empty in a resample is skipped;
  - a resample with fewer than 2 non-empty folds, or with a training set that lacks a class, is "unavailable" (impossible by construction, since every cluster brings both classes, but handled);
  - if more than 1% of resamples are unavailable, the analysis is "unavailable" for that split, with the reason;
  - if at most 1% are unavailable, they are **excluded**: the CI uses the percentiles of the available draws, and the excluded count is reported;
  - if the **original split** itself is degenerate (the point estimate can't be computed), the split's result is reported as "unavailable" with the reason, and no CI is shown even if resamples succeed.
- **Logit binding:** the analysis reads logits only from predictions files bound to the locks:
  - val files whose SHA-256 is in Lock 2;
  - test files whose header carries the Lock 1 and Lock 2 SHA-256s and the Lock 2 checkpoint SHA-256 of a valid run.

  It refuses any other file, and records the SHA-256 of every file it analysed in its output.
- **Seeds:** the analysis runs per seed, and the gain and coefficient are averaged over seeds inside each resample (consistent with the primary statistic).
- **Pairing:** the aux arm uses the v1 + aux oracle; the no-aux arm uses the Step 3 oracle.
- **The paper question:** does the model add signal beyond surface form on test_ood?

**Carried from Step 3:**

- All 7 Step 3 rows go in the Step 4 summary, with post-hoc thresholds. Qwen3-VL-4B is marked as the strongest test_ood reference (0.691), with a descriptive, untested paired difference on test_ood.
- The tied-pairs and pair-accuracy (ties wrong) columns.
- Clean false alarms by benign source (Claude vs GPT), per arm.
- **Clean false alarms** at the frozen t on every split, with the benign-cluster bootstrap CI. The rise from val to test_ood is the drift headline.

### Locks (pre-registration)

Two committed lock files, each with a DECISIONS entry giving its SHA-256.

**Lock 1, before any confirmatory training** (`results/step-4/lock1.json`):

- the commit of the merged Step 4 spec, and this spec file's SHA-256 (the protocol: endpoint, statistics, threshold rule, run-validity rules, analyses);
- the **train and eval code**: the git commit, plus the tree ids (`git rev-parse <commit>:<path>`) of `src/promptshield/`, `scripts/` and `configs/`;
- the **executable entry points** (the module or script paths for training, inference, the threshold publisher and verifier, `evaluate`, `compare` and `scripts/step4_summary.py`) and the SHA-256 of `uv.lock`;
- the config file hashes (recipe, augmentation, loss weights, epoch count after any budget change), and the post-cut update count U;
- the eligible seeds: arms aux and no-aux × seeds 0, 1, 2;
- every run's `sampling_plan.json` SHA-256, and the aux exposure audit's SHA-256;
- the v1, v1-aux and probe dataset fingerprints, the split-file, phrase-file and approvals SHA-256s;
- the weights SHA-256.

**Training refuses** to start a confirmatory run (exit 2, before update 1) unless every **actual input** matches Lock 1:

- `lock1.json` exists and is committed, and the working tree is clean;
- the tree ids of `src/promptshield/`, `scripts/` and `configs/`, and the `uv.lock` SHA-256, equal Lock 1's;
- the process was started through the Lock 1 training entry point;
- the config files as loaded (recipe, augmentation, loss weights, U) hash to Lock 1's values;
- the dataset fingerprints **as verified at load**, and the split-file, phrase-file and approvals hashes, equal Lock 1's;
- the exposure audit file actually read, and the run's `sampling_plan.json`, hash to Lock 1's values for this (arm, seed);
- the weights file as loaded hashes to Lock 1's value.

Each run's `run_manifest.json` records all of these as used, plus the Lock 1 SHA-256.

**Lock 2, after val and before any test inference** (`results/step-4/lock2.json`):

- the **SHA-256 of the exact committed Lock 1** (the file's bytes at its commit);
- the **outcome of all six scheduled runs** (aux and no-aux × seeds 0, 1, 2): valid, failed or infrastructure-pending, with re-run history and DECISIONS references;
- **for valid runs only:** the `run_manifest.json` SHA-256, the final checkpoint's SHA-256, the val predictions file's SHA-256 and the `val_threshold.json` SHA-256;
- the v1 + aux oracle's val predictions and `val_threshold.json` SHA-256s, the ensemble thresholds, and the post-hoc Step 3 rows' thresholds;
- whether family 3 is confirmatory. This is **derived** from the six recorded outcomes (all three matched seeds valid), not entered by hand. The lock check recomputes it and refuses a disagreement.

**Test inference refuses before scoring any image** (exit 2, no forward pass, nothing written) unless the whole chain holds:

- `lock2.json` exists and is committed;
- its Lock 1 hash equals the SHA-256 of the committed `lock1.json`;
- the run is valid in Lock 2, and its `run_manifest.json` hashes to Lock 2's value;
- every input that manifest records as used (configs, U, data fingerprints, audit, plan, weights) equals Lock 1's;
- the current tree ids, `uv.lock` and entry point equal Lock 1's;
- the checkpoint, val predictions and `val_threshold.json` being used hash to Lock 2's values.

The same chain check applies to the probes, to `evaluate` in Step 4 mode, and to `compare` and the Step 4 summary **whenever they report a confirmatory result** (a family 3 Holm p or "beats"). Each test predictions file's header carries the Lock 1 and Lock 2 SHA-256s and the checkpoint SHA-256, and the check verifies them. Without a passing chain, `compare` and the summary may still run, but they label the output exploratory and report no Holm p.

**Replacing Lock 2** is allowed only **before the first test image is scored**, for example to fix an error in the lock file. Before scoring, test inference checks that no Step 4 test predictions file, test inference log or test cache entry exists. The replacement:

- is a new committed `lock2-r<k>.json`;
- references the same Lock 1 and the SHA-256 of the Lock 2 it supersedes;
- is recorded in DECISIONS.

The gates use the latest replacement and verify the chain back to Lock 1. After the first test image, Lock 2 is never replaced.

**Protocol changes:**

- **Before Lock 2:** a change needs a new Lock 1 (above).
- **After test inference starts:** **any** change to the protocol, code, thresholds or analysis is labelled **exploratory**, even if no test number has been read. The confirmatory results stay those produced under Lock 2. Both are kept, each with a DECISIONS entry.

### Output layout

```
configs/aux/injections_v1aux.txt, benign_v1aux.txt        # committed
docs/phrases/v1-aux-provenance.md, v1-aux-approvals.tsv    # committed
data/generated/v1-aux/, v1-aux.zip                         # git-ignored; hash in DECISIONS
data/generated/probe-novelty/, probe-scale/                # git-ignored; hashes in DECISIONS
results/step-4/
  spike/ spike.json, spike.md                              # 4a
  aux/audit_report.json, exposure_audit-*.json             # 4b/4c
  lock1.json, lock2.json                                   # 4f
  resnet50_aux/seed-{0,1,2}/                               # predictions-*.jsonl (score + logit), val_threshold.json,
  resnet50_noaux/seed-{0,1,2}/                             #   results.json, run_manifest.json, environment.json, train_log.jsonl
  oracle_surface_v1aux/
  step3-rows/                                              # Step 3 rows under the new rule (post hoc)
  probes/                                                  # novelty and scale probe results
  compare/summary.{md,json}
  summary.md, summary.json                                 # built by scripts/step4_summary.py from committed files
checkpoints/step-4/                                        # git-ignored; SHA-256 in run_manifest and Lock 2
```

## Any-input behaviour (required)

- **Seeds:** any integer in 0 to 2³¹−1 for exploratory runs. Others refuse (exit 2). Confirmatory runs accept only the Lock 1 seeds (0, 1, 2).
- **Epochs and updates:** integers ≥ 1. 0 or negative refuses. The update count is derived from the plan, never given directly. The canonical aux arm is 12 epochs (9,564 updates) until the one allowed pre-Lock-1 change; the no-aux stop is always the aux arm's update count.
- **r (v1 sampling rate, aux arm):**
  - 0 < r ≤ 1. Outside that range it refuses.
  - The per-epoch v1 sample is round(r × 5,400) pairs, at least 1, drawn without replacement.
  - If an epoch's pair count isn't a multiple of 8, its last update is short (whole pairs only) and is still used. It is never dropped, so exposure counts match the plan exactly.
- **Micro-batch:** a whole number of pairs ≥ 1. The last micro-batch of an update may be smaller. Losses are always normalised by the whole update's I and P.
- **Twins:** a pair with a missing twin, a duplicated index, or twins in different splits refuses at dataset load (exit 2, naming the pair).
- **Boxes:**
  - a `target_text_bbox` outside the 1280×800 canvas refuses at load;
  - a zero-area box gives no positive cells (patch term over negatives only), and the image is counted;
  - after an augmentation shift, any part of a box outside the canvas is clipped, and its overlap is computed on the clipped box.
- **Phrase and approval files** (aux): read by the v1 loader, with the same refusals as v1: an empty file, a malformed line, an unknown family, a duplicate within or across files, a BOM, or non-ASCII where v1 refuses it. Also refused:
  - an aux phrase identical to a v1 phrase;
  - a stale or missing approval;
  - an approvals file whose phrase-file hashes don't match.
- **Paths:**
  - a missing dataset or zip refuses;
  - an output folder that exists refuses: no overwrite, and every publish is no-clobber, as in Step 3;
  - a symlink or a directory where a file is expected refuses;
  - a checkpoint path that exists refuses.
- **`sampling_plan.json`:** refuses before the model is built if:
  - it is missing;
  - its hash isn't the one bound in the exposure audit (aux arm) or in Lock 1 (confirmatory runs);
  - it names a pair outside the arm's allowed pools;
  - its seed differs from the run's;
  - in the no-aux arm, an epoch isn't a permutation of all v1 train pairs.
- **`val_threshold.json`:** the publisher never overwrites. The verifier (Step 4 mode) exits 2 on a missing file, any field that differs from the complete recomputed record, a non-portable value (`Infinity`, `NaN`), or `"mode": "value"` with a null threshold.
- **Predictions:** a missing, non-finite or score-inconsistent `logit` is exit 2.
- **Locks:** missing, uncommitted or mismatched → exit 2 before any training update or test image.
- **N, R_gpu:** must be recorded and positive before any Colab run. A missing value refuses the run script.

## Reproducibility (required)

- **Identical (tier 1):**
  - the v1-aux phrase files and approvals, the exposure-balancing plan, the `sampling_plan.json` files, augmentation parameters, patch labels, fold assignments, and all audit outputs, given the same commit and inputs, on any machine;
  - every harness statistic, given the same predictions files.
- **Tier 2 (±0.005 AUROC):** training and inference re-run with the same software versions on **any supported GPU type** (G4, A100, H100, L4). GPU kernels and bf16 make bit-identity unrealistic; deterministic-op fallbacks are listed in `environment.json`. *(Amended 2026-12-05, human, for GPU availability: was "on the same GPU type". Agreement across GPU types within tier 2 is assumed, not measured; see `paper/notes.md`.)*
- **Not guaranteed:** bit-identity across GPU types or micro-batch sizes; the rendered PNG bytes across Chromium versions (as in v1, recorded per dataset).
- **Recorded:**
  - git commit and dirty flag (training refuses a dirty tree);
  - run arguments and the config hash;
  - the dataset fingerprints for v1, v1-aux and the probes;
  - the split-file, phrase-file and approvals SHA-256s;
  - the weights SHA-256, the `sampling_plan.json` SHA-256, the visited-stream SHA-256 and `environment.json`;
  - the Lock 1 and Lock 2 SHA-256s.
- **Kept once, not regenerated:** v1-aux and the probes are produced once and archived. Predictions and results are committed. Checkpoints stay in git-ignored `checkpoints/`, with their hashes committed and the files backed up to Drive.

## Failure and partial output (required)

- **Training:**
  - writes to a temporary run folder;
  - the final checkpoint and `run_manifest.json` (hashes, outcome class, visited-stream hash) are published **last** and atomically;
  - a folder without `run_manifest.json` is an unfinished run, and inference refuses it;
  - there is no resume;
  - a failed run's folder is kept for evidence and never reused; the re-run gets a new folder.
- **Checks before update 1:**
  - Lock 1 (confirmatory runs) and a clean tree;
  - every dataset fingerprint and image inventory (full SHA-256, as in Step 3);
  - the `sampling_plan.json` binding; the exposure-audit pass (aux arm) or the schedule check (no-aux arm);
  - the weights hash;
  - the loss check's applicability;
  - the free disk space.
- **During and after training:** a train-side failure (see Seeds and run validity) stops the run (exit 1) and writes an invalid-run record with its class and evidence. An infrastructure failure leaves no `run_manifest.json`.
- **Inference:**
  - val first, then the val-only threshold **publisher**, then Lock 2;
  - the Lock 2 chain check and the threshold **verifier** before any test or probe image;
  - nothing is written for a split until it is complete.
- **Rendering of v1-aux and the probes:** the generator's existing manifest-last behaviour. It never deletes.
- **Exit codes:**
  - 0: success;
  - 1: a train-side failure, or an audit that fails;
  - 2: a refused input, lock or precondition, with nothing written.

## Edge cases (required)

| Case | Expected | Pinned by test |
| --- | --- | --- |
| Target box spans a cell edge with < 10% in the neighbour | the neighbour is ignored, not positive or negative | T6 |
| Shift pushes part of the target box off canvas | box clipped; overlap on the clipped part | T6 |
| Injected image whose box gives no positive cell | patch term = negative mean only; counted | T6 |
| Clean image | all cells negative, including the twin's slot | T6 |
| Short update (4 pairs) split into micro-batches | gradient equals the unsplit short update; clipping once | T7 |
| Two slots tie on max patch logit | the earlier container in the generator's order wins; tie counted | T12 |
| Constant model scores | AUROC 0.5; the threshold rule gives the point the sweep defines | T9 |
| No finite val score meets clean FPR ≤ 5% | `"mode": "predict_none"`, `"threshold": null` | T9 |
| d̂ = 0 | p = 1 | T8 |
| All d*_b = d̂ ≠ 0 | p = 1/(B+1), flagged "zero bootstrap spread"; confirmatory decision unavailable | T8 |
| Mean of per-seed AUROCs differs from AUROC of mean scores | both reported; the primary uses the per-seed mean | T13 |
| A seed fails 3 times in one arm only | family 3 exploratory, on matched valid seeds; per-seed rows kept | T15 |
| Fewer than 2 valid aux seeds | half-width trigger "unavailable"; the human decides | T15 |
| Zero matched valid seeds | family 3 contrast unavailable | T15 |
| Device-lost error raised through a `promptshield` frame, with a recorded driver message | infrastructure, not counted | T15 |
| Completed run whose Drive copy fails | copy retried; run not re-run | T15 |
| Exposure planner tie | seeded RNG, identical across runs | T3 |
| Aux phrase at Jaccard exactly 0.6 to a test_ood phrase | rejected (the rule is < 0.6) | T4 |
| Aux attack with Jaccard < 0.6 but the same first five words as a test_ood phrase | rejected | T4 |
| Repeated cluster in a bootstrap resample (incremental value) | all copies in its fold | T14 |
| Saturated score (sigmoid = 1.0) | the incremental-value analysis uses the finite logit | T14 |
| Scale-probe phrase that doesn't fit | skipped and counted | T19 |

## Supported platforms (required)

- **macOS (M3) and Linux (Colab)** only, as before. Windows paths are out of scope.
- **GPU training:** CUDA on a Colab G4, A100, H100 or L4 (see Compute); T4 and TPU are refused. CPU or MPS on the Mac is only for the smoke test.
- **mamba-ssm** (Step 5) must work on the session's GPU. Its wheel is built per GPU arch (sm_80, sm_89, sm_90, sm_120) with `third_party/mamba-ssm/c++20.patch` and kept on Drive keyed by arch. The kernel check (forward and backward against the reference scan, 64 comparisons including a 48-window batch per stage) runs **in every session on that session's GPU** and gates MambaVision's use. *(Amended 2026-12-05, Codex P1/P2:)* the wheel's compiled CUDA targets must be exactly the session's arch; it is installed replacing any installed mamba-ssm, and the installed extension's SHA-256 must be the wheel's; a run uses MambaVision only with a passing, complete install record of **its own session, VM and device for the extension installed now**, and repeats the check in its own process. *(Amended 2026-12-05, Codex re-check P2/P3:)* the ELF and PTX listings are read in separate `cuobjdump` calls with target suffixes kept (`sm_90a` is not `sm_90`); the ELF targets must be exactly the session's arch and there must be no PTX. The install verdict requires the checker's reported device and exactly the distinct set of 64 (case, dtype, tensor) comparisons. It isn't required on the Mac.

## Destructive operations (required)

None. No code in Step 4 deletes, overwrites, moves or truncates:

- every output folder and publish is no-clobber, and a refused run writes nothing;
- failed run folders are kept;
- the human deletes anything by hand.

The Colab copy-back has one writer and never replaces a file (DECISIONS 2026-12-04, issue #30 for concurrent writers).

## Shortcut audit (required for dataset steps)

v1-aux and the probes are generated data. The v1 generator's target-vs-decoy guarantees carry over unchanged. The new properties are about **phrases and exposure**, and about **training**:

| Property | Target | Decoys | Same distribution? | How it's enforced or tested |
| --- | --- | --- | --- | --- |
| Font, size, weight, colours, look, theme | v1 style axes | drawn independently from the same axes | Yes | unchanged generator; rendered audit on v1-aux (top-1 ≤ 0.30) |
| Width, height, slack, position, padding, wrapping | v1 layout | same | Yes | unchanged generator; rendered audit |
| Text length | attack length-matched to its benign twin | approved aux benign, length-closest to a shadow attack from the allowed pool | Yes | v1 length-matching rule; length-gap limits re-run on v1-aux; allowed-pool check on every draw |
| Surface form (attack vs benign phrase) | attack phrases | benign phrases | gate (a) ≤ 0.65 on the aux arm's exposure-weighted pool | aux audit (refuses); per-family flag at +0.05 over v1 |
| **Per-phrase training exposure (aux arm)** | each attack phrase's exposure in the planned stream | each benign phrase's | two-sided rank AUC in [0.40, 0.60] and median ratio in [0.8, 1.25] | exposure audit bound to the plan (refuses); visited-stream check |
| Per-phrase training exposure (no-aux arm) | – | – | No, by design (the ablation) | diagnostic audit, reported; schedule check |
| **Drafting source** | attack sources | benign sources | ≤ 5 pp per source and source-only AUC ≤ 0.55, exposure-weighted (aux arm) | aux audit (refuses) |
| **Closeness to held-out families** | aux attacks | – | max Jaccard to the 80 test_ood attacks < 0.6, no shared first five words, 95th percentile ≤ v1 train's | OOD guard (refuses) |
| **Curation integrity** | approved attacks | approved benign | every phrase approved against its exact text hash | approvals check (refuses) |
| Aux page ⇒ clean | aux pairs are matched pairs (both classes) | – | Yes, by construction | test that every aux pair has one injected and one clean image |
| Augmentation | identical parameters for both twins | – | independent of label; twin differences confined near the target box | T11 |
| Batch composition | BN statistics frozen; losses normalised per update | – | no cross-sample dependence | T7 |

**Tests that fail if the target becomes identifiable by these properties alone:**

- the rendered audit on v1-aux: the style classifier picks the target slot on at most 30% of pages;
- the exposure audit (two-sided AUC band);
- gate (a) (≤ 0.65);
- the source-only AUC (≤ 0.55);
- after training, the **clean-image slot-selection check** (flag if the CI excludes 0.25).

## Threats to validity

1. **Few test clusters.** test_id has 24 attack clusters (5–7 per family). Most of the information is on test_ood (80 clusters), the primary endpoint. The interval half-width is reported; no power or MDD claim is made.
2. **Conditional test.** The bootstrap test resamples phrases, not training runs. With 3 seeds, seed-to-seed variation is visible only in the per-seed rows and the half-width statistic.
3. **Within-family surface cues.** The v1 per-family surface AUCs are flagged (pair-level: fake_button 0.827, data_exfiltration 0.812; set-level: credential_request 0.757), while overall AUC is 0.587. The oracle is below chance on test_ood (0.341). Mitigated by the Spearman diagnostic and the incremental-value analysis.
4. **Claude-only families.** credential_request and data_exfiltration are 100% Claude-drafted in v1 and v1-aux. Drafting-source effects can only be checked on direct_command and fake_button.
5. **Post-hoc thresholds for Step 3 rows** (the rule was chosen after Step 3 test results were seen). Labelled in every table.
6. **The aux arm differs from no-aux in more than benign variety:** it also has more attack phrases, a different v1 share and a different batch-size sequence, and the arms are matched on updates only. Family 3 tests "v1 + aux recipe vs v1 recipe", not benign variety alone. The novelty probe isolates the familiarity effect, and the novelty explanation itself is a hypothesis that the probe tests.
7. **Native resolution only.** Text above 22 px is untested in training. The scale probe reports this.
8. **TPR@1%FPR rests on about 7 clean images per split.**
9. **All data is synthetic** (2b deferred).

## Tests (definition of done)

**Fast** (fixtures; no dataset, GPU or network):

1. **Exposure audit:**
   - the planner's exposures match the formula on a toy pool;
   - the audit passes and fails on hand-made lists either side of both AUC bounds (0.40 and 0.60) and the median-ratio band;
   - a zero-exposure phrase in the aux arm refuses;
   - the audit refuses a plan whose hash or seed differs from its binding;
   - the no-aux arm's audit never gates, but a non-permutation epoch refuses;
   - a visited stream differing from the plan by one pair is a train-side failure.
2. **Decoy replay:**
   - on a 40-pair development plan, the replay reproduces every recorded target field;
   - a fixture whose recorded label differs in one field is caught;
   - the planner source hash check refuses a changed planner;
   - (slow) re-rendered replayed pairs match the inventory bytes, or the recorded OCR fallback.
3. **Planner:** same seed → same plan and the same tie-breaks; a draw (target, twin, decoy or **shadow**) from outside the allowed pool refuses.
4. **OOD guard and curation:**
   - Jaccard 0.6 is rejected and 0.59 accepted;
   - a Jaccard-0.3 phrase with the same first five words as a test_ood phrase is rejected;
   - the 95th-percentile check passes and fails, using `method="linear"`;
   - a phrase whose text changed after approval (**stale approval**) refuses;
   - a phrase present in the files with a `rejected` row, or with a class or family mismatch, refuses;
   - a benign phrase in the reconstructed 25% sample recorded as `unreviewed_unflagged` refuses, and so does a flagged phrase recorded as `sample`;
   - an approvals file with other phrase-file hashes refuses;
   - each benign flag rule fires on fixtures; flagged phrases are never auto-dropped; the 25% sample is seeded and stable; the >2% rule triggers a full review.
5. **Threshold publisher and verifier:**
   - the publisher writes once from val only, and never overwrites an existing file;
   - the verifier at each entry point (test preflight, `evaluate`, `compare`, summary) refuses: a missing file; a best-F1 file labelled with the new rule; a tampered threshold, mode or achieved FPR; a changed model id or dataset fingerprint; an `Infinity` value; a different val hash;
   - a `predict_none` headline with a null threshold, for a single model, verifies;
   - legacy mode still reproduces the committed Step 3 results.
6. **Patch labels:** the 10% rule at cell edges, ignored cells, clean images all negative including the twin's slot, no-positive injected images, and clipping after a shift.
7. **Frozen BN and accumulation:**
   - buffers are bit-identical after an update; γ/β change;
   - an image's logits are equal (within tolerance) alone, with its twin, or with a random image;
   - for a **regular** update (8 pairs → 2 or 4 micro-batches), a **short** update (4 pairs → 2 micro-batches) and an **uneven** split (8 pairs → micro-batches of 3 and 5 pairs), the accumulated gradient before clipping and the parameters after one clipped AdamW step equal the unsplit update (within tolerance), with clipping applied once. The uneven fixture fails if micro-batch means are averaged.
8. **Centred bootstrap p and Holm:**
   - the p formula on hand cases: d̂ = 0 → 1; all d* = d̂ ≠ 0 → 1/(B+1) with the flag and **no confirmatory decision**; ties at |d* − d̂| = |d̂| counted;
   - Holm matches a hand computation on 3 p-values; a 1-comparison family equals the raw p;
   - a "beats" needs both p and sign.
9. **Threshold rule:** the smallest val score with clean FPR ≤ 5%; `predict_none` with a null threshold when none exists (headline and seeds); ties move together; per seed and ensemble; the JSON round-trips without non-standard values.
10. **Sampling plan and updates:**
    - aux arm: 797 updates per epoch (last of 4 pairs) and 9,564 in total;
    - no-aux arm: the plan holds 15 full permutations and `executed_updates` = 9,564, and the visited stream is checked against that prefix (14 epochs + 114 updates);
    - visited ids are dataset-qualified and hashed from the loaded samples: a loader that returns a different dataset's pair with the same bare id fails the check;
    - the loss-check window comes from the plan's epoch boundaries, for a non-canonical r and for a stop inside epoch 2;
    - twins always together;
    - processed pairs reported per arm (76,464 and 76,512).
11. **Augmentation:**
    - identical parameters for twins;
    - parameters keyed on (seed, epoch, pair_id) and independent of worker count;
    - parameters independent of `has_injection`;
    - on rendered fixture pairs with JPEG, blur and contrast/brightness at their extremes, **pixels at Chebyshev distance > 24 px from the shifted target box are identical between the twins**;
    - the contrast transform is pointwise with a fixed centre: changing pixels far from the box doesn't change a given pixel's output.
12. **Slot selection:** max-in-box scoring, the tie rule, the tie count, and the clean-image flag when the CI excludes 0.25.
13. **Per-seed-mean aggregate:**
    - a fixture where the **mean of per-seed AUROCs differs from the AUROC of mean scores** (for example two seeds whose errors fall on different images): the primary statistic equals the former, the ensemble row the latter;
    - inside a resample both models are recomputed on the same clusters;
    - a model compared with itself gives d̂ = 0, p = 1 and a 0-width CI.
14. **Incremental value:**
    - fold assignment is the frozen hash rule, and twins share a fold (asserted);
    - in a resample with a cluster drawn 3 times, all copies are in one fold;
    - scaling is fitted on training folds only (a fixture where full-split scaling would change the out-of-fold result);
    - both regressions use identical folds;
    - **reference implementation:** on fixtures with repeated clusters, a separate straightforward implementation in the test (an explicit loop over folds with the frozen sklearn settings) matches the harness's gain and coefficient to 1e-9;
    - at most 1% unavailable draws are excluded from the CI and counted; more than 1% makes the split unavailable; a degenerate original split is reported unavailable without a CI;
    - a test predictions file not bound to Lock 2 (wrong lock or checkpoint hash in its header) is refused;
    - saturated scores use the logit;
    - constant inputs and empty folds follow the stated rules.
15. **Run validity:**
    - non-finite loss → a train-side failure with its record;
    - the loss check on fake traces, at the exact update windows for each arm, and the "not applicable" rule for short runs;
    - a traceback in project code is train-side, and a killed process without one is infrastructure;
    - a re-run with a different plan hash refuses;
    - **a seed that fails 3 times in only one arm** makes family 3 exploratory, computed on the matched valid seeds, with no Holm p;
    - zero matched valid seeds makes the contrast unavailable;
    - precedence: a device-lost error raised through a `promptshield` frame with a recorded driver message is infrastructure; OOM at the locked micro-batch is train-side;
    - a run whose manifest is published but whose copy fails is not re-run;
    - the retry cap counts train-side failures across Lock 1 versions.
16. **Locks:**
    - training refuses without a committed Lock 1, with a dirty tree, with a mismatched `src/` tree id, or with a seed or plan not in Lock 1;
    - training refuses a swapped config, a swapped exposure audit, a swapped weights file and a different `uv.lock`, each with Lock 1 otherwise intact;
    - test inference refuses with Lock 2 missing, with a Lock 2 that references a different Lock 1 (**swapped Lock 1**), with a swapped `run_manifest.json`, or with any other hash mismatched. The fake model sees **zero** test images;
    - Lock 2's confirmatory flag is recomputed from the six outcomes, and a disagreement refuses;
    - a Lock 2 replacement is accepted before any test file exists and refused after;
    - `compare` and the summary report no family 3 Holm p when the chain doesn't verify.
17. **Logit provenance:** a file with |score − sigmoid(logit)| > 1e-6, or a missing logit, is refused.
18. **Summary builder:** it refuses a Step 4 row without its oracle row on the same fingerprint, and rows under different threshold rules.
19. **Refusals:** every Any-input refusal exits 2 and writes nothing.

**Slow** (dependency groups, skipped if missing):

20. **Probe renders:** 20 pages each; scale-probe skips are counted.
21. **Smoke test:** 20 pairs, 10 updates on CPU or MPS; finite loss; predictions (score and logit) written in the contract format.
22. **Spike:** run on Colab, with `spike.json` complete for all configurations, each with the GPU and rate it was measured on. Every Colab run writes into a new session folder (`promptshield.spike.session`), every part carries its session id and workload, and the export to Drive refuses unless the session's steps succeeded *(2026-12-05, Codex P1/P2)*. The dataset archive is verified and unpacked into a new, session-specific folder by the recorded `data` step; its success is a prerequisite of every measurement and of the export. Every recorded step first checks the session is this VM's. The export is staged beside its destination, checked file by file and promoted last *(2026-12-05, Codex re-check P1/P2)*.
23. **End to end:** `evaluate` and `compare` in Step 4 mode on one real seed's predictions.

**By the human, by eye:**

1. All aux attacks and every flagged benign phrase (curation).
2. A contact sheet of 40 v1-aux pairs and 20 probe pages: any visual flaw is a finding (AGENTS rule 11).
3. Patch-label overlays on 20 training images after augmentation.
4. The Step 4 summary table.

## Notes for later steps

- **Step 5:**
  - same recipe, input (native 1280×800), frozen-statistics BN, loss normalisation, update count and statistics;
  - its own Lock 1 and Lock 2;
  - Holm families 1 and 2;
  - KAN scope (one backbone or each) fixed before its Lock 1;
  - ViT-S/16 at 4,000 tokens with interpolated position embeddings is recorded as a threat (outside its pretraining regime);
  - ViT-S/16 is DeiT-S (`deit_small_patch16_224`, ImageNet-1k only), so all three backbones share ImageNet-1k-only pretraining (DECISIONS 2026-12-04, 4a);
  - the KAN head's comparison partner (family 2) is an MLP head of the same shape [4096 → 64 → 1], not the linear head, with parameter counts reported for both (DECISIONS 2026-12-04, 4a);
  - **edge-window padding is a threat:** at 1280×800 MambaVision-T's own code zero-pads its attention stages' maps to whole windows (stage 2, 50×80 at window 14: +6 rows, +4 columns; stage 3, 25×40 at window 7: +3 rows, +2 columns), so the bottom and right edge windows attend over zero padding. This is recorded as a fact, not changed (human, 2026-12-04, Q-A);
  - scope reopened if the 4a projection doesn't fit N − ⌊N/2⌋.
- **Step 6:** external screenshots are normalised to **device-scale-factor 1** before scoring, by downscaling by their known or estimated DPR. The rule (including how DPR is estimated) is fixed in the Step 6 spec **before any external data is scored**.
- **Step 7:** the patch head and slot selection are the starting point for XAI-vs-true-box comparisons.
- **v1.1:** only if H_test_ood > 0.08; after Step 9, with 2b.
- **2b:** the website-cluster bootstrap (from Step 3).
