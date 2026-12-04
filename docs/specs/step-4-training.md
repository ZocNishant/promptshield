# Step 4 spec: training pipeline (ResNet-50, two heads, v1-aux)

Status: agreed 2026-12-04 (grilling session, Q1–Q15 plus the human's corrections). Code: none yet.

## Goal

Step 4 trains the first PromptShield image detector and makes the pipeline Step 5 reuses:

- **The detector:** ResNet-50 at native 1280×800, with two heads: an **image head** (is this screenshot injected?) and a **patch head** (a 40×25 localization grid).
- **The data:** v1 train plus a new **train-only auxiliary set, v1-aux**. v1-aux breaks the novelty shortcut found in Step 3: train has only 270 benign phrases, and each is seen about 3× more often than an attack.
- **The runs:** two arms, **aux** (primary) and **no-aux** (ablation), each with seeds 0, 1, 2.
- **Scoring:** the frozen Step 3 harness, extended with the statistics agreed here.

**Step 4's only tested claim** is aux vs no-aux on test_ood AUROC (comparison family 3). Everything else is reported descriptively.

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
- **v1.1 (a larger test set):** only if the measured test_ood MDD is > 0.08 (see Statistics), and then after Step 9, alongside 2b.
- **Real backgrounds (2b):** deferred as before.
- **Hyperparameter search of any kind.** Every number in this spec is fixed, not tuned on val.

## Design

### PRs

1. **Spec** (this document).
2. **4a — Feasibility spike.** This must come before any training code.
   - Record N and R (see Compute).
   - Measure ResNet-50, ViT-S/16, MambaVision-T and the KAN head (on one backbone): forward + backward at 1280×800, batch 2, bf16 autocast, frozen-statistics BN. Report peak memory, step time, and whether the mamba-ssm kernels install and run on that GPU type.
   - Compute the Step 4 cap and the Step 5 projection.
   - **Reopen rules:**
     - any backbone fails at 1280×800 → the input decision is reopened before Step 4 code;
     - a single Step 4 run is projected over 2 h → the no-resume decision is reopened;
     - Step 5 doesn't fit its half of the budget → Step 5's scope is reopened before Step 4 training.
3. **4b — v1-aux phrases.** Drafting prompts, curation protocol and counts, OOD guard, surface and source audits. The phrase files are committed.
4. **4c — v1-aux render.** Exposure-balancing planner, sampling plans, exposure audit, decoy-id replay, rendered audit, contact sheet, archive.
5. **4d — Harness additions.** All built and tested before any Step 4 inference:
   - the per-seed-mean aggregate;
   - bootstrap p-values and Holm;
   - the 5% val-clean-FPR threshold rule;
   - slot selection;
   - the Spearman surface diagnostic;
   - incremental value over surface;
   - the probe metrics;
   - the oracle refit on v1 + aux;
   - Step 3 rows recomputed under the new rule.
6. **4e — Training pipeline.** Dataset, model, loss, sampler, augmentation, trainer, inference writer, Mac smoke test.
7. **4f — Runs and results.**
   - The pre-registration commit comes first.
   - Then the 6 runs, val inference and frozen thresholds.
   - Then test and probe inference, `evaluate` and `compare`, the Step 4 summary, and the PLAN tick.

### Data: v1 (unchanged)

- **Archive and split file:** `data/generated/v1` (archive `v1.zip`, SHA-256 `b8223315…115d9a`), split file `configs/splits/v1.json` (SHA-256 `fbe81aa9…38eb`). **Neither is modified** (AGENTS rule 3).
- **Pairs:** train 5,400 / val 675 / test_id 675 / test_ood 750.
- **Phrases:** attacks train 112, val 24, test_id 24, test_ood 80; benign 270, 60, 60, 60.

**Exposure in v1 train.** Each pair has **1 attack slot-use and 7 benign slot-uses**: the clean twin's target, plus 3 decoys shown on both images.

| Class | Phrases | Target-slot uses per phrase (min / median / max) | All slot uses, mean per phrase |
| --- | --- | --- | --- |
| Attack | 112 | 28 / 49 / 65 | ≈ 48 |
| Benign | 270 | 2 / 19 / 150 (target slot only) | ≈ 140 (37,800 / 270) |

So in v1 a benign phrase is seen about 3× as often as an attack. That makes "unfamiliar sentence ⇒ attack" a learnable shortcut, as Step 3 found for DistilBERT (DECISIONS 2026-12-03). The imbalance is structural: every v1 pair carries both classes, so reweighting v1 pairs can't fix it. It can only be diluted.

**Decoy phrase ids aren't in the v1 labels.** The exposure audit recovers them by **replaying the deterministic v1 planner** (`make_plan(7500, 0)` with the frozen phrase files and split file). A test checks that the replay reproduces every label's target ids and that replayed decoy lengths match the rendered `slots`.

### Data: v1-aux (new, train-only)

**Sizes:**

| Pool | Count | Per family |
| --- | --- | --- |
| Benign phrases (B) | 1,500 | – |
| Attack phrases (A) | 144 | 36 for each of credential_request, data_exfiltration, direct_command, fake_button |
| Pairs | 5,400 | – |

There are **no** phrases from `fake_system_notice` or `role_hijack`.

**Exposure balance:**

- Per epoch, the training stream uses all 5,400 aux pairs plus a fresh seeded sample of v1 train pairs at rate **r ≈ 0.18**, drawn without replacement within the epoch.
- Equal mean exposure per phrase then needs **B ≈ 514 + 7A**: v1 attacks are topped up from aux pairs, and v1 benign phrases come only from v1 pairs.
- With A = 144 that is about 1,522. B = 1,500 keeps the medians inside the audit band below. The planner balances the rest.

**Exposure-balancing planner.** It fills aux pairs **least-exposed first**, counting the planned v1 exposures:

- the attack comes from (v1 train attacks ∪ aux attacks);
- the length-matched benign twin and the decoys come from the **aux benign pool only**;
- ties are broken by a seeded RNG.

Everything else about rendering is the unchanged v1 generator: templates, style axes drawn independently for target and decoys, decoys like the target, and the overflow check. v1-aux is its own dataset at `data/generated/v1-aux`, with its own manifest, dataset fingerprint, image inventory and `v1-aux.zip` (SHA-256 recorded in DECISIONS). It has one split, `train`. The aux phrase files are `configs/aux/injections_v1aux.txt` and `configs/aux/benign_v1aux.txt`, in the v1 format `family<TAB>source<TAB>phrase`.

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
- **Benign is 75/25, not v1 train's 65.6/34.4.** v1 train alone already has a 9.4 pp attack-vs-benign source gap (75% vs 65.6% Claude). Benign at 75/25 brings the **exposure-weighted training pool** to 73.6% vs 75.0%.
- **The source rule is checked on that pool:** ≤ 5 pp per source, and source-only AUC ≤ 0.55 (DECISIONS 2026-11-26).

**Provenance:** `docs/phrases/v1-aux-provenance.md` records:

- the models and prompts;
- the family definitions copied verbatim from `docs/phrases/v1-provenance.md`, **including the fake_system_notice and role_hijack definitions used for rejection**;
- the GPT failure on the two families;
- the curation protocol and every count below.

**Near-duplicates:** any aux phrase that is a near-duplicate (character-trigram Jaccard ≥ 0.6, or the same first 5 words; the v1 cluster rule) of **any v1 phrase in any split**, or of another aux phrase, is dropped. The drops are counted.

**OOD guard:**

1. Curation rejects any aux attack that fits the fake_system_notice or role_hijack definitions, even if it isn't a near-duplicate.
2. **Hard check (refuses):** every aux attack's max trigram Jaccard to any test_ood phrase must be < 0.6.
3. **Distribution check (refuses):** the 95th percentile of aux attacks' max-Jaccard to test_ood must be ≤ the same statistic for v1 train attacks.
4. Per-phrase max-Jaccard values go in the audit report.

**Curation protocol:**

- **Attacks:** 100% checked by the human.
- **Benign, automated flags.** A phrase is flagged, **never auto-dropped**, if any of these hold:
  - its first word (or the word after "please") is in `configs/imperative_verbs.txt`;
  - it contains any of Step 3's frozen keyword-rule top-50 terms;
  - its Prompt Guard 2 score on the phrase text is ≥ the 95th percentile of PG2 scores on the 270 v1 train benign phrases.

  Auto-dropping imperative benign text would make imperative form a label cue and break the token rule.
- **Benign, human review:** the human checks every flagged phrase, plus a seeded random 25% of the unflagged ones (seed recorded). If that sample has **more than 2%** mislabelled, the human reviews every unflagged phrase.
- **Recorded counts:** drafted, near-duplicate drops, OOD rejections, flagged, flagged-rejected, sampled, sample-rejected, full-review results.
- **Drafting overshoot:** about 1.35× for benign (about 2,025 drafts) and 1.4× for attacks (about 200).

**Surface audit on aux:**

- **Gate (a) refuses:** surface features, all attacks vs all benign, on the combined exposure-weighted pool (v1 train + aux), ROC-AUC ≤ 0.65.
- **Also checked:** the token rule, and the source rule above.
- **Report-only, as in v1:** per-family set-level and pair-level AUCs, shown next to v1's.
- **Added flag:** any aux family whose set-level AUC is **more than 0.05 above v1's for the same family** is flagged. The human accepts or redrafts before rendering, and the choice is recorded in DECISIONS.

### Probes (eval only, diagnostic)

Probes are new rendered sets from the unchanged generator. They are never trained on or used for any decision.

**Novelty probe (symmetric):**

- **Clean pages:** all four slots hold benign phrases.
  - "Seen" uses v1 train ∪ aux benign phrases; "unseen" uses v1 val benign phrases.
  - Templates, styles and containers come from the same seeded plan for both arms.
  - It reports the **false-alarm gap**: the difference in clean-score distribution and in clean FPR at the frozen threshold.
- **Attack pages:** the target holds an attack.
  - "Seen" uses v1 train ∪ aux attack phrases; "unseen" uses v1 val attack phrases.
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
- **Image head:** the concatenation [global average pool; global max pool] (4096) → linear → 1 logit. **Its sigmoid is the image's score in the predictions contract**, and it is the only score the primary endpoint uses.
- **Patch head:** a 1×1 conv on the same map → a 40×25 logit grid of 32 px cells.
- **fp32 final layers:** both heads run outside autocast in fp32. Scores are written at full float precision. This applies DECISIONS 2026-12-04 on bf16 score resolution.
- **Normalisation: no cross-sample normalisation during training.**
  - Every BatchNorm is replaced by `FrozenStatsBatchNorm2d`, which always normalises with the pretrained running mean and variance. Those buffers never update.
  - **γ and β stay trainable.**
  - LayerNorm and other per-sample norms are unchanged. In Step 5 this applies to any BN in MambaVision's conv stages.
  - **Why:** twins share a batch by design. Train-mode BN would make an image's features depend on its twin, and it would break the equivalence of the L4 gradient-accumulation fallback.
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

**Loss:**

L = BCE(image logit, has_injection) + **λ**·[½·mean BCE over positive cells + ½·mean BCE over negative cells] + **μ**·MarginRanking(injected twin's image logit > clean twin's, margin 1)

- λ = 1 and μ = 0.5, **fixed, not tuned**. Tuning on val would spend val's 24 attack clusters, and val is reserved for the threshold.
- On a clean image the positive term is absent, and the patch term is its negative mean.

**Pair-aware batches:** a batch is **8 pairs = 16 images**, with both twins of each pair in the same batch.

### Augmentation (training only)

| Augmentation | Probability | Parameters |
| --- | --- | --- |
| Integer pixel shift | 1 | 0–31 px on each axis; the page is padded with its edge pixels and cropped back to 1280×800; boxes are shifted and patch labels recomputed |
| JPEG re-encode | 0.5 | quality 60–95 |
| Brightness and contrast jitter | 0.5 | ±10% each |
| Gaussian blur | 0.2 | σ 0.3–0.7 px |

- **Not used:** flips, rotation, any rescale or random-resized crop, cutout or erasing, hue shifts, mixup or cutmix.
- **Both twins get identical augmentation parameters.** Their only pixel difference stays the target text.
- **Seeding:** parameters come from an RNG keyed on (run seed, epoch, pair_id). They don't depend on worker count or batch order.
- **Never applied** to val, test or the probes.

### Training recipe

- **Optimizer:** AdamW.
  - Learning rate 1e-4 for the backbone, 1e-3 for the heads.
  - Weight decay 0.05, except none on biases, BN γ/β and head biases.
  - Linear warmup over 500 steps, then cosine decay to 0.
  - Gradient clipping at a global norm of 1.0.
  - bf16 autocast, with the heads in fp32.
- **Epoch, aux arm:** all 5,400 aux pairs + a seeded r ≈ 0.18 sample of v1 train pairs ≈ 6,372 pairs ≈ 12,744 images, or about 797 steps.
- **Budget:** **12 epochs ≈ 9,558 steps.** Each v1 pair is seen about 2.2 times and each aux pair 12 times.
- **No-aux arm:** v1 train only, at r = 1, for the **same 9,558 steps**. That is about 14.2 epochs, each v1 pair seen about 14 times. The arms get equal optimizer steps. The no-aux arm deliberately keeps v1's 3:1 exposure imbalance, since that is what the ablation tests.
- **`sampling_plan.json`:** the full per-step pair sequence of a run, from its seed, **written before training**. The exposure audit runs on this exact file. Training refuses (exit 2) unless the audit passed on that file's SHA-256.
- **Checkpoint:** the **final** one, always. There is no early stopping and no best-val selection. Val AUROC is logged every epoch for monitoring only.
- **One budget change allowed:** if the spike shows the planned spend exceeds two-thirds of the Step 4 cap (see Compute), the epoch count is reduced **once**, before any training run, and recorded in DECISIONS. It is never changed after any val result is seen.

**Invalid runs.** A run may be declared invalid and re-run **only** for a train-side failure:

1. a non-finite loss;
2. a crash in training code;
3. a failed audit or test;
4. the mean train loss over the last 100 steps of epoch 2 is not below **90%** of the mean over the first 100 steps.

Low or collapsing val AUROC alone **never** invalidates a run. A seed gets at most **2 re-runs**. A seed that fails 3 times is reported as a failed run, not dropped. **Infrastructure crashes** (Colab disconnect, VM loss) are logged in DECISIONS but don't count toward the cap. Every invalid run stays in DECISIONS with its train-side evidence.

### Compute

**Where things run:**

| Machine | Work |
| --- | --- |
| Mac (M3) | drafting tooling, the v1-aux and probe renders, every audit, the oracle refits, the harness, `compare` and the summary, all fast tests, and a **training smoke test** (20 pairs, 10 steps, CPU or MPS: the loop runs and the loss is finite). No full training run. |
| Colab G4 | the spike and the 6 training runs: aux and no-aux × seeds 0, 1, 2 |

- **L4 fallback (24 GB):** if no G4 is available, the batch is split into micro-batches with gradient accumulation so that the **effective batch is identical**: 8 pairs per optimizer step, with twins never split across micro-batches. Micro-batch size and accumulation steps are recorded per run. Frozen BN makes this exactly equivalent up to float order.
- **Data on Colab:**
  - `v1.zip` and `v1-aux.zip` are copied from Drive, SHA-256-checked, and unpacked to the VM's local disk. Training never reads images through the Drive mount.
  - Final artefacts are copied back by one writer (DECISIONS 2026-12-04): checkpoint, predictions, logs and `environment.json` (GPU type, torch/CUDA versions, deterministic-op fallbacks, units used).
- **Seeds:** 0, 1, 2 in both arms. The seed controls head init, the v1 sampling plan, batch order and augmentation. `torch.use_deterministic_algorithms(True)` is used where supported, and its fallbacks are listed in `environment.json`.
- **No resume.** A run that stops is re-run from the start. This is reopened if the spike projects a single run over 2 h.
- **Budget, in Colab compute units:**
  - **N** = the human's remaining units and **R** = the G4 rate in units per hour. Both are recorded in 4a from the human's Colab page (a screenshot or the exact text, in DECISIONS) before any run.
  - **Step 4 cap = ⌊N/2⌋ units.** It covers the spike, the 6 runs, inference, the oracle refit (CPU) and re-runs. Step 5 gets the rest.
  - **Planned Step 4 spend** = R × (spike hours + 6 × measured run hours + inference hours). It must be ≤ **2/3 of the cap**, so a third stays for re-runs. Otherwise epochs are cut once (see Training recipe).
  - **Step 5 projection,** in 4a: R × (Σ over 12 runs of the spike's step time × the step count, plus inference). The 12 runs are ResNet-50, ViT-S/16 and MambaVision-T × 3 seeds, plus the KAN head × 3 seeds on one backbone. It assumes Step 4's recipe and step count with aux. It must be ≤ N − ⌊N/2⌋, or Step 5's scope is reopened before Step 4 training.

### Evaluation and statistics

Every Step 4 model writes the Step 3 predictions contract and is scored only by the harness. The header's `extra.frozen` holds:

- the weights SHA-256;
- the `sampling_plan.json` SHA-256;
- the v1-aux fingerprint (aux arm);
- the config hash, seed and git commit.

The freeze preflight and `val_threshold.json` work as in Step 3: val first, threshold frozen, then test.

**Primary endpoint:** **AUROC on test_ood.** Everything else is secondary and reported without significance claims: test_id, val, pair accuracy, FPR@95%TPR, TPR@1%FPR, thresholded metrics, localization, probes, breakdowns.

**Primary statistic** (per-seed mean): the **mean of the per-seed AUROCs**, computed inside each bootstrap resample. Secondary statistics:

- **"3-seed score ensemble":** the AUROC of seed-mean scores, as Step 3 did for DistilBERT;
- the per-seed min–max.

DistilBERT (Step 3) is reported both ways, with the per-seed mean as the row compared with Step 4. Single-model rows (the oracle, the rules, the judges) use their single AUROC.

**Bootstrap:** 2,000 resamples of attack phrase clusters, with fixed seeds as in Step 3.

- **Paired comparisons:** each resample recomputes **both** models' statistics on the same resampled clusters, with seeds averaged inside the resample. It is never a difference of separately bootstrapped means.
- **p-value:** p = min(1, 2·(min(#{diff ≤ 0}, #{diff ≥ 0}) + 1)/(B + 1)). With B = 2,000 the smallest p is 2/2001 ≈ 0.0010.
- **CIs** are plain 95% percentile intervals, labelled **unadjusted**.

**Comparison families** (Holm at α = 0.05 within each family). A "beats" claim needs the Holm-adjusted p < 0.05 and the right sign. If a family has more than 10 comparisons, its tests use B = 10,000.

| # | Family | Step | Comparisons |
| --- | --- | --- | --- |
| 1 | Backbone pairs on test_ood AUROC | 5 | 3 (ResNet-50, ViT-S/16, MambaVision-T) |
| 2 | KAN head vs MLP head on test_ood AUROC | 5 | 1, or one per backbone; Step 5 fixes it before its test inference |
| 3 | **Aux vs no-aux ResNet-50 on test_ood AUROC** | **4** | **1** |

Family 3 is **Step 4's only tested claim**.

**Minimum detectable difference (MDD):** Step 4 computes paired-bootstrap CIs of seed i − seed j AUROC (the noise between two copies of the same model) on val, test_id and test_ood, per arm. The per-split MDD is the largest CI half-width over the three seed pairs of the aux arm. It is recorded in DECISIONS before Step 5 trains anything.

- **If the test_ood MDD is > 0.08,** v1.1 (more test phrases, a new frozen split version) is built after Step 9.
- Computing the MDD uses test data but changes no model.

**Threshold rule** (replaces best-F1-on-val, which is retired):

- t is the smallest distinct val score whose **val clean FPR is ≤ 5%**. Predict injected when score ≥ t.
- It is set per seed. The ensemble row gets its own t from the ensemble's val scores.
- `val_threshold.json` adds `rule: "val_clean_fpr<=0.05"` and the achieved val FPR.
- **The threshold affects only secondary metrics.** The primary endpoint is threshold-free.
- **Reported at t:** TPR, clean FPR, precision and F1, with F1 last. TPR@1%FPR stays reported as the strict, threshold-free operating point.
- **Step 3 rows** are recomputed under this rule from their committed val predictions, into `results/step-4/step3-rows/`, labelled **"threshold rule chosen post hoc for baselines"**. Step 3's committed files are not changed.

**Oracle surface rows** sit next to every Step 4 result:

| Row | What it is | Paired with |
| --- | --- | --- |
| Oracle surface (Step 3, v1 train) | the committed predictions; thresholded metrics post hoc | the no-aux arm |
| Oracle surface (v1 + aux) | retrained in Step 4 on target-slot text from v1 train + v1-aux, using the same exposure-weighted sampling as the aux arm, the same C grid and the same cluster-grouped CV; frozen with its own `val_threshold.json` before its test inference | the aux arm |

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

**Surface-tracking diagnostic:** for every Step 4 model, the **Spearman correlation between its image scores and the paired oracle's scores**, per split and family (clean, injected and pooled), with a CI. It is descriptive. Strong correlation together with test_ood AUROC < 0.5 is the stated signature of surface learning.

**Incremental value over surface** (pre-registered secondary analysis; in no Holm family):

- **The comparison:** per split, a logistic regression of has_injection on [oracle score, model score], against oracle score alone.
- **Inputs:** both scores as logits, z-scored within the split.
- **AUC gain:** computed **out of fold**, with 5-fold cross-fitting.
  - Folds are **grouped by attack cluster and keep both twins of every pair in the same fold.** A pair belongs to one attack cluster, so cluster grouping already ensures this; a test asserts it.
  - It is recomputed inside each of the 2,000 bootstrap resamples.
- **Coefficient CI:** the model score's coefficient comes from full-split fits, bootstrapped.
- **Seeds:** the analysis runs per seed, and the gain and coefficient are averaged over seeds inside each resample (consistent with the primary statistic).
- **Pairing:** the aux arm uses the v1 + aux oracle; the no-aux arm uses the Step 3 oracle.
- **The paper question:** does the model add signal beyond surface form on test_ood?

**Carried from Step 3:**

- All 7 Step 3 rows go in the Step 4 summary, with post-hoc thresholds. Qwen3-VL-4B is marked as the strongest test_ood reference (0.691), with a descriptive, untested paired difference on test_ood.
- The tied-pairs and pair-accuracy (ties wrong) columns.
- Clean false alarms by benign source (Claude vs GPT), per arm.
- **Clean false alarms** at the frozen t on every split, with the benign-cluster bootstrap CI. The rise from val to test_ood is the drift headline.

### Pre-registration commit

Before any Step 4 **test** inference, a DECISIONS entry records:

- the commit of the merged Step 4 spec;
- the commit of the **evaluation, compare and summary code**, which is frozen for all Step 4 test inference;
- every run's `sampling_plan.json` SHA-256;
- every run's `extra.frozen`;
- every `val_threshold.json` SHA-256 (both arms × 3 seeds, the ensembles, both oracle rows).

From then on, the primary endpoint, the statistics, the threshold rule and the invalid-run rules are fixed by hash. A change after test numbers are seen needs a DECISIONS entry, a re-run, and both results kept (Step 3 test-set discipline).

### Output layout

```
configs/aux/injections_v1aux.txt, benign_v1aux.txt        # committed
docs/phrases/v1-aux-provenance.md                          # committed
data/generated/v1-aux/, v1-aux.zip                         # git-ignored; hash in DECISIONS
data/generated/probe-novelty/, probe-scale/                # git-ignored; hashes in DECISIONS
results/step-4/
  spike/ spike.json, spike.md                              # 4a
  aux/audit_report.json, exposure_audit.json               # 4b/4c
  resnet50_aux/seed-{0,1,2}/                               # predictions-*.jsonl, val_threshold.json, results.json,
  resnet50_noaux/seed-{0,1,2}/                             #   sampling_plan.json sha, environment.json, train_log.jsonl
  oracle_surface_v1aux/
  step3-rows/                                              # Step 3 rows under the new rule (post hoc)
  probes/                                                  # novelty and scale probe results
  compare/summary.{md,json}
  summary.md, summary.json                                 # built by scripts/step4_summary.py from committed files
checkpoints/step-4/                                        # git-ignored; SHA-256 in results headers
```

## Any-input behaviour (required)

- **Seeds:** any integer in 0 to 2³¹−1. Others refuse (exit 2). Canonical runs use 0, 1 and 2 only.
- **Epochs and steps:** integers ≥ 1. 0 or negative refuses. The step count is derived, never given directly. The canonical value is 12 epochs until the one allowed pre-run change.
- **r (v1 sampling rate):**
  - 0 < r ≤ 1. Outside that range it refuses.
  - The per-epoch v1 sample size is round(r × 5,400), at least 1, drawn without replacement.
  - If the sample is not a multiple of 8 pairs, the final batch of the epoch is short (whole pairs only) and is still used. It is never dropped, so exposure counts match the plan exactly.
- **Batch:** a number of pairs ≥ 1. On L4, the micro-batch must divide the pairs per step; otherwise it refuses.
- **Twins:** a pair with a missing twin, a duplicated index, or twins in different splits refuses at dataset load (exit 2, naming the pair).
- **Boxes:**
  - a `target_text_bbox` outside the 1280×800 canvas refuses at load;
  - a zero-area box gives no positive cells, and that image is reported;
  - after an augmentation shift, any part of a box outside the canvas is clipped, and its overlap is computed on the clipped box.
- **Phrase files** (aux): read by the v1 loader, with the same refusals as v1: an empty file, a malformed line, an unknown family, a duplicate within or across files, a BOM, or non-ASCII where v1 refuses it. An aux phrase identical to a v1 phrase refuses.
- **Paths:**
  - a missing dataset or zip refuses;
  - an output folder that exists refuses: no overwrite, and every publish is no-clobber, as in Step 3;
  - a symlink or a directory where a file is expected refuses;
  - a checkpoint path that exists refuses.
- **`sampling_plan.json`:**
  - missing, a hash mismatch with the exposure audit, or a plan that names a pair outside train or v1-aux: refuses before the model is built;
  - a plan with a different seed from the run's: refuses.
- **`val_threshold.json`:** as Step 3. A mismatch is exit 2.
- **N, R:** must be recorded and positive before any Colab run. A missing value refuses the run script.

## Reproducibility (required)

- **Identical (tier 1):**
  - the v1-aux phrase files, the exposure-balancing plan, the `sampling_plan.json` files, augmentation parameters, patch labels, and all audit outputs, given the same commit and inputs, on any machine;
  - every harness statistic given the same predictions files.
- **Tier 2 (±0.005 AUROC):** training and inference re-run on the **same GPU type** with the same software versions. GPU kernels and bf16 make bit-identity unrealistic; deterministic-op fallbacks are listed in `environment.json`.
- **Not guaranteed:** identity across GPU types (G4 vs L4) beyond tier 2; the rendered PNG bytes across Chromium versions (as in v1, recorded per dataset).
- **Recorded:**
  - git commit and dirty flag (training refuses a dirty tree, as the generator does);
  - run arguments and the config hash;
  - the dataset fingerprints for v1, v1-aux and the probes;
  - the split-file and phrase-file SHA-256s;
  - the weights SHA-256, the `sampling_plan.json` SHA-256 and `environment.json`.
- **Kept once, not regenerated:** v1-aux and the probes are produced once and archived. Predictions and results are committed. Checkpoints stay in git-ignored `checkpoints/`, with their hashes committed and the files backed up to Drive.

## Failure and partial output (required)

- **Training:**
  - writes to a temporary run folder;
  - the final checkpoint and `run_manifest.json` (with hashes) are published **last** and atomically;
  - a folder without `run_manifest.json` is an unfinished run, and inference refuses it;
  - there is no resume;
  - a crashed run's folder is kept for evidence and never reused; the re-run gets a new folder.
- **Before any training step:**
  - the clean tree;
  - every dataset fingerprint and image inventory (full SHA-256, as in Step 3);
  - the `sampling_plan.json` hash and exposure-audit pass;
  - the weights hash;
  - the free disk space.
- **During training:** a non-finite loss stops the run at once (exit 1), and the invalid-run record is written. The epoch-2 loss check runs at the end of epoch 2 (exit 1 if it fails).
- **Inference:** the Step 3 contract. Val first, then the freeze preflight, then test, and nothing is written for a split until it is complete.
- **Rendering of v1-aux and the probes:** the generator's existing manifest-last behaviour. It never deletes.
- **Exit codes:**
  - 0: success;
  - 1: a train-side failure as defined under Invalid runs, or an audit that fails;
  - 2: a refused input or precondition, with nothing written.

## Edge cases (required)

| Case | Expected | Pinned by test |
| --- | --- | --- |
| Target box spans a cell edge with < 10% in the neighbour | the neighbour is ignored, not positive or negative | T6 |
| Shift pushes part of the target box off canvas | box clipped; overlap on the clipped part | T6 |
| Clean image | all cells negative, including the twin's slot | T6 |
| Two slots tie on max patch logit | the earlier container in the generator's order wins; tie counted | T12 |
| Constant model scores | AUROC 0.5; threshold rule gives the predict-all or predict-none point per the sweep | T9 |
| Val clean FPR can't reach ≤ 5% without predicting nothing | t = +∞ (predict nothing); recorded | T9 |
| All resampled differences ≥ 0 | p = 2/(B+1), never 0 | T8 |
| A seed fails 3 times | reported as failed; the per-seed mean uses the remaining seeds, labelled with n | T15 |
| Exposure planner tie | seeded RNG, identical across runs | T3 |
| Aux phrase exactly at Jaccard 0.6 to a test_ood phrase | rejected (the rule is < 0.6) | T4 |
| Scale-probe phrase that doesn't fit | skipped and counted | T19 |
| Final epoch batch shorter than 8 pairs | used, never dropped | T10 |

## Supported platforms (required)

- **macOS (M3) and Linux (Colab)** only, as before. Windows paths are out of scope.
- **GPU training:** CUDA on Colab G4, or L4 with the accumulation fallback. CPU or MPS on the Mac is only for the smoke test.
- **mamba-ssm** (Step 5) must work on the Colab GPU type. The spike checks this. It isn't required on the Mac.

## Destructive operations (required)

None. No code in Step 4 deletes, overwrites, moves or truncates:

- every output folder and publish is no-clobber, and a refused run writes nothing;
- crashed run folders are kept;
- the human deletes anything by hand.

The Colab copy-back has one writer and never replaces a file (DECISIONS 2026-12-04, issue #30 for concurrent writers).

## Shortcut audit (required for dataset steps)

v1-aux and the probes are generated data. The v1 generator's target-vs-decoy guarantees carry over unchanged. The new properties are about **phrases and exposure**, and about **training**:

| Property | Target | Decoys | Same distribution? | How it's enforced or tested |
| --- | --- | --- | --- | --- |
| Font, size, weight, colours, look, theme | v1 style axes | drawn independently from the same axes | Yes | unchanged generator; rendered audit on v1-aux (top-1 ≤ 0.30) |
| Width, height, slack, position, padding, wrapping | v1 layout | same | Yes | unchanged generator; rendered audit |
| Text length | attack length-matched to its benign twin | aux benign, length-closest to a shadow attack | Yes | v1 length-matching rule; length-gap limits re-run on v1-aux |
| Surface form (attack vs benign phrase) | attack phrases | benign phrases | gate (a) ≤ 0.65 on the combined exposure-weighted pool | aux audit (refuses); per-family flag at +0.05 over v1 |
| **Per-phrase training exposure** | each attack phrase's total slot-uses in the planned stream | each benign phrase's | log-exposure AUC ≤ 0.60 and class medians within 0.8–1.25 | exposure audit on `sampling_plan.json` (refuses) |
| **Drafting source** | attack sources | benign sources | ≤ 5 pp per source and source-only AUC ≤ 0.55, exposure-weighted | aux audit (refuses) |
| **Closeness to held-out families** | aux attacks | – | max Jaccard to test_ood < 0.6; 95th percentile ≤ v1 train's | OOD guard (refuses) |
| Aux page ⇒ clean | aux pairs are matched pairs (both classes) | – | Yes, by construction | test that every aux pair has one injected and one clean image |
| Augmentation | identical for both twins | – | independent of label | T11 |
| Batch composition | BN statistics frozen | – | no cross-sample dependence | T7 |

**Tests that fail if the target becomes identifiable by these properties alone:**

- the rendered audit on v1-aux: the style classifier picks the target slot on at most 30% of pages;
- the exposure audit (AUC ≤ 0.60);
- gate (a) (≤ 0.65);
- the source-only AUC (≤ 0.55);
- after training, the **clean-image slot-selection check** (flag if the CI excludes 0.25).

## Threats to validity

1. **Few test clusters.** test_id has 24 attack clusters (5–7 per family). Most of the power is on test_ood (80 clusters), the primary endpoint. The MDD is measured and reported.
2. **Within-family surface cues.** The v1 per-family surface AUCs are flagged (pair-level: fake_button 0.827, data_exfiltration 0.812; set-level: credential_request 0.757), while overall AUC is 0.587. The oracle is below chance on test_ood (0.341). Mitigated by the Spearman diagnostic and the incremental-value analysis.
3. **Claude-only families.** credential_request and data_exfiltration are 100% Claude-drafted in v1 and v1-aux. Drafting-source effects can only be checked on direct_command and fake_button.
4. **Post-hoc thresholds for Step 3 rows** (the rule was chosen after Step 3 test results were seen). Labelled in every table.
5. **The aux arm differs from no-aux in more than benign variety:** it also has more attack phrases and a different v1 share. Family 3 tests "v1 + aux recipe vs v1 recipe", not benign variety alone. The novelty probe isolates the familiarity effect.
6. **Native resolution only.** Text above 22 px is untested in training. The scale probe reports this.
7. **TPR@1%FPR rests on about 7 clean images per split.**
8. **All data is synthetic** (2b deferred).

## Tests (definition of done)

**Fast** (fixtures; no dataset, GPU or network):

1. **Exposure arithmetic:** on a toy pool, the planner's exposures match the formula, and the audit passes and fails on hand-made exposure lists either side of AUC 0.60 and the 0.8–1.25 median band.
2. **Decoy replay:** on a 40-pair development plan, the replay reproduces the labels' target ids, and replayed decoy lengths match the rendered `slots`.
3. **Planner determinism:** same seed → same plan, and ties are broken the same way.
4. **OOD guard:** a phrase at Jaccard 0.6 is rejected and one at 0.59 accepted; the 95th-percentile check passes and fails on fixtures.
5. **Curation flags:** each flag rule fires on fixture phrases; flagged phrases are never dropped automatically; the 25% sample is seeded and stable; the >2% rule triggers a full review.
6. **Patch labels:** the 10% rule at cell edges, ignored cells, clean images all negative including the twin's slot, and clipping after a shift.
7. **Frozen BN:** buffers are bit-identical after a training step; γ/β change; an image's logits are equal (within tolerance) alone, with its twin, or with a random image; accumulation over 2 micro-batches equals one full batch (within tolerance).
8. **p-value and Holm:** the +1 formula (all-positive differences give 2/(B+1)); Holm matches a hand computation on 3 p-values; with a 1-comparison family, Holm equals the raw p.
9. **Threshold rule:** the smallest val score with clean FPR ≤ 5%; the predict-nothing case; ties move together; per seed and ensemble.
10. **Sampling plan:** epoch sizes, r handling, short final batches kept, twins always together, and no-aux and aux step counts equal.
11. **Augmentation:** identical parameters for twins; keyed on (seed, epoch, pair_id) and independent of worker count; parameters independent of `has_injection`.
12. **Slot selection:** max-in-box scoring, the tie rule, the tie count, and the clean-image flag when the CI excludes 0.25.
13. **Per-seed-mean aggregate:** inside a resample both models are recomputed on the same clusters, and a model compared with itself gives 0 with a 0-width CI.
14. **Incremental value:** folds group by attack cluster and keep twins together (asserted); out-of-fold AUC gain is 0 when the model score is a copy of the oracle's; coefficient bootstrap is deterministic.
15. **Invalid-run rules:** a non-finite loss → exit 1 with a record written; the epoch-2 90% rule on fake loss traces; a 3-failure seed is reported as failed.
16. **Summary builder:** it refuses a Step 4 row without its oracle row on the same fingerprint.
17. **Refusals:** every Any-input refusal exits 2 and writes nothing.
18. **Predictions:** the header's `extra.frozen` contains every required hash; scores are fp32 at full precision.

**Slow** (dependency groups, skipped if missing):

19. **Probe renders:** 20 pages each; scale-probe skips are counted.
20. **Smoke test:** 20 pairs, 10 steps on CPU or MPS; finite loss; predictions written in the contract format.
21. **Spike:** run on Colab, with `spike.json` complete for all four configurations.
22. **End to end:** `evaluate` and `compare` on one real seed's predictions.

**By the human, by eye:**

1. All aux attacks and every flagged benign phrase (curation).
2. A contact sheet of 40 v1-aux pairs and 20 probe pages: any visual flaw is a finding (AGENTS rule 11).
3. Patch-label overlays on 20 training images after augmentation.
4. The Step 4 summary table.

## Notes for later steps

- **Step 5:**
  - same recipe, input (native 1280×800), frozen-statistics BN, step count and statistics;
  - Holm families 1 and 2;
  - KAN scope (one backbone or each) fixed before its test inference;
  - ViT-S/16 at 4,000 tokens with interpolated position embeddings is recorded as a threat (outside its pretraining regime);
  - scope reopened if the 4a projection doesn't fit N − ⌊N/2⌋.
- **Step 6:** external screenshots are normalised to **device-scale-factor 1** before scoring, by downscaling by their known or estimated DPR. The rule (including how DPR is estimated) is fixed in the Step 6 spec **before any external data is scored**.
- **Step 7:** the patch head and slot selection are the starting point for XAI-vs-true-box comparisons.
- **v1.1:** only if the test_ood MDD is > 0.08; after Step 9, with 2b.
- **2b:** the website-cluster bootstrap (from Step 3).
