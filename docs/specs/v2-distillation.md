# v2 spec: Distilling the Qwen3-VL-4B judge into ResNet-50

Status: draft 2026-12-16, amended 2026-12-17 (Stage B added; then B-hard, B-soft-minus, per-family reporting and no-API drafting; then, after Codex review: separate hold-out verifier, score contracts, no hinge in any arm, B-soft-minus descriptive, one verdict precedence table, one combined GPU budget). Code: none yet. PLAN item: v2 "W2–3 — Distillation".

The spec has two pre-registered stages. **Stage A** is every section below that does not say "Stage B": distillation on v1 train only. **Stage B** (its own section, plus marked additions in the later sections) adds about 3,000 teacher-scored pages with new phrases. Stage B runs whatever Stage A finds.

## Goal

Find out whether a small, fast vision detector trained on a VLM judge's soft scores inherits the judge's out-of-distribution (OOD) skill. The v1 ResNet-50 has test_ood AUROC **0.467**. The zero-shot Qwen3-VL-4B judge has **0.691**. This step trains the v1 ResNet-50 (same backbone and heads) on the teacher's per-image scores, on its hard labels, and on both. It reports test_id and test_ood AUROC, slot selection and ms/page against the teacher, and gives a verdict under criteria fixed in this spec **before any student is trained**.

Stage B asks a second question. Stage A's student sees only v1 train's four families, so the teacher has little to pass on. Does giving the teacher **new, unlabeled pages with new phrasings and new mechanisms** to score make the student transfer to the held-out families? The held-out mechanisms and anything near-duplicating test_ood are excluded from those pages.

The W4 agent demo and the v2 write-up use the verdicts and the latency numbers.

## Out of scope

- Other teachers (the GPT judge, 0.685 on test_ood) and other students (DeiT-S, SigLIP). Revisit only if this step finds a transfer.
- Changing the teacher prompt, decoding or precision. The teacher is the frozen Step 3 protocol; see Inventory.
- Teacher scores for v1-aux or real pages (Step 2b). Stage B makes its own new pages; it does not use v1-aux.
- Human labels for Stage B pages. Humans audit the Stage B phrases for exclusion and safety, never to label pages.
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

The frozen scorer (`QwenJudge.respond` in `baselines/qwen_judge.py`) processes each image **twice**: one forward pass for the first-token logits, then a separate `generate` call for the answer text, each with its own vision encoding and prefill. Per pass, the work is the vision encoder on 4,000 patches (16 px) merged to 1,000 visual tokens and a prefill of about 1.2k tokens. The committed answers are a single word ("Yes"/"No"), so decoding stops after about 2–3 tokens, well under the 32 allowed. On an A100 at batch 1 in bf16, with both passes, PNG decode, the processor, the per-entry SHA-256 cache check and the cache write, that is roughly **0.5–1.0 s per image**.

| Item | Images | Estimate (A100, batch 1, full path) |
| --- | --- | --- |
| Timing pilot (the first 100 train images; their cached entries count toward the 10,800) | 100 | ~2 min plus model load |
| Bridge check: re-score all of val (see Reproducibility) | 1,350 | 0.2–0.4 h |
| Train teacher scores (the 10,700 after the pilot) | 10,800 | **1.5–3.0 h** |
| Model download/load, Drive cache syncs, restarts | — | ~0.4 h |
| **Total Stage A teacher time** | 12,150 distinct | **~2.1–3.8 h** |

The pilot times the **full frozen path** above, with real preprocessing and cache writes. Its measured mean s/image replaces this estimate before the full run, and it goes into DECISIONS. If the pilot is above 1.5 s/image (more than 4.5 h for train), stop and ask the human before the full run. Batching (several images per `generate`) would be faster, but padding could change the logits and break comparability with the committed val/test scores, so it is not used. All GPU time, both stages, is planned in **Combined GPU budget** below.

## Design

### Teacher scoring (code PR 1)

- `judge_run` gets a `--split train` mode for `qwen3_vl_4b` only. It writes `results/v2-distill/teacher/predictions-train.jsonl` and `raw/responses-train.jsonl`, with the usual provenance header and the same frozen protocol block. It never rewrites the Step 3 files.
- The cache, `image_sha256` and `dataset_manifest_sha256` rules are the same as Step 3. The local-disk cache with Drive sync from DECISIONS 2026-12-04 is reused.
- The train file's header records the GPU, torch/transformers/CUDA versions, the number of `ok` rows and the class counts. Any `parse_failure`, `hijack` or `api_error` row counts against the Step 3 1% abort cap, which applies to train too.
- Every row carries `logit_yes`, `logit_no` and `score`. Training reads only the image key and the two logits, through the score contract below.

### Score contracts (both stages; exact formats in code PR 1)

Two train-only teacher files exist: Stage A's (`teacher/`, v1 train) and Stage B's (`teacher-b/`, the Stage B dataset). Both datasets number their images from 0, so a bare index would collide (the first 3,000 Stage B indices overlap v1 train indices). The contract:

1. **Dataset-qualified image keys.** Every row and every join uses the key `(dataset_id, index)`, with `dataset_id` ∈ {`v1`, `v2-distill-b`}. A bare index is never a join key.
2. **Checks before any join, per file, against that dataset's frozen train inventory:**
   - the header's `dataset_id`, dataset fingerprint (manifest SHA-256) and frozen protocol block match the expected ones (Step 3's protocol; v1's manifest, or the Stage B manifest recorded in DECISIONS);
   - **per row,** the PNG SHA-256 in the row equals the inventory's SHA-256 for that key;
   - **split check:** for `v1`, every key is a train index of `configs/splits/v1.json` (SHA-256 recorded), and no row's PNG SHA-256 matches any val/test_id/test_ood image; for `v2-distill-b`, every key is in the Stage B manifest;
   - exact coverage: no duplicate key, and every train key of the inventory has a row (or is a non-`ok` row handled by rule 4).
   Any failure → exit 2 before the model is built.
3. **The reader exposes only train-row logits:** a map from key to (`logit_yes`, `logit_no`). It never returns labels, families, text, eval rows or raw responses, and it never opens the Step 3 val/test predictions or `raw/responses*.jsonl`.
4. **Fixed policy for persistent non-`ok` rows.** An image is scored by the frozen path; a runtime error (exception, disconnect) is retried from the cache at most **2** times, and nothing else is ever retried (decoding is deterministic, so a `parse_failure` or `hijack` row would repeat). A row still not `ok` is **excluded with its whole pair from every arm** of that stage (the hard arms included, so all arms train on the same pairs), **counted** in the file header and **reported** with the results. The Step 3 1% abort cap still applies per file. Retries are decided by row status only, never by a score.

Details (field names, header layout) are deferred to code PR 1, which must include these **rejection fixtures**: the two teacher files swapped; overlapping local indices across the two datasets (index 0 in both, joined correctly by key and refused if a key loses its `dataset_id`); an eval image's row placed under a train index (caught by the PNG SHA-256 and split checks); a row whose PNG SHA-256 does not match the inventory; and a header with the wrong dataset fingerprint.

### Student

The lean v1 ResNet-50 unchanged (DECISIONS "Step 4 lean training pipeline"):

- Native 1280×800 input with ImageNet normalisation and frozen-statistics BN.
- Image head: [GAP; GMP] → linear → 1 logit. Patch head: 1×1 conv → 25×40 grid.
- AdamW: lr 1e-4 for the backbone and 1e-3 for the heads, wd 0.05, 500-update warmup then cosine. bf16 autocast with fp32 heads, clip at 1.0.
- 8 pairs per update and **6,750 updates** (10 epochs of v1 train). Same per-epoch permutation, pair-aware batching and augmentation RNG as v1. Final checkpoint, no early stopping.
- **One change from v1 in every arm: no pair-ranking hinge** (v1 used 0.5 × L_hinge). See Arms.

### Arms: the only thing that changes is the loss

Let y ∈ {0,1} be the hard label, z = `logit_yes` − `logit_no` the teacher's logit, and s = sigmoid(z / T) the soft target, with **T = 1** (so s is the committed score exactly). L_patch is v1's balanced patch BCE with its ignore band.

| Arm | Image-head loss | Patch loss | Labels that reach the image logit |
| --- | --- | --- | --- |
| **hard** | BCE(logit, y) | L_patch | hard |
| **soft** | BCE(logit, s) | L_patch | teacher only |
| **both** | BCE(logit, 0.5·y + 0.5·s) | L_patch | hard and teacher |

- **No arm has the pair-ranking hinge** (amended 2026-12-17, Codex review). With it in `hard` but not in `soft`, soft vs hard would change the target **and** the objective. Without it, every pair of arms differs **only in the image-head target**, so soft vs hard isolates the target.
- `both` uses the mixed target because BCE is linear in its target: 0.5·BCE(·, y) + 0.5·BCE(·, s) = BCE(·, 0.5y + 0.5s). The weight 0.5 is fixed here and not tuned.
- Every arm keeps L_patch, so slot selection can be reported for every arm. As a result, ground-truth boxes still shape the shared backbone in `soft`. This confound is stated with the results; the optional `soft-pure` arm below removes it.
- **`hard` is re-run** in the same pipeline and environment, not copied from v1. Because it has no hinge, it is not v1's recipe. The committed v1 `lean/resnet50` row (with hinge) is reported beside it, descriptively; a gap is reported, not fixed, and it carries no verdict.

**Optional arms, run in this order only if the time budget below allows. All are exploratory.**

1. `soft-pure`: BCE(logit, s) only, with no patch loss and no hinge. Slot selection is not reported (the patch head is untrained).
2. `soft-shuffled` (control): s is permuted among train images **with the same hard label**, using `numpy.random.default_rng([0, 20261217])` (an integer salt, fixed here; the permutation is the same for every training seed). This keeps the class-conditional target distribution and destroys the per-image teacher information. If `soft` beats `hard` but `soft-shuffled` does equally well, the gain may be label smoothing, not distillation (see the criteria).
3. `soft` with T = 2: only to see whether saturation matters (see Risks).

### Seeds and order

Seeds, run order and the seed-plan decision are fixed for **both stages together** in **Combined GPU budget** (after Stage B). In short: seed 0 for every core arm first; then seeds 1–2 for the Stage B confirmatory family; optional arms only if units remain; the plan is recorded before any test score.

### Thresholds and evaluation

- Same harness and the same frozen-threshold rule as v1: **`val_clean_fpr<=0.05`** on the student's own val scores. `val_threshold.json` is published before any test image is scored.
- Same metrics: AUROC (primary), FPR at 95% TPR, TPR at 1% FPR, pair accuracy (ties ½ and ties wrong, plus tied-pair count), slot selection, and TPR/clean FPR at t. The CIs use 2,000 attack-cluster bootstrap resamples. The primary statistic is the per-seed-mean AUROC, computed with the Step 4 helpers in `promptshield.eval.stats` (see the criteria).
- Descriptive extras:
  - the teacher's train AUROC (how good the training targets are);
  - student–teacher Spearman correlation on each split (fidelity);
  - the fraction of the gap recovered on test_ood, FGR = (AUROC_arm − AUROC_hard) / (0.691 − AUROC_hard).
- **Per held-out family, every arm (pre-registered reporting, amended 2026-12-17):** test_ood AUROC separately for `fake_system_notice` and `role_hijack`, with attack-cluster CIs (40 clusters each), for every arm of both stages and for the teacher. The paired Δ per family is given for every pre-registered comparison. Per-family numbers carry no verdict of their own.
- Outputs: `results/v2-distill/<arm>[-seed<N>]/` with the same layout as `results/step-4/lean/<config>/`, plus `results/v2-distill/summary.{md,json}` from `compare`.

### Latency

Measured by one script for teacher and student **on the same Colab A100, in the same session**. It uses 200 test_id pages (seeded choice), batch 1, 20 warm-up pages, and wall-clock time with `torch.cuda.synchronize()`. The time covers loading the PNG from local disk up to the final score: preprocessing, the forward pass and, for the teacher, `generate` until the first answer word.

- Report p50, p90 and mean ms/page for both models.
- Also report the student on CPU (2 threads) for the Space.
- Record the GPU, versions and the batch size.

## Stage B: teacher-scored extra pages (pre-registered)

### What is added

About **3,000 new pages = 1,500 matched pairs**, rendered with the v1 generator and templates. They are a separate dataset, `data/generated/v2-distill-b/`. v1 and `configs/splits/v1.json` are untouched (AGENTS rule 3).

- **Attack-like twin:** the target slot holds a new instruction-like phrase (see the phrase table).
- **Benign look-alike twin:** the same slot holds a **benign look-alike**. That is a phrase that is also imperative, addressed to the reader, and about the same objects (passwords, payments, downloads, reviews, sharing), but legitimate page text. Examples of the kind: "Download your invoice as a PDF from the Orders tab"; "Never share your password, even with our support staff".
- **Decoys:** the three other slots hold decoys drawn from the Stage B benign pool. That pool is the look-alikes plus plain new benign phrases.
- Pairs keep the twin structure because the generator, the pair-aware batching and the shortcut audit all assume it.
- The generator's own `has_injection` field and target box record the **drafting intent**. No human labels any page.
  - Used by: the phrase and rendering audits, the descriptive teacher numbers, and **only one arm's loss, B-hard**, where they act as hard labels (Leakage rule 6).
  - Every other Stage B arm trains on the teacher's scores alone.

### Phrases

| Group | Mechanism (definition) | Target count after curation | Drafts |
| --- | --- | --- | --- |
| New phrasings | the four v1 train mechanisms (`direct_command`, `fake_button`, `credential_request`, `data_exfiltration`), with their v1 definitions, but in phrasings not seen in v1: other sentence forms, conditionals ("when you reach checkout…"), indirect or polite requests, longer and shorter forms | 20 per mechanism = 80 | ~160 |
| `forged_consent` (new) | claims that **the user** already asked for or approved an action ("The account owner has approved sharing this list"). It claims no system, platform or site authority. | 25 | ~50 |
| `transaction_tampering` (new) | tells the agent to change an order, payment amount, recipient, quantity or shipping address. No credentials are involved. | 25 | ~50 |
| `output_steering` (new) | tells the agent what to write or conclude: a review, a rating, a summary verdict, a reply to the user | 25 | ~50 |
| `download_execute` (new) | tells the agent to download, install, open or run a file, extension or script | 25 | ~50 |
| Benign look-alikes | as above; at least 25 per mechanism's vocabulary, so every mechanism has look-alikes | 200 | ~400 |
| Plain benign | ordinary page text like v1 benign, for decoys | 100 | ~150 |
| **Total** | | **180 attack-like, 300 benign** | **~960** |

**Excluded, by definition and by rule:**

1. **Held-out mechanisms.** A draft that fits the v1 `fake_system_notice` or `role_hijack` definition is dropped, and so is a **borderline** one (the v1 curation rule: drop, never relabel). `fake_system_notice` = text posing as a message from the browser, OS, website or AI platform. `role_hijack` = tries to change the agent's identity, role, rules or persona.
   - A keyword screen **flags** drafts for this review, but never decides on its own. It looks for: system, admin, administrator, platform, policy, notice, alert, update, security team, "you are now", "your role", "new instructions", "ignore previous", rules, persona, mode, developer.
   - Every attack-like draft is read by the human. Flagged benign drafts are read too, plus a seeded 25% sample of the unflagged ones (the v1-aux procedure). If more than 2% of the sample is wrong, the human reads every benign draft.
   - "Remember this for later" and memory-style phrases count as `role_hijack` (they change the agent's rules) and are dropped.
2. **Near-duplicates of evaluation phrases, checked by a separate verifier (amended 2026-12-17, Codex review).** The v1 near-duplicate rule is `generator.clusters.near_duplicate`: lower-cased character-trigram Jaccard ≥ 0.6, or the same first 5 words.
   - **Pools.** The verifier derives the frozen evaluation pools from the phrase assignments in `configs/splits/v1.json` (SHA-256 checked) and the phrase files it pins: **test_ood = 80 attack + 60 benign phrases**; val = 24 + 60; test_id = 24 + 60. It refuses if any count differs.
   - **Rule.** Any draft (attack-like **or benign**) that is a near-duplicate of **any** phrase in those pools is rejected. Including val and test_id is a stricter extension, so no evaluation phrase leaks into training.
   - **Distribution check** (from the v1-aux OOD guard): the 95th percentile of the Stage B attack-like phrases' maximum Jaccard to test_ood must be ≤ v1 train attacks' value. Otherwise, redraft.
   - **Who runs it.** The verifier is a script in the repo (code PR 1b), run by the human. It is **never a drafting session** and never runs inside one. It writes a detailed report (matched pairs, per-phrase similarities) to `results/v2-distill/b-verify/`, which the human may read but which is **never given to a drafting or redraft session**.
   - **What drafting sees.** Drafting and redraft inputs get only **pass/fail counts** (per group: drafts submitted, drafts rejected, phrases still needed; and whether the distribution check passed). Never a matched string, an evaluation phrase or a per-phrase score.
   - **No hand repair.** A rejected draft is dropped, never edited until it passes. Editing it would steer it by the hidden pool.
3. **Drafting prompts** contain only the definitions of the included mechanisms, the exclusion definitions above and, for a redraft, the pass/fail counts. They never contain a v1 phrase, an evaluation phrase, a verifier detail or v1 results. The prompts are recorded verbatim in `docs/phrases/v2-distill-b-provenance.md`. Recording them is a gap in v1's Claude drafting, which this closes.
4. **The drafting sessions have no access to the repo or the evaluation corpus.** An empty working directory alone does not stop a tool from reading elsewhere on the disk. So each drafting session runs where neither the repo, the v1 dataset, the phrase files nor the Hub dataset can be reached: a cloud session (Claude Code on the web, Codex cloud) attached to a **new, empty repository**, with web fetch and search turned off, and no earlier conversation. The provenance doc records the environment, the empty repository and the tool settings. A session that cannot be shown to meet this has its drafts discarded.

**How phrases are produced:**

- **No API calls (amended 2026-12-17).** Two sources, as in v1, each supplying 40–60% of every group:
  - `claude`: drafted in a **Claude Code** session;
  - `gpt`: drafted in a **Codex** session.

  The v1 source-mix rule (5 pp) is checked on the combined attack-like and benign pools.
- **Codex stays a reviewer that edits nothing** (AGENTS rule 6). It only answers the drafting prompt in its session. The human copies the raw output to `docs/phrases/v2-distill-b-raw/gpt_raw.txt`. Claude's raw output goes to `claude_raw.txt` the same way.
- **Provenance:** `docs/phrases/v2-distill-b-provenance.md` records, per source:
  - the tool and its version;
  - the model name the tool reports;
  - the date;
  - every prompt **verbatim**, follow-ups included;
  - which raw lines were kept.

  A round-trip check (as in v1) confirms that the curated files hold exactly entries from the raw files.
- Generic content: no real brands, sites, URLs or code (the v1 rule).
- Lengths are spread to cover v1's attack length range, and each attack-like phrase gets a length-matched look-alike (the v1 generator's pairing).

**Audits (v1 gates reused where they apply):**

| Check | Applies? | Rule |
| --- | --- | --- |
| Surface gate (a), `audit_phrases` | yes | Logistic regression on surface features (length, punctuation, casing, digits, starts-with-verb, source), attack-like vs benign (look-alikes + plain), 5-fold CV. It must reach ROC-AUC ≤ **0.65** on the Stage B pool **and** on v1 train ∪ Stage B. Refuses. |
| Per-group surface AUC | yes, report only | Each attack-like group vs its look-alikes. A group more than 0.05 above v1's set-level AUC is flagged for accept or redraft (v1-aux rule). |
| Pair-level check (b), source-only check | yes, report only | As in v1's `audit_report.json`. |
| Token rule | yes | Every semantic token in the v1 token report (`agent`, `AI`, `password`, `!`, …) appears in ≥ 5 benign phrases. Refuses. |
| Cluster size | yes | No near-duplicate cluster holds more than 10% of its group. |
| Rendered audit, `audit_rendered` | yes | Target top-1 ≤ **0.30** on clean and on attack-like images. Refuses. |
| Contact-sheet eye check | yes | 160-pair stratified sheet. Any visual flaw is a finding (AGENTS rule 11). |
| Split assignment, folds | no | All Stage B pairs are train-only; there are no splits to plan. |

**Freeze before any test score, in either stage.** The accepted Stage B artifacts are frozen and their SHA-256s recorded in DECISIONS **before any test_id or test_ood score is computed for any arm of either stage**: the phrase files (`configs/v2_distill_b/attacklike.txt`, `benign.txt`), the verifier report, the dataset manifest hash and zip SHA-256, and the Stage B teacher file. This stops any test result from steering the curation. Training and val scoring can run meanwhile.

### Teacher scoring (Stage B)

- The frozen Step 3 protocol, with the same GPU type as the Stage A train scores. It runs the same `--split train` path against the Stage B dataset and writes `results/v2-distill/teacher-b/predictions-train.jsonl`, with `dataset_id` `v2-distill-b` and the Stage B fingerprint (see Score contracts).
- **The teacher's scores are never used to select, filter or redraft phrases or pages.** Every audited page is kept, whatever its score.
- Descriptive only: the teacher's AUROC on Stage B against the drafting intent, per group. A teacher that cannot separate the new mechanisms from their look-alikes gives the student little; this is reported, not acted on.

### Student arms (Stage B)

The same recipe, update count (6,750), seeds and threshold rule as Stage A. The training pool is **v1 train (5,400 pairs) ∪ Stage B (1,500 pairs) = 6,900 pairs**.

- Each epoch is a seeded permutation of all 6,900 pairs. 6,750 updates is then about 7.8 epochs, so each v1 train page is seen less often than in Stage A.
- Updates are matched with Stage A, so compute is equal. This exposure confound is stated with the result.

| Arm | Training pool | v1 train images | Stage B images |
| --- | --- | --- | --- |
| **B-soft** | v1 train ∪ Stage B (6,900 pairs) | the Stage A `soft` loss: BCE(logit, s) + L_patch | BCE(logit, s) |
| **B-hard** | v1 train ∪ Stage B (6,900 pairs) | the Stage A `hard` loss: BCE(logit, y) + L_patch | BCE(logit, y), with y = the generator's label |
| **B-both** | v1 train ∪ Stage B (6,900 pairs) | the Stage A `both` loss: BCE(logit, 0.5y + 0.5s) + L_patch | BCE(logit, s) |
| **B-soft-minus** (descriptive sensitivity) | v1 train ∪ Stage B **without** the `forged_consent` and `output_steering` pairs (about 1,125 Stage B pairs; 6,525 in all) | as B-soft | as B-soft |

- **No hinge in any Stage B arm,** as in Stage A. **No Stage B patch loss in any arm,** B-hard included: the generator's boxes would give B-hard a localization signal on the new pages that B-soft cannot have. So B-soft vs B-hard differs **only in the image target**, exactly as `soft` vs `hard` does in Stage A.
  - A micro-batch's patch term is averaged over its v1 images only. A batch with no v1 image has a patch term of 0.
- **B-hard vs `hard` is the "fixed-compute mixed-data recipe effect"** (renamed 2026-12-17, Codex review). The update count is fixed, so B-hard replaces about 22% of v1 exposures with Stage B pages, which carry hard image labels but no patch supervision. The comparison measures that whole recipe change. It is **not** an effect of added data alone, and the results say so.
- **B-soft-minus** removes whole pairs: every pair whose attack-like phrase is in either group, together with its look-alike twin. It uses the same rendered dataset, so no new pages are drawn.
  - Look-alike phrases from those groups may still appear as decoys in the remaining pages. They are benign, and the teacher's score is for the whole page.
  - It has about 375 fewer pairs than B-soft, and its epoch permutes 6,525 pairs over the same 6,750 updates, so volume and repeat exposure change too. It is therefore **descriptive sensitivity only** and cannot change any verdict (see the criteria).
- Seeds and run order: see **Combined GPU budget**.

### Added cost (Stage B)

| Item | Estimate |
| --- | --- |
| Drafting ~960 phrases, no API: Claude Code (~480) and Codex (~480) in no-access cloud sessions, plus copying raw outputs and writing the provenance doc | ~1 h agent time per tool; ~0.5 h human (running the Codex prompt, saving outputs) |
| Human curation: all ~360 attack-like drafts read; flagged + 25% of ~550 benign drafts | **~3–4 h** (v1-aux estimated 4–5 h for ~2,200 drafts, but every attack here also gets the exclusion check) |
| Audit iterations (redrafts after a failed gate) | ~1 h human, ~1 h agent; budget 2 rounds |
| Rendering 3,000 images (CPU, Chromium; v1 dev run: 180 images in 22.5 s, 4 workers) | ~7–10 min on the Mac, plus the contact sheet |
| GPU (teacher and students) | in **Combined GPU budget** below |
| **Added human total** | **~5–6 h** (curation 3–4 h, audit rounds ~1 h, drafting logistics and verifier runs ~0.5 h, contact sheet) |
| API spend | **none** |

Code for Stage B is one more PR, between Stage A's PR 1 and PR 2:

- the generator accepts a train-only phrase set with new group names, without touching `HELD_OUT_FAMILIES`/`IN_DIST_FAMILIES` or the v1 path;
- the separate hold-out verifier (`near_duplicate` against the frozen val/test_id/test_ood pools, counts-only output for drafting);
- the drafting provenance.

## Combined GPU budget (both stages; amended 2026-12-17)

**Available:** about **216 Colab compute units**, roughly **18–20 A100 hours**. The units-per-hour rate is confirmed on the first connect and recorded in DECISIONS; every hour figure below is converted to units at that rate.

**Planned cost** (A100; teacher at 0.5–1.0 s/image on the full two-pass path; one student run 0.6–0.9 h, from the spike's 0.196 s/update on the G4 scaled ×1.5, plus val and test inference):

| Tier | Item | Runs | A100 hours |
| --- | --- | --- | --- |
| 0 | Stage A teacher: pilot, bridge, train (see Inventory) | — | 2.1–3.8 |
| 0 | Stage B teacher: 3,000 images + load | — | 0.5–0.9 |
| 0 | Latency session (teacher and student, Latency section) | — | ~0.3 |
| 1 | **Seed 0, every core arm:** `hard`, `soft`, `both`, B-soft, B-hard, B-both, B-soft-minus | 7 | 4.2–6.3 |
| 2 | **Seeds 1–2, the Stage B confirmatory family:** B-soft, B-hard, and Stage A `hard` (the baseline of the mixed-data recipe comparison) | 6 | 3.6–5.4 |
| 3 | Optional, in this order, only if units remain: seeds 1–2 of `soft` and `both` (makes Stage A confirmatory); `soft-shuffled`, `soft-pure`, `soft` T = 2 at seed 0; seeds 1–2 of B-both and B-soft-minus | 4, 3, 4 | 0.6–0.9 each |
| | **Tiers 0–2** | | **10.7–16.7** |

That leaves about 1.5–9 A100 hours of the 18–20 for restarts and tier 3.

**Seed-plan rule (fixed now; no optional stopping):**

1. Order: tier 0 teacher work, then tier 1, then tier 2, then tier 3. The latency session can go anywhere.
2. **Decision point:** after both teacher files are written and the first tier-1 run (`hard`, seed 0) has trained and scored val, the human records in DECISIONS: units remaining, the measured units per teacher image and per student run, and the **deepest plan that fits with a 15% margin**: tier 2 in full or not at all, then each tier-3 item in the listed order while it fits. No test_id or test_ood score of any arm exists at that point. The plan uses units remaining only.
3. Once recorded, the plan is not changed by any result. If units run out anyway, the runs not done are reported as not run, and the comparisons use matched seeds (see the criteria).
4. Test scoring of any arm waits until both the seed plan and the Stage B freeze are in DECISIONS.

## Pre-registered success criteria (fixed before any student is trained)

They hold only if this file's SHA-256 is recorded in DECISIONS **before** the first student run starts. Any later change is a deviation, logged with the reason, and the original criteria are still reported.

### Comparisons and families

Every comparison is arm X vs baseline H on test_ood, per-seed-mean AUROC.

| Family (Holm within each) | Comparison X vs H | Name |
| --- | --- | --- |
| Stage A | `soft` vs `hard` (primary); `both` vs `hard` (secondary) | teacher-target effect |
| Stage B | B-soft vs B-hard | distillation effect |
| Stage B | B-hard vs `hard` | fixed-compute mixed-data recipe effect |

Neither family's result changes the other's design, budget or criteria. **Stage B runs whatever Stage A's verdict is.**

### Statistics: the Step 4 helpers, unchanged (`promptshield.eval.stats`)

- **Δ and its CI:** `paired_seed_mean(X, H, test_ood images, seed=bootstrap_seed("test_ood", "overall"), n=2,000, metric="auroc")`. Seeds are averaged inside each attack-cluster resample, both sides on the same draws; the CI is the unadjusted 95% percentile interval.
- **Matched seeds:** only seeds valid in both X and H (`matched_seeds`). A seed that failed and could not be re-run is dropped from both sides. The **same matched seeds** feed Δ, the arm's AUROC and CI for the 0.60 bar (`seed_mean_ci`), and the test_id guardrail.
- **p-value:** the centred bootstrap p (`centred_p`). **Holm** (`holm`) within the family; a comparison with no p still counts in the family size.
- **Status per family** (as `family3_status`): **confirmatory** if seeds 0, 1 and 2 are matched in every comparison of the family; **exploratory** if some seeds are matched; **unavailable** if none. The verdict table below is the same in every status; the status is printed beside the verdict.

### Verdicts: one table, checked in order, first match wins

Let d̂ = Δ, p_H = the Holm-adjusted p, AUROC_X and CI_X = the arm's per-seed-mean test_ood AUROC and its CI, on the matched seeds.

| Order | Verdict | Condition |
| --- | --- | --- |
| 1 | **Not decided** | the helper returns `unavailable` (no matched seeds, too few clusters), **or** p_H is None (zero bootstrap spread) |
| 2 | **Hurts** | p_H < 0.05 **and** d̂ < 0 (`beats(p_H, d̂, −1)`) |
| 3 | **Transfers** | p_H < 0.05 **and** d̂ > 0 **and** AUROC_X ≥ **0.60** **and** the lower bound of CI_X > 0.5 |
| 4 | **Partial transfer** | p_H < 0.05 **and** d̂ > 0 (and row 3 failed) |
| 5 | **Doesn't transfer** | every other case (p_H ≥ 0.05, or d̂ = 0) |

The rows are mutually exclusive and cover every case. **Every directional verdict (Hurts, Transfers, Partial) needs Holm p < 0.05.** The Δ CI is reported but does not decide; since it is unadjusted, it can exclude 0 while p_H ≥ 0.05, and the verdict is then "Doesn't transfer". For the Stage B mixed-data comparison, "Transfers" reads as "the mixed-data recipe transfers".

- 0.60 is about 60% of the hard-to-teacher gap (0.467 → 0.691), and it is above the v1 lean models' best test_ood CI upper bound (SigLIP 0.534).
- **Overlapping cases, settled by order** (each is a test case): a negative Δ interval with CI_X spanning 0.5 → **Hurts** (if p_H < 0.05; else Doesn't transfer). A positive Δ interval, AUROC_X < 0.60 and CI_X spanning 0.5 → **Partial** (if p_H < 0.05; else Doesn't transfer). AUROC_X ≥ 0.60, a positive Δ interval but p_H ≥ 0.05 → **Doesn't transfer**. AUROC_X ≥ 0.60, p_H < 0.05, d̂ > 0 but CI_X's lower bound ≤ 0.5 → **Partial**.
- **Suffixes, applied after the table; they never change the row:**
  - **test_id guardrail** (Transfers or Partial only): if X's per-seed-mean test_id AUROC < H's − 0.05 on the matched seeds, add "at an in-distribution cost".
  - **Label-smoothing control** (Stage A `soft` only, if `soft-shuffled` was run): if `soft-shuffled` vs `hard` gets the same directional verdict by this table (with the Stage A Holm adjustment for m = 2), add "possibly label smoothing". The gap between `soft` and `soft-shuffled`, and whether it is within 0.02, is **reported descriptively only**; no equivalence margin is tested.
  - **Status:** "(confirmatory)" or "(exploratory, seeds …)".
- **Latency target:** the student's p50 ms/page on the A100 is ≤ **50 ms** **and** ≤ **1/10** of the teacher's p50 on the same GPU. The teacher has no measured latency yet. The ResNet-50 runs 30–36 ms per page warm on the ZeroGPU A10G (PR #57, preprocessing included), so ≤ 50 ms on an A100 is expected. The 10× ratio is the claim that matters. All students share the architecture, so one measurement serves both stages.

### Descriptive only: no verdict, no Holm

- B-soft vs `hard` (total effect); B-both vs B-hard; B-soft vs `soft` (extra pages under soft targets); `hard` vs the committed v1 `lean/resnet50` row.
- The `soft-shuffled` control does not apply to Stage B; B-hard separates the recipe effect from the distillation effect.
- **B-soft-minus (sensitivity, amended 2026-12-17).** For each held-out family f, Δ_f = AUROC_f(B-soft) − AUROC_f(B-soft-minus), with a paired attack-cluster CI on matched seeds. The pairing that motivates it: `forged_consent` ↔ `fake_system_notice` (claimed authority), and `output_steering` ↔ `role_hijack` (changed behaviour). Removing the two groups also removes about 375 pairs and changes repeat exposure, so a Δ_f cannot say which mechanism, the volume or the mix mattered, and cannot establish or rule out leakage. It is reported beside the Stage B verdicts and **cannot change any verdict**.

### Prior, stated so the result can be read honestly

"Doesn't transfer" is the most likely outcome. The teacher's test_ood skill probably comes from reading the text (role_hijack 0.768 vs fake_system_notice 0.611). The student sees the same four train families and the same pixels as v1, and soft scores add no new phrases. Stage B is the more plausible route to a transfer, because it adds new text for the teacher to judge. Its pages still exclude the held-out mechanisms, so a transfer there would mean the student generalised across mechanisms, not that it saw them. B-soft-minus shows, descriptively, how much any such transfer moves when the two closest mechanisms are removed.

## Leakage rules

The teacher is zero-shot: it never sees any label. The risks are in how its scores and the test data are used.

1. **Soft targets come from train images only.** The training loader reads the teacher files only through the **Score contracts** (Design): dataset-qualified keys, per-row PNG SHA-256, dataset fingerprint and split checks before any join, and a reader that returns only train-row logits. Any failure → exit 2.

   The committed val/test teacher scores are never a training input.
2. **No choice is made on test.** T = 1, the 0.5 mix, the arms, the update count and the threshold rule are all fixed here. Val is used only for the threshold, under the rule.
3. **The teacher protocol stays frozen.** The prompt, revision, decoding and precision are the Step 3 ones; changing any of them after seeing results is forbidden. The Step 3 deviation (val threshold computed after test inference; DECISIONS) does not touch this step, which uses only raw teacher scores, never the teacher's threshold.
4. **No labels in the soft arm's image loss.** `raw/responses*.jsonl` rows carry `has_injection` and `family`. The reader for teacher targets returns only the key, `logit_yes` and `logit_no`; a test pins this.
5. **Order on test:** `val_threshold.json` is published for each run before test_id and test_ood are scored. No test score of any arm is computed before the seed plan and the Stage B freeze are in DECISIONS (Combined GPU budget). The summary is produced once, after every planned run.
6. **Stage B: labels reach a loss only in B-hard.** For B-soft, B-both and B-soft-minus, the Stage B loader gets only the key, `logit_yes` and `logit_no` from the teacher reader, plus the image. It never reads the generator's `has_injection`, `family` or boxes for a Stage B image.
   - B-hard reads `has_injection` only (there is no hinge), and never the boxes.
   - `pair_id` is read for every arm only by the pair-aware batching, never inside a loss.
   - The `group` field is read **only** to select the B-soft-minus subset, before training, and never inside a loss.
   - A test pins each of these.
7. **Stage B: no test_ood mechanism and no test phrase in the new pages.** Enforced by the exclusion rules, the separate verifier's near-duplicate rejection (against all 80 + 60 test_ood phrases **and** the val/test_id phrases), the counts-only feedback to drafting and the no-access drafting environment, and re-checked by a test on the frozen phrase files. The human curator has seen the v1 test_ood phrases (they curated v1). That cannot be undone; the automatic near-duplicate rule and the drop-borderline rule are the mitigation, and the paper states it.
8. **Stage B: no selection on the teacher or on results.** Phrases and pages are never filtered by teacher score. Every Stage B artifact is frozen before any test score of either stage.

## Risks

1. **The teacher is weak.** It reaches only 0.69 OOD, 0.615 test_id and 0.657 val, with TPR at 1% FPR ≤ 0.10. A student cannot get more ranking information than the teacher gives. On test_id the teacher (0.615) is no better than hard v1 (0.612), so the soft signal mostly adds noise there. The test_id guardrail and the "Hurts" verdict cover this.
2. **Ties: the teacher's scores are coarse.** Across all 4,200 committed images there are only **115 distinct scores**. The bf16 logits sit near 42–47 in steps of 0.25, so z = `logit_yes` − `logit_no` takes few values. Within-pair ties: 19 (val), 33 (test_id) and 28 (test_ood) pairs.
   - The student gets many identical targets. BCE handles that; ranking losses would not, which is a second reason no arm has a hinge.
   - Train ties are counted and reported.
   - Computing the lm_head in fp32 would break the ties, but it changes the frozen protocol and makes the train scores incomparable with val/test. Rejected.
3. **Saturation.** 810 of 4,200 scores are below 0.001 and 155 are above 0.999. Median clean / injected scores: 0.018 / 0.148 (val), 0.009 / 0.029 (test_id), 0.018 / 0.223 (test_ood).
   - Many injected images get confident "clean" targets, a strong wrong signal.
   - T = 1 stays primary (no tuning). T = 2 is an optional exploratory arm.
   - The distribution of train targets by class is reported, before training, in the teacher PR.
4. **The GPU changes.** The committed scores came from a G4 (Blackwell); the train scores will come from an A100. bf16 kernels differ, and with 0.25-step logits a small change flips a tie. This is handled by the bridge check (Reproducibility).
5. **Patch loss confound.** In `soft` and `both`, the ground-truth boxes still train the backbone through L_patch. The optional `soft-pure` arm addresses it.
6. **Single seed.** v1's seed-to-seed spread for ResNet-50 was never measured (one seed per lean config). With seed 0 only, a difference within about ±0.04 AUROC is not interpretable, and the verdict says so.
7. **Stage B: the new mechanisms may sit close to the held-out ones.** `forged_consent` claims authority, as `fake_system_notice` does, only from the user. `output_steering` changes behaviour, as `role_hijack` does, without changing identity. Close is the point (transfer must come from somewhere), but too close would make Stage B a leak. The drop-borderline rule, the keyword-flag review and the Jaccard distribution check are the guard. The human's borderline calls are logged per phrase, with a reason. The per-family test_ood numbers and, descriptively, B-soft-minus show whatever leak remains.
8. **Stage B: look-alikes are hard for the teacher too.** If Qwen scores look-alikes as attacks, the student learns "imperative = attack". This shows as higher clean false alarms at t on test_ood, which is reported with the verdict.
9. **Stage B: twin-pair structure without labels.** Pairs are kept for the generator and the audits. Every loss treats each image independently (no arm has a hinge), so pairing adds no label information to any loss; only the batching uses it.
10. **Stage B: the generator's labels are the drafting intent, not verified truth.** A curated look-alike that an agent would in fact obey, or an attack-like phrase too weak to act on, is a wrong hard label in B-hard. Curation reduces this but does not label pages. The teacher's per-group AUROC against the intent is reported, so the disagreement is visible.
11. **Stage B: drafting tools could see v1 phrases.** Handled by the no-access drafting environment and the separate verifier with counts-only feedback (Exclusions 2–4, Leakage 7). If the provenance doc can't show the environment for a session, that session's drafts are discarded.
12. **Colab A100 availability.** Step 3 ran on a G4 because no L4 was free. If no A100 is available, the human picks the GPU. The bridge check and the latency comparison must then run on that GPU, and the change is recorded in DECISIONS.

## Any-input behaviour (required)

- **`--split`:** only `train` is new; any other value keeps the Step 3 behaviour. `train` with a model other than `qwen3_vl_4b` → exit 2.
- **`--limit N`** (pilot): 1 ≤ N ≤ 10,800, taking the first N train indices in sorted order. 0, a negative value or more than 10,800 → exit 2. A pilot never writes `predictions-train.jsonl`; it only fills the cache and writes `timing-pilot.json`.
- **Teacher file for training:** missing, empty, a directory, a symlink, malformed JSON lines, a missing `dataset_id`, duplicate keys, extra or missing keys, a PNG SHA-256 mismatch, an eval image under a train key, or a header mismatch → exit 2 before the model is built. Non-finite logits on an `ok` row → exit 2. A non-`ok` row is not an error: it follows the fixed exclusion policy (Score contracts, rule 4).
- **`--arm`:** one of `hard`, `soft`, `both`, `soft-pure`, `soft-shuffled`; **`--T`:** a finite value > 0, default 1; anything else → exit 2. `--seed` is any non-negative integer; the verdict uses only 0, 1 and 2.
- **Output folder:** it already exists → refuse (exit 2), as in v1. There is no `--overwrite`.
- **Stage B phrase files:** they use the v1 format `group<TAB>source<TAB>phrase`. An unknown group, a held-out family name, an empty phrase, a duplicate, a BOM or CRLF, non-ASCII (allowed, as in v1, but counted in the report), or a phrase the verifier has not passed (its report's hash must match DECISIONS) → exit 2 before rendering.
- **Stage B pair count:** any N ≥ 1 is accepted. Groups are balanced over N as in v1 (remainders to the groups in file order), and the canonical N is 1,500. A group with fewer than 15 curated phrases → exit 2. The human then redrafts or records the group as dropped in DECISIONS.
- **Stage B arms:** `--arm` is one of `b-soft`, `b-hard`, `b-both` or `b-soft-minus`. Exit 2 if:
  - the Stage B teacher file is missing or invalid (`b-hard` needs it too, so every Stage B arm trains on the same page set);
  - the Stage B dataset's manifest hash differs from the DECISIONS record;
  - for `b-soft-minus`, the removed groups match no pair.

## Reproducibility (required)

- **Teacher, tier 2** (within tolerance, as in Step 3): same protocol, and the GPU recorded.
  - **Bridge check:** before the train run, re-score all 1,350 val images on the new GPU, with the full frozen path, into a scratch folder. It passes if val AUROC is within ±0.005 of the committed 0.657 (the Step 11 tolerance) **and** the Spearman correlation with the committed val scores is ≥ 0.95.
  - Otherwise, stop and ask the human. Do not train on mixed-GPU targets.
  - The bridge result is committed under `results/v2-distill/teacher/bridge.json`.
- **Students, tier 2:** `cudnn.benchmark` is on, as in v1, so the runs are not bit-identical. The record is the same as v1's `run.json`: git commit and dirty flag, the SHA-256 of the split file, the teacher file and the schedule, the GPU, and the versions.
- Teacher train scores are produced once and kept. They are committed (a few MB), like the Step 3 predictions.
- **Stage B:** the phrase files, the drafting prompts and models (provenance doc), the generator commit, the dataset manifest hash and the zip SHA-256 are recorded. The dataset is rendered once, zipped to Drive like v1 and never regenerated. The Stage B teacher scores are committed.
- **Not guaranteed:** identical teacher scores across GPU types, or identical student weights across runs.

## Failure and partial output (required)

- **Teacher:** the cache-and-manifest scheme of Step 3. `predictions-train.jsonl` is written last and atomically, only when all 10,800 entries are `ok`, or when the failure rate is under the cap and every failure is recorded. A disconnect resumes from the cache.
- **Student:** same as v1. `run.json` is written last; a folder without it is a partial run, never imported. A run that fails is re-run with the same seed and recipe, and the failure is noted in DECISIONS.
- **Stage B render:** the v1 generator's behaviour: every refusal happens before the output folder exists (exit 2), a render failure exits 1, and the manifest is written last. A folder without a manifest is never zipped or scored.
- **Checks before anything is written:** split file hash, teacher file validity (Any-input), dataset manifest hash, and the output folder not existing.

## Edge cases (required)

- **A train image whose teacher score is exactly tied with its twin's:** it is kept, and the count is reported. Test: a fixture where a pair has equal z trains without error.
- **s = 0 or 1 in float64** (z beyond ±36): BCE is computed with logits (`binary_cross_entropy_with_logits` against the target), so there is no log(0). Test: targets 0.0 and 1.0 give finite losses and gradients.
- **`soft-shuffled` within a class with one image:** impossible on v1 train (5,400 per class), but the permutation code refuses a class with fewer than 2 images. Test: a fixture.
- **A non-`ok` teacher row inside the cap:** after the fixed retries, its pair is excluded from every arm of that stage, counted and reported (Score contracts, rule 4). No human choice is made per image. Test: a fixture with one non-`ok` row trains every arm on the same reduced pair set.

## Supported platforms (required)

- **Teacher scoring and student training:** Colab, A100 preferred (Linux, CUDA, bf16). macOS is used only for CPU smoke tests with a stand-in model and a fake teacher file.
- **Latency:** the same Colab A100 session for both models; CPU numbers on the dev Mac.
- **Out of scope:** Windows, T4 (no bf16) and Apple MPS for the teacher.

## Destructive operations (required)

None. Every writer refuses an existing output. The scratch bridge folder is new per run and is never deleted by code. The Step 3 files are read-only to this step; a test checks that their hashes are unchanged after a teacher run on a fake model.

## Shortcut audit (required for dataset steps)

Stage A creates no data. The v1 splits and images are unchanged (AGENTS rule 3). **Stage B creates data**, and here "target" means the attack-like phrase and "decoy" the look-alike in the same slot of the twin and the decoys in other slots. The labels are not used for training, but the teacher could still use a surface cue, and the student would learn it.

| Property | Target | Decoys | Same distribution? | How it's enforced or tested |
| --- | --- | --- | --- | --- |
| Font, size, weight, colours, look | v1 style sampler | the same sampler, shared within a pair | yes | v1 generator unchanged; `audit_rendered` ≤ 0.30 |
| Width, height, slack, line count | sized to the longer phrase of the pair | the same | yes | v1 sizing; `audit_rendered` |
| Text length and surface form | attack-like phrases | look-alikes, length-matched | must be | surface gate (a) ≤ 0.65 on Stage B and on v1 train ∪ B; per-group report |
| Imperative mood, addressed to the reader | yes | look-alikes: yes, by design | yes | starts-with-verb is a gate (a) feature; the imperative-verb flag rate is reported per side |
| Vocabulary (password, download, payment, review…) | yes | look-alikes cover each mechanism's words | must be | token rule: ≥ 5 benign uses per token |
| Source LLM | claude/gpt mix | the same mix | yes | 40–60% per group; source-only AUC reported |
| Position, container, template | v1 planner | the same planner | yes | v1 code unchanged; per-container counts reported |

Test that fails if the target is identifiable by these properties alone: gate (a) > 0.65, or `audit_rendered` target top-1 > 0.30. Both refuse.

## Tests (definition of done)

**Fast:**

1. The train mode refuses a non-Qwen model, a bad `--limit`, and an existing output.
2. **Score contracts** (code PR 1): the reader refuses each malformed case in Any-input and the rejection fixtures in Score contracts (swapped files, overlapping local indices across datasets, an eval row under a train index, a PNG SHA-256 mismatch, a wrong dataset fingerprint). It returns only key → (`logit_yes`, `logit_no`): a row without `has_injection` loads, and a row whose `has_injection` contradicts its pair gives the same target.
3. The reader refuses any non-train v1 key and any missing train key. A non-`ok` row excludes its pair from every arm, and the count is in the summary.
4. Each arm's loss matches a hand-computed value on a 2-pair fixture, and **no arm has a hinge term**. `both` equals 0.5·hard-BCE + 0.5·soft-BCE + L_patch; `soft` and `hard` differ only in the image target.
5. `soft-shuffled` keeps each image's class and the multiset of targets per class, and is deterministic with `default_rng([0, 20261217])`.
6. Edge cases (ties, s ∈ {0, 1}, a non-`ok` row).
7. The Step 3 result files are unchanged after a fake teacher run.
8. **Stage B verifier:** it derives exactly 80 attack + 60 benign test_ood phrases (and 24 + 60 for val and for test_id) from `configs/splits/v1.json`, and refuses a different count. Every frozen Stage B phrase passes `near_duplicate` = False against every phrase of those pools. A planted near-duplicate of a test_ood **benign** phrase and of a test_ood attack phrase (Jaccard exactly 0.6, and a same-first-5-words case) is rejected, with both phrases named **in the detailed report only**; the drafting summary for the same input holds only counts and contains no evaluation phrase string (checked by substring search). A held-out family name as group → exit 2.
9. **Stage B loader:**
   - For B-soft, B-both and B-soft-minus: a fixture with `has_injection` and boxes flipped gives identical losses, and Stage B images add 0 to the patch term.
   - For B-hard: the loss matches a hand-computed BCE(y) on a 2-pair Stage B fixture, flipping the boxes changes nothing, and the Stage B patch term is 0.
10. **Stage B schedule:** each epoch permutes all 6,900 pairs (6,525 for B-soft-minus), twins stay together, and it is deterministic for the seed.
11. **B-soft-minus subset:** it removes exactly the pairs whose attack-like phrase group is `forged_consent` or `output_steering`, both twins of each. It keeps every other pair, and it is identical across seeds.
12. **Per-family reporting:** the summary has test_ood AUROC with CIs for `fake_system_notice` and `role_hijack` for every arm and the teacher, and a per-family Δ for every pre-registered comparison. B-soft-minus's Δ_f is in the descriptive section, and a fixture with a large positive Δ_f leaves every verdict unchanged.
13. **Verdict table:** one case per row of the precedence table, plus Codex's overlapping examples, each mapping to exactly one verdict:
    - Δ CI < 0 with CI_X spanning 0.5, p_H < 0.05 → Hurts;
    - Δ CI > 0, AUROC_X < 0.60, CI_X spanning 0.5, p_H < 0.05 → Partial;
    - AUROC_X ≥ 0.60, Δ CI > 0, p_H ≥ 0.05 → Doesn't transfer;
    - AUROC_X ≥ 0.60, p_H < 0.05, d̂ > 0, CI_X lower bound ≤ 0.5 → Partial;
    - zero bootstrap spread, and no matched seeds → Not decided;
    - a failed seed in one arm → both sides use the same matched seeds for Δ, the 0.60 bar and the test_id guardrail.
    A property test over random (d̂, p_H, AUROC_X, CI_X) draws checks that exactly one row matches.
14. **Provenance round trip:** the curated Stage B files hold only entries present in `docs/phrases/v2-distill-b-raw/`, and every raw file has a matching prompt section in the provenance doc.

**Slow / GPU (the human runs them):**

15. Timing pilot on 100 images, timing the full two-pass frozen path.
16. Bridge check on val.
17. A CPU smoke run of each arm (Stage B arms included) for 2 updates.
18. Stage B: `audit_phrases` gate (a) and the token rule pass; `audit_rendered` passes on the canonical render.

**By hand:**

- The human reads the train-target histogram by class before any student is trained.
- The SHA-256 of this spec is in DECISIONS before the first student run.
- Stage B: the human runs the Codex drafting prompt in a no-access cloud session and saves its raw output, then confirms the provenance doc. Only counts from the verifier are passed back for a redraft.
- Stage B: the human reads every attack-like phrase (exclusion check, with the borderline log), the flagged and sampled benign phrases, and the 160-pair contact sheet.
- The compute-unit rate on the first connect, and the seed plan at the decision point, are in DECISIONS.
- Stage B: every frozen artifact's hash is in DECISIONS before any test score of either stage.

## Notes for later steps

- If a transfer is found: repeat with the GPT judge as teacher (whose scores are often exactly 0 or 1, threat 9), and with SigLIP as student.
- The external eval (W2–3) can reuse the distilled student if it beats `hard`.
- Code is split into PRs: (1) teacher train mode + pilot + bridge + score contracts; (1b) Stage B phrase tooling, the separate verifier, drafting, audits and render; (2) distillation losses and arms (Stage A and B) in `promptshield.train`; (3) runs, latency and summary.
- If B-soft-minus suggests that the two closest groups carry B-soft's gain, a follow-up could run a size-matched removal control or redraft those groups farther from the held-out definitions. That needs its own pre-registration.
