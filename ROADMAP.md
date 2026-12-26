# ROADMAP.md

Every agent reads this file first. It says what we are building, where we are now, and what comes next.
History (v1 course project, v2 release) stays in [PLAN.md](PLAN.md) and is frozen.

## Goal

An open-source guard that people actually use.

- **Who it's for:** developers of agents that see the screen as pixels (computer-use and browser agents).
- **What it does:** `guard(screenshot)` returns a verdict (injected or not), boxes around injected text, and a masked screenshot.
- **What "works" means:** it holds up on attack types it has never seen (defined under [Targets](#decisions-phase-1): benchmark attack types held out of all development and training), on real pages, with few false alarms, fast enough to run on every step. Speed and false-alarm targets: see [Decisions (Phase 1)](#decisions-phase-1).

## Where we are (2026-12-20)

- v1/v2 built detectors on our own synthetic pages. All of them are weak on unseen attack types (test_ood AUROC around 0.47–0.69, all methods).
- Distillation into a small model did not help. The agent study stopped at feasibility.
- Our synthetic data is the weak point. From here on we use **public benchmarks and real pages**.

## Phases

Each phase ends with a check. We don't start the next phase until the check passes.

| Phase | What | Done when |
| --- | --- | --- |
| **0 — Workflow** | This file, updated AGENTS.md, issue templates, Codex reviews on GitHub | One small task has gone through issue → branch → PR → Codex on GitHub → merge with no copy-paste |
| **1 — Landscape** | Which guards exist, do they release code and weights, which public benchmarks exist, their licences | `docs/landscape.md` merged; benchmarks and competitors chosen; speed and false-alarm targets written here |
| **2 — Honest baselines** | Run existing methods (OCR + text classifiers, Prompt Guard 2, a VLM judge, released competitors, our ResNet) on the chosen public benchmarks | One results table; the core approach picked from the numbers |
| **3 — Build the core** | Improve the winning approach on real data; boxes and mask; attack types held out for testing | Beats the best baseline on held-out attacks, within the targets |
| **4 — Package v0.1** | pip package, `guard()` API, CLI, Playwright example, docs, CI | `pip install` works on a clean machine; docs walk through one example |
| **5 — Real agent + release** | A real agent with and without the guard on a public benchmark; release v0.1.0 | Release published with honest results, including what doesn't work |

## Decisions (Phase 1)

Decided 2026-12-20 from [docs/landscape.md](docs/landscape.md). Logged in [DECISIONS.md](DECISIONS.md).

**Evaluation data**
- **[WAInjectBench](https://github.com/Norrrrrrr-lyn/WAInjectBench): CONDITIONAL.** Clean screenshots plus 6 attack types (VWA-adv, EIA, Pop-up, WASP, WebInject, VPI).
  - **Basis:** the repo has no licence file. We rely on the publisher's own [evaluation instructions](https://github.com/Norrrrrrr-lyn/WAInjectBench#-evaluation) and cite the [paper](https://arxiv.org/abs/2510.01354); the README has no citation section. We evaluate locally only and never redistribute the data or derived images.
  - **Conditional:** this use, and every FPR measured on it, is conditional until the authors add a licence. If they refuse, results on it are withdrawn.
  - **Clean pages:** the 722 benign screenshots mix plain and Set-of-Mark views in one folder, with 41 exact duplicates. The earlier "361 pages × 2 views, `i` and `i+361`" reading is unverified: the one pair checked showed different pages. The **plain view** is used, identified image by image, and counted after duplicates are removed (issue #92). These are captures of real web apps running in the VisualWebArena/WebArena sandboxes, not the live web. Since 2026-12-20 (issue #92) they give a **secondary** false-alarm rate; the headline one comes from the real clean set below.
- **Real clean set (added 2026-12-20, issue #92):** 3,000 live public pages (2,000 locked final, 1,000 dev), one per domain, sampled from the Tranco list and captured with Playwright. This is the **headline false-alarm measurement**. Only URLs, hashes and capture code go in the repo; the screenshots stay private. Flagged pages get a blind human look before they count as false alarms, with a cap on the review load. Details in [docs/specs/phase2-baselines.md](docs/specs/phase2-baselines.md).
- **[BrowseSafe++](https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus) test split:** scored through the leaderboard only (see the test-split rules below).
- **[VPI-Bench](https://huggingface.co/datasets/VPI-Bench/vpi-bench)** (CC-BY-4.0): pages rendered by us into screenshots.

**Training data**
- **BrowseSafe++ train split (`data/`, `screenshots/`): allowed**, under CC BY 4.0 with attribution.
  - Attribution ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)): cite arXiv:2610.17457 and the dataset revision used, and describe the changes in any adaptation we share (rendered crops, derived boxes).
  - The human read the full [LICENSE.md](https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus/blob/main/LICENSE.md) on 2026-12-20. It licenses the train split under CC BY 4.0. The extra conditions in the Test Split Evaluation License apply to `test/` only.
  - The card's "never in training corpora" line is read as applying to the test split.
- **Secondary source:** render the [BrowseSafe-Bench](https://huggingface.co/datasets/perplexity-ai/browsesafe-bench) HTML (MIT) into screenshots ourselves.
  - **Excluded from training for any run evaluated on BrowseSafe++**, because 6,488 BrowseSafe++ pairs are derived from BrowseSafe.
  - This holds unless the publisher names a subset that is safe to train on.

**BrowseSafe++ test-split rules** ([LICENSE.md](https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus/blob/main/LICENSE.md))
- No training, tuning or threshold calibration on test inputs.
- Publish no test content (pages, injections, task texts, screenshots, inferred labels); report aggregate scores only.
- Do not infer test labels or pairs. Box-diffing of attack/control pairs is done on the train split only.

**Phase 2 competitors**
- [WARD 0.8B](https://huggingface.co/tricao1105/WARD-0.8b)
- [WebAgentGuard 4B](https://huggingface.co/Yulin123/guard-qwen3-4b): deferred on 2026-12-26, not scored at full scale (budget)
- OCR + [Prompt Guard 2](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M)
- Prompted VLM judge: [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), as in v1
- SnapGuard, if its code is reachable
- Our v1 ResNet

Inputs by benchmark:
- **WARD and WebAgentGuard** run with their native inputs (screenshot + HTML + task) on BrowseSafe++ and on our VPI-Bench renders.
- **On WAInjectBench**, which has screenshots only, their rows are labelled **"screenshot-only ablation"**, not their native performance.

**Targets**
- **Speed:** ≤ 200 ms median per screenshot on one consumer GPU, and ≤ 1 s on a laptop CPU. Both include OCR and masking.
- **False alarms:** ≤ 1% of real clean captures flagged; stretch goal 0.5%. (Changed 2026-12-20, issue #92.)
  - **Headline:** measured on the **locked final 2,000 pages** of the real clean set, once, at the end of Phase 3. Pass/fail uses a one-sided 95% upper bound, which must be ≤ 1%. With 2,000 fully reviewed pages, up to 12 false alarms pass; with 361 pages only 0 would. Phase 2 and Phase 3 steer on the 1,000 dev pages.
  - Flagged pages get a blind human look before they count as false alarms. Pass/fail uses the exact Clopper–Pearson bound with every unreviewed flag counted as a false alarm; a row that fails only because of unreviewed flags has all its flags reviewed first. Sampled review gives labelled estimates only (Codex round 1 and re-check, PR #93).
  - **Secondary:** WAInjectBench's clean pages in both views (split dev/final like the rest), CONDITIONAL with WAInjectBench. 5 of its 6 attack types are Set-of-Mark views only, so each recall is shown next to the FPR of the same view, and each row reports the observed view difference (Set-of-Mark minus plain-view FPR, paired on matched pages), flagged only when its paired CI excludes 0 (issue #94).
  - Report BrowseSafe++ reconstructed controls separately, never pooled with real captures.
  - Measure the per-task false-alarm rate on clean agent trajectories.
- **Locked final portion (2026-12-20, issue #92):** WAInjectBench, VPI-Bench and the real clean set are each split into dev and a locked final portion. Final files live only in their own Drive folder until the unlock at the end of Phase 3. Our model is submitted to the BrowseSafe++ leaderboard once, at that point. See [docs/specs/phase2-baselines.md](docs/specs/phase2-baselines.md).
- **Detection:** recall at that operating point.
  - **Held-out-type recall** ("attack types never seen"): **2 of WAInjectBench's 6 attack types**, drawn by fixed seed and recorded before any scoring, are final-only. They never appear in development, and are never used in training data we label with them. VPI-Bench's final objectives are held out the same way, and if VPI is one of the 2 drawn types, all of VPI-Bench is final-only. Recall on these is reported per type and per objective at the unlock (issue #92).
  - **Limits of the claim:** "never seen" is by benchmark label. BrowseSafe++ train has its own taxonomy and may hold similar attacks, and some types look alike (Pop-up and VPI are both pop-ups). The results say so.
  - **Recall and FPR come from the same row** (baseline × input mode), so a screenshot-only recall is never paired with a native FPR.
  - **BrowseSafe++** gives aggregate recall and FPR only, at a threshold frozen before submission.

## Now

**Phase 1 — Landscape: done.** [docs/landscape.md](docs/landscape.md) is merged and the choices are recorded in [Decisions (Phase 1)](#decisions-phase-1).

**Phase 2 — Honest baselines: in progress.** The spec is [docs/specs/phase2-baselines.md](docs/specs/phase2-baselines.md) (issue #92). Its last section lists the follow-up issues in order.

## How we work

- **Team:** for each PR one agent builds and a different one reviews on GitHub (comment-only); Codex or Claude Code can take either role (AGENTS.md rule 6). The human decides, checks that CI is green, merges. A separate Claude chat (the advisor) plans and checks results by reading the repo.
- **Every task:** GitHub issue → branch → PR (links the issue) → review on the PR by the agent that did not build it → human checks that `gh pr checks N` is all green on the exact head (local `uv run pytest` only if CI is down) → human merges.
- **One issue = one task = one PR.** If a task grows, split it into new issues.
- **Shared context lives in the repo:** this file, AGENTS.md, DECISIONS.md, issues and PRs. Never only in a chat.
- **Versions:** releases are tagged `v0.1.0`, `v0.2.0`, … with a CHANGELOG entry.
- **Data:** every dataset has a recorded source and licence. No new synthetic training data unless a phase check says it's needed.
