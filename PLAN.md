# PLAN.md

The project plan. Each step gets its own branch (`step-N-<short-name>`) and PR.
Details for each step to be filled in.

Legend: `[x]` done, `[~]` partly done, `[ ]` not started.

## v1 — Course project (submitted 2026-12-09, release v1.0)

v1 shipped lean versions of Steps 4–8 at a single seed. What is left of them is listed under each step.

- [x] **Step 0 — Repo setup.** Repo, agent rules, skills, PR workflow.
- [x] **Step 1 — Screenshot generator v0.** 50 matched clean/injected pairs (100 images) with labels. Spec: docs/specs/step-1-generator.md
- [ ] **Step 2 — Generator v1 + splits.** ~15k images, more styles, real page backgrounds, fixed train/val/test splits by pair. Spec: docs/specs/step-2-generator-v1.md
  - [x] **2a — Synthetic v1 + v1 phrases + splits + folds.** 7,500 pairs, 6 families (2 held out for test_ood), phrase-disjoint splits, leave-one-family-out folds. Course-critical path: Step 3 starts when 2a is done.
  - [ ] **2b — Real Mind2Web backgrounds.** Deferred: built **after Steps 3–9** (course deliverables) unless the human says otherwise. Method (MHTML snapshots vs. screenshot panels) chosen by a feasibility spike.
- [x] **Step 3 — Baselines.** OCR + rules, OCR + text classifier, small VLM judge.
- [x] **Step 4 — Training pipeline.** PyTorch dataset, two-head model (image + patch), ResNet-50 end to end at native resolution.
- [~] **Step 5 — Backbone comparison.**
  - [x] DeiT-S, MambaVision-T, KAN vs. MLP heads, SigLIP, 1 seed each.
  - [ ] 3 seeds.
- [~] **Step 6 — Generalization.**
  - [x] Held-out families (test_ood).
  - [ ] Leave-one-family-out folds.
  - [ ] WAInjectBench.
  - [ ] VPI-Bench.
- [~] **Step 7 — XAI + robustness.**
  - [x] Corruption robustness.
  - [x] Target-slot attribute analysis.
  - [ ] Grad-CAM/attention vs. true boxes.
  - [ ] PGD and adaptive attacks.
- [~] **Step 8 — Sanitizer + demo.**
  - [x] Gradio demo.
  - [ ] Sanitizer: mask flagged regions.
- [x] **Step 9 — Paper.** IEEE format, Overleaf.
- [x] **Step 10 — Slides + video.** 10–12 slides, 10–12 min recording.
- [x] **Step 11 — Reproducibility check.** Reproduce notebook checks 174 numbers.
- [ ] **Stretch — Agent-in-the-loop.** Shield in front of a browser agent on a mock site.

## v2 — Public portfolio release (target 2027-01-10)

- [~] **W1 — Ship.**
  - [~] HF dataset `zocnishant/promptshield-v1`: uploaded, private (PR #54).
  - [~] HF model `zocnishant/promptshield-resnet50` + model card: uploaded, private (PR #56).
  - [ ] HF Space demo.
  - [ ] README refresh.
  - [ ] Make public.
- [~] **W2–3 — Distillation.** Distill Qwen3-VL-4B judge scores into a small fast vision detector. Report test_id/test_ood AUROC, slot selection, and ms/page vs. the teacher. Spec: docs/specs/v2-distillation.md
  - [x] Teacher: 4B kept (8B check), train scores approved.
  - [x] Stage A seed 0: `hard`, `soft`, `both` (val only).
  - [x] Stage A seeds 1–2: `hard`, `soft`, `both` (6 runs, ~36 units).
  - [x] Test scoring and the Stage A verdict family (seeds 0–2), latency vs. the teacher.
  - **Dropped (2026-12-18, before any test score):** Stage B. Its design stays in the spec, unexecuted. Optional arms (`soft-shuffled`, `soft-pure`, T = 2) are not run. See DECISIONS.
- [ ] **W2–3 — External eval.** Evaluate the localizer on an external benchmark with evidence boxes (candidate: "Beyond the Verdict", arXiv 2609.05535) and/or WAInjectBench.
- [ ] **W4 — Agent demo.** Open-weights browser agent on a few pages, with and without PromptShield. Attack success rate + task completion; 2-min video. Spec: docs/specs/v2-agent-harness.md
  - **Stopped for good (2026-12-20) at feasibility:** F1 and F2 (Amendment A1, one-shot) both failed the ANSWER-channel gate (75.0%, 82.1%; ≥ 95% needed). "Agent infeasible on these tasks." No injected page was run, so there is no attack-success or with/without-PromptShield result. See DECISIONS.
- [ ] **W4 — Write-up.** v2 paper (arXiv), blog/LinkedIn post.
- **Deferred.** Family-scaling study, 3 seeds (Step 5), 2b real backgrounds.
