# PLAN.md

The project plan. Each step gets its own branch (`step-N-<short-name>`) and PR.
Details for each step to be filled in.

## Steps

- [x] **Step 0 — Repo setup.** Repo, agent rules, skills, PR workflow.
- [x] **Step 1 — Screenshot generator v0.** 50 matched clean/injected pairs (100 images) with labels. Spec: docs/specs/step-1-generator.md
- [ ] **Step 2 — Generator v1 + splits.** ~15k images, more styles, real page backgrounds, fixed train/val/test splits by pair. Spec: docs/specs/step-2-generator-v1.md
  - [x] **2a — Synthetic v1 + v1 phrases + splits + folds.** 7,500 pairs, 6 families (2 held out for test_ood), phrase-disjoint splits, leave-one-family-out folds. Course-critical path: Step 3 starts when 2a is done.
  - [ ] **2b — Real Mind2Web backgrounds.** Deferred: built **after Steps 3–9** (course deliverables) unless the human says otherwise. Method (MHTML snapshots vs. screenshot panels) chosen by a feasibility spike.
- [x] **Step 3 — Baselines.** OCR + rules, OCR + text classifier, small VLM judge.
- [ ] **Step 4 — Training pipeline.** PyTorch dataset with tiling, two-head model (image + patch), ResNet-50 end to end.
- [ ] **Step 5 — Backbone comparison.** ViT-S/16, MambaVision-T, KAN head ablation, 3 seeds.
- [ ] **Step 6 — Generalization.** Leave-one-family-out, WAInjectBench, VPI-Bench.
- [ ] **Step 7 — XAI + robustness.** Grad-CAM/attention vs. true boxes, PGD and adaptive attacks.
- [ ] **Step 8 — Sanitizer + demo.** Mask flagged regions; Gradio app.
- [ ] **Step 9 — Paper.** IEEE format, Overleaf.
- [ ] **Step 10 — Slides + video.** 10–12 slides, 10–12 min recording.
- [ ] **Step 11 — Reproducibility check.** Fresh run reproduces every number.
- [ ] **Stretch — Agent-in-the-loop.** Shield in front of a browser agent on a mock site.
