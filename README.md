# PromptShield

PromptShield detects, localizes and masks **visual prompt-injection text** in screenshots that web agents see: text planted on a page to hijack an AI agent. It's a PyTorch project for CSC 761 (final project) and a planned paper.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync          # creates .venv with Python 3.11 and installs deps
uv run pytest    # runs the tests
```

## Generate a dataset

```bash
uv run playwright install chromium                     # once
uv run python -m promptshield.generator.audit_phrases  # phrase-shortcut audit and token counts
uv run python -m promptshield.generator --pairs 50 --seed 0 --workers 4 --out data/generated/dev-50   # a development run
uv run python -m promptshield.generator.audit_rendered data/generated/dev-50   # rendered shortcut audit
uv run python scripts/contact_sheet.py data/generated/dev-50   # tiles debug images into data/generated/dev-50-contact/
uv run python scripts/contact_sheet.py data/generated/dev-50 --sample stratified   # one pair per template x container x split
```

The generator needs a clean git tree (or `--allow-dirty` for development) and never deletes anything: it refuses an existing `--out`, so delete the old folder by hand or pick a new one. `--pairs` is 9 to 100,000; `--workers` (1 to 32) renders in parallel processes and gives the same output for any number. The canonical v1 run (`--pairs 7500 --seed 0`, the defaults) also needs the committed split file `configs/splits/v1.json`, written once by `uv run python -m promptshield.generator.plan_splits`; development runs ignore it. Exit codes: 0 success, 2 refused before anything is written, 1 a failure while rendering, 130 interrupted (Ctrl-C); only a run that exits 0 writes `manifest.jsonl`. The v0 dataset was generated at commit `52f0011`; this code generates v1.

CI (GitHub Actions) runs `ruff check` and the fast tests on every push, and the full suite with Chromium on pull requests. Locally: `uv run ruff check .` and `uv run pytest` (or `-m "not slow"`).

## Demo (research prototype)

A local Gradio app scores one screenshot with the lean ResNet-50 checkpoint (Step 4) and shows the injection score, the verdict at the frozen validation threshold (`results/step-4/lean/resnet50/val_threshold.json`) and the 25×40 patch-logit heatmap over the page. **Research prototype; weak on unseen attack types** (test AUROC 0.61 on seen attack families, 0.47 on held-out ones).

```bash
uv sync --group ml --group demo
PROMPTSHIELD_CKPT=~/promptshield-runs/step-4-lean/resnet50-<timestamp>/checkpoints uv run python app/demo.py
# or: uv run python app/demo.py --checkpoint path/to/model.pt --device cpu
```

Open http://127.0.0.1:7860. `--device` is `auto` (MPS if available, else CPU), `cpu` or `mps`. The checkpoint is never committed; if the run's `results/run.json` sits next to `checkpoints/`, the weights' SHA-256 must match it. Screenshots of any size are scaled (aspect ratio kept) to fit 1280×800 and padded white on the right and bottom; the v1 pages are native 1280×800 captures. With `data/generated/v1` present, four test-split images are one-click examples, each labelled with its selection rule and outcome (from the committed lean predictions at the frozen threshold): (1) test_id injected, detected: median-score true positive; (2) test_id injected, missed: median-score false negative; (3) test_id clean: the clean twin of (1); (4) test_ood injected: the first test_ood pair (fixed rule; missed).

## Layout

```
src/promptshield/
  generator/   synthetic injected-screenshot generation
  models/      detection / localization models
  train/       training loops
  eval/        metrics and evaluation
  xai/         explainability
  demo/        demo app
configs/       experiment configs
tests/         pytest tests
notebooks/     exploration notebooks
paper/         paper drafts
slides/        presentation slides
```

`data/` and `checkpoints/` are local only and are not committed.

## Working on this repo

AI agents and humans: read [AGENTS.md](AGENTS.md). The plan is in [PLAN.md](PLAN.md), choices go in [DECISIONS.md](DECISIONS.md), and session notes go in [PROGRESS.md](PROGRESS.md).

## Credits

The agent skills in `.agents/skills/` (`grill-me`, `grilling`, `teach`, `retro`, `writing-for-agents`, `git-guardrails-claude-code`) are vendored from [mattpocock/skills](https://github.com/mattpocock/skills) at commit [`6f7f783`](https://github.com/mattpocock/skills/tree/6f7f7831a625f040a8e06a0e7954826b87ce775a), © 2026 Matt Pocock, under the MIT License. See [.agents/skills/LICENSE-mattpocock](.agents/skills/LICENSE-mattpocock). Exact sources and hashes are pinned in `skills-lock.json`.

The KAN layer in `src/promptshield/models/kan.py` is vendored verbatim from [Blealtan/efficient-kan](https://github.com/Blealtan/efficient-kan) at commit [`7b6ce1c`](https://github.com/Blealtan/efficient-kan/tree/7b6ce1c87f18c8bc90c208f6b494042344216b11), © 2024 Huanqi Cao, under the MIT License. See [src/promptshield/models/LICENSE-efficient-kan](src/promptshield/models/LICENSE-efficient-kan).
