# PromptShield

PromptShield detects, localizes and masks **visual prompt-injection text** in screenshots that web agents see: text planted on a page to hijack an AI agent. It's a PyTorch project for CSC 761 (final project) and a planned paper.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync          # creates .venv with Python 3.11 and installs deps
uv run pytest    # runs the tests
```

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
