# ROADMAP.md

Every agent reads this file first. It says what we are building, where we are now, and what comes next.
History (v1 course project, v2 release) stays in [PLAN.md](PLAN.md) and is frozen.

## Goal

An open-source guard that people actually use.

- **Who it's for:** developers of agents that see the screen as pixels (computer-use and browser agents).
- **What it does:** `guard(screenshot)` returns a verdict (injected or not), boxes around injected text, and a masked screenshot.
- **What "works" means:** it holds up on attack types it has never seen, on real pages, with few false alarms, fast enough to run on every step. Exact speed and false-alarm targets are set in Phase 1.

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

## Now

**Phase 1 — Landscape.** Draft: [docs/landscape.md](docs/landscape.md). Next: the human chooses benchmarks and competitors, and the speed and false-alarm targets are written here.

## How we work

- **Team:** Claude Code builds. Codex reviews on GitHub (comment-only). The human decides, runs tests, merges. A separate Claude chat plans and checks results by reading the repo.
- **Every task:** GitHub issue → branch → PR (links the issue) → Codex review on the PR → human runs `uv run pytest` → human merges.
- **One issue = one task = one PR.** If a task grows, split it into new issues.
- **Shared context lives in the repo:** this file, AGENTS.md, DECISIONS.md, issues and PRs. Never only in a chat.
- **Versions:** releases are tagged `v0.1.0`, `v0.2.0`, … with a CHANGELOG entry.
- **Data:** every dataset has a recorded source and licence. No new synthetic training data unless a phase check says it's needed.
