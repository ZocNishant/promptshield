# AGENTS.md

Rules for every AI agent (Claude, Gemini, Codex, Copilot, etc.) working in this repo.

## Rules

1. **One writer per branch.** Only one agent edits a given branch at a time. If another agent is working on a branch, do not commit to it — make your own branch.
2. **Follow PLAN.md.** Work on the current step in [PLAN.md](PLAN.md). Do not start a later step or add work that isn't in the plan without asking the human first.
3. **Never modify data splits.** Train/validation/test splits are fixed once created. Do not regenerate, reshuffle, re-seed, move, or edit them. If a split looks wrong, stop and tell the human.
4. **Log choices in DECISIONS.md.** Any non-obvious choice (model, hyperparameter, library, threshold, data format, metric) gets a dated entry in [DECISIONS.md](DECISIONS.md) with what was chosen and why.
5. **Authoring sessions end by updating PROGRESS.md.** If your session changed files on a branch, add a dated entry to [PROGRESS.md](PROGRESS.md) before you stop: what you did, what's left, and anything blocking.
6. **Review-only sessions edit nothing.** A reviewing agent (Codex) leaves its findings as comments on the PR. It does not edit any file, including PROGRESS.md, and does not commit.

## Definition of done for every PR

A PR is done only when all of these are true:

1. `uv run pytest` passes, run by the human in their own terminal.
2. Codex has reviewed the PR; findings are handled per the severity rule (P1/P2 fixed, P3 at the human's discretion).
3. The human has read the diff.
4. PROGRESS.md is updated.
5. Only the human merges. Agents may open PRs but never merge.

Review findings: P1 and P2 must be fixed before merge; P3 is optional at the human's discretion.

One review round per PR plus one re-check of the fixes. After that the human merges; later findings go to a follow-up issue if they matter.

## Project basics

- Python 3.11, managed with [uv](https://docs.astral.sh/uv/). Install: `uv sync`. Run tests: `uv run pytest`.
- Code lives in `src/promptshield/`. Tests live in `tests/`.
- Branches are named `step-N-<name>` for plan steps (matching PLAN.md) and `chore-<name>` for setup or maintenance work.
- `data/` and `checkpoints/` are git-ignored. Never commit datasets or model weights.
