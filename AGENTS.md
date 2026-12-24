# AGENTS.md

Rules for every AI agent (Claude, Gemini, Codex, Copilot, etc.) working in this repo.

## Rules

1. **One writer per branch.** Only one agent edits a given branch at a time. If another agent is working on a branch, do not commit to it — make your own branch.
2. **Follow [ROADMAP.md](ROADMAP.md)** (current phase under 'Now'). [PLAN.md](PLAN.md) is history. Do not start a later phase or add work that isn't in ROADMAP.md without asking the human first.
3. **Never modify data splits.** Train/validation/test splits are fixed once created. Do not regenerate, reshuffle, re-seed, move, or edit them. If a split looks wrong, stop and tell the human.
4. **Log choices in DECISIONS.md.** Any non-obvious choice (model, hyperparameter, library, threshold, data format, metric) gets a dated entry in [DECISIONS.md](DECISIONS.md) with what was chosen and why.
5. **Authoring sessions end by updating PROGRESS.md.** If your session changed files on a branch, update [PROGRESS.md](PROGRESS.md) before you stop: what was done, what's left, and anything blocking. Keep **one entry per PR**: update that PR's entry rather than adding another. A PROGRESS.md update may be its own commit in the PR.
6. **Roles, not names.** For each PR one agent builds and a different agent reviews. Codex or Claude Code can take either role, never both on the same PR.
   - **The reviewer is comment-only.** It posts one GitHub review per round with `gh pr review <n> --comment`, names the commit it reviewed, and tags each finding P1, P2 or P3. It never edits files (including PROGRESS.md) and never commits.
   - **Codex as builder** edits files and runs tests; the human runs the git commands (Codex's sandbox keeps `.git` read-only).
7. **The PR's reviewer is its only independent reviewer.** Agents do not start extra reviewer subagents. **The advisor** is the separate Claude chat that plans and checks; it reads the repo and never edits it.
8. **Sync before editing.** Run `git pull --ff-only` before editing an existing branch; the human may have pushed to it.
9. **Historical plans are frozen; ROADMAP.md is living.** PLAN.md and merged specs are frozen; later changes go to the spec and DECISIONS.md. ROADMAP.md is living: phase changes ('Now') and targets are updated there by PR.
10. **New specs start from [docs/specs/TEMPLATE.md](docs/specs/TEMPLATE.md).** Fill every required heading.
11. **No "cosmetic" visual flaws.** In rendering or dataset PRs, any visual flaw seen in a sample (overlap, clipping, covered text, odd spacing) is a finding to report and fix, never "cosmetic", unless the human says so.
12. **Every task starts as a GitHub issue.** One issue = one branch = one PR; the PR says "Closes #N".
13. **Reviews feed the Lessons.** When a review reveals a repeatable mistake, the PR that fixes it adds one line to [Lessons](#lessons).

## Definition of done for every PR

A PR is done only when all of these are true:

1. CI is green on the exact head: before merging, the human checks that `gh pr checks N` shows every check as `pass` (or `skipping`, for a job that belongs to the other trigger). The human runs `uv run pytest` locally only if CI is down.
2. An agent that did not build the PR has reviewed it (rule 6); findings are handled per the severity rule (P1/P2 fixed, P3 at the human's discretion).
3. The human has read the diff. If commits followed the baseline, the diff read is noted in a PR comment (below).
4. PROGRESS.md is updated.
5. Only the human merges. Agents may open PRs but never merge.

Review findings: P1 and P2 must be fixed before merge; P3 is optional at the human's discretion.

One review round per PR. What happens next depends on the **latest** review or re-check:

- **It had a P1:** the reviewer re-checks the fixes.
- **It had no P1 (clean):** the commit it names is the **baseline**, and no further re-check is required. If commits follow the baseline (fixes, a rebase, a conflict resolution), the human or the advisor reads the diff from the baseline to the head and notes it in a PR comment (baseline → head, who read it). A clean re-check replaces the earlier review as the baseline.

After that the human merges; later findings go to a follow-up issue if they matter.

## Project basics

- Python 3.11, managed with [uv](https://docs.astral.sh/uv/). Install: the full group sync in [Lessons](#lessons) 1. Run tests: `uv run pytest`, or `uv run pytest -n auto` to use every core.
- **Lint before pushing: run exactly `uv run ruff check`**, with no paths and no other flags. That is the command CI runs, with the same pinned ruff (the `dev` group in `uv.lock`) and the same file set, notebooks (`.ipynb`) included. Linting only some folders misses files that CI checks.
- Code lives in `src/promptshield/`. Tests live in `tests/`.
- Branches are named `issue-N-<short-name>`, where N is the task's GitHub issue number.
- `data/` and `checkpoints/` are git-ignored. Never commit datasets or model weights.

## Lessons

Repeatable mistakes found in review, one line each (rule 13). Read them before starting work.

1. **Sync every group:** `uv sync --group dev --group ml --group demo --group ocr --group hf --group api`. Plain `uv sync` removes the groups and breaks the tests. (`agent` conflicts with `ml`; sync it on its own, on Colab.)
2. **One agent per working folder:** a second agent works in its own git worktree. Existing branch: `git worktree add ../promptshield-issue-N issue-N-<name>`. New issue: `git worktree add -b issue-N-<name> ../promptshield-issue-N main`.
3. **Merge the commit that was reviewed:** before merging, check that the PR's latest commit (`gh pr view N --json headRefOid`) is the baseline (the commit named in the latest review or re-check, which had no P1), or the head of a diff read from the baseline that is noted in a PR comment. After another push, the diff is read again from the baseline to the new head. From the CLI, merge with `gh pr merge N --squash --match-head-commit $(git rev-parse <sha>)`: the flag needs the full SHA.
4. **Claim only what was measured:** state a direction or a cause only with evidence for it; otherwise write "unknown".
5. **Long runs wrap each item in an error boundary:** an item that fails is recorded and the run goes on. Persistence and integrity failures (a record write, an assignment conflict, a hash mismatch) stop the run. A bug fix during a long capture means a restart.
6. **Enforce what the output claims:** a property that a manifest or spec states ("network blocked", "attack visible") is enforced by code that fails the item, with a test, not only recorded or assumed.
7. Truncate text by characters, never bytes; a record that cannot be encoded is a per-item failure, a failed disk write stops the run.
8. **Check what the run uses:** the runner accepts only the checkout its code was imported from, with a clean `git status` and no `assume-unchanged` or `skip-worktree` flag; the guard and the run share one read of the committed thresholds and adapter config; every input is checked before the first output is written. Source files are not hashed, so do not claim more than that.
9. **Blinding covers everything the blinded person can open or read:** every file in the folder they get (contents and metadata, not only names), and every error message, not only the normal output. Test both.
10. **A local pass is not a CI pass:** check `gh pr checks N` on the head before calling it done. Tests must not depend on bytes that an encoder produces (a PNG compresses differently on macOS and Linux).
11. **Measure and check the path the run takes:** time the exact function and settings that the real run uses, and label anything scaled up from it as a projection. A rule for a result is checked live, on resume and when it is read back.
