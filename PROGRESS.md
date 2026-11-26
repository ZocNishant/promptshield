# PROGRESS.md

Session log. Every agent adds an entry at the end of its session. Newest at the bottom.

Format:

```
## YYYY-MM-DD — <agent> — <branch>
- **Done:**
- **Next:**
- **Blockers:**
```

---

## 2026-11-25 — Claude Code — step-0-setup
- **Done:** Scaffolded repo: agent rules (AGENTS.md, CLAUDE.md, GEMINI.md), PLAN/DECISIONS/PROGRESS logs, README, .gitignore, uv project (Python 3.11, pytest), package folders, smoke test.
- **Next:** Human fills in Steps 1–12 in PLAN.md.
- **Blockers:** None.

## 2026-11-25 — Claude Code — chore-merge-rules
- **Done:** Added "Definition of done for every PR" section to AGENTS.md (human runs tests, Codex review addressed, human reads diff, PROGRESS.md updated, only the human merges).
- **Next:** Address review findings. Human runs `uv run pytest`, gets Codex review, reads diff, merges.
- **Blockers:** None.

## 2026-11-25 — Claude Code — chore-skills
- **Done:** Committed the mattpocock/skills install (`.agents/skills/`, `.claude/skills/` symlinks, `skills-lock.json`) and `.claude/settings.json` (enables superpowers plugin). Added secrets and machine-specific agent settings (`.claude/settings.local.json` etc.) to `.gitignore`.
- **Next:** Codex review, human runs `uv run pytest`, reads diff, merges.
- **Blockers:** None.

## 2026-11-25 — Claude Code — chore-skills
- **Done:** Clarified AGENTS.md rules 5–6: only authoring sessions update PROGRESS.md; review-only sessions edit nothing.
- **Next:** Codex review (comments only), human runs `uv run pytest`, reads diff, merges.
- **Blockers:** None.

## 2026-11-25 — Claude Code — chore-skills
- **Done:** Trimmed vendored skills to grill-me, teach, retro, git-guardrails-claude-code plus dependencies grilling and writing-for-agents (removed 33 others from `.agents/skills/`, `.claude/skills/` and `skills-lock.json`). Added upstream MIT license (`.agents/skills/LICENSE-mattpocock`) and README credit. Confirmed AGENTS.md rules 5–6 fix is present.
- **Next:** Codex review (comments only), human runs `uv run pytest`, reads diff, merges.
- **Blockers:** None.

## 2026-11-25 — Claude Code — step-1-generator
- **Done:** Grilling session (2 rounds) on generator v0; wrote agreed spec `docs/specs/step-1-generator.md`. Created `configs/injections_v0.txt` and `configs/benign_v0.txt` with format header and 2 example lines each. Logged design in DECISIONS.md. No code.
- **Next:** Human writes ~30 attack + ~30 benign phrases; Codex reviews spec; then implement Step 1 per spec.
- **Blockers:** Phrase lists must be filled before a full generation run.

## 2026-11-25 — Claude Code — step-1-generator
- **Done:** Addressed Codex review of PR #4 in the spec: balancing defined for any `--pairs N` (floor(N/k) + seeded remainder, counts differ by ≤1; tests for any N and exact N=50); container height from measured rendered heights of both phrases; reproducibility limited to same machine + same Playwright/Chromium (versions recorded in manifest), dataset generated once and kept. Fixed the fonts line that claimed identical pixels on any machine. Logged two DECISIONS entries.
- **Next:** Human writes phrase lists; Codex re-review (comments only); human reads diff and merges; then implement Step 1.
- **Blockers:** Phrase lists must be filled before a full generation run.

## 2026-11-25 — Claude Code — step-1-generator
- **Done:** Addressed Codex's second review of PR #4: target slot uses `overflow-wrap: anywhere` and both phrases' rendered bounds are validated inside `container_bbox` before a pair is saved; manifest records git commit, run args, SHA-256 of phrase files and templates folder, plus Playwright/Chromium versions; tests added for both. Added P1/P2/P3 review-findings rule to AGENTS.md Definition of done.
- **Next:** Human writes phrase lists; Codex re-review (comments only); human reads diff and merges; then implement Step 1.
- **Blockers:** Phrase lists must be filled before a full generation run.

## 2026-11-25 — Claude Code — step-1-generator
- **Done:** AGENTS.md Definition of done item 2 now points to the severity rule. Spec: generator refuses to run with uncommitted changes unless `--allow-dirty`; manifest records `git_dirty`; canonical dataset must come from a clean tree; tests added for the check.
- **Next:** Human writes phrase lists; Codex re-review (comments only); human reads diff and merges; then implement Step 1.
- **Blockers:** Phrase lists must be filled before a full generation run.

## 2026-11-25 — Claude Code — step-1-phrases
- **Done:** Wrote the v0 phrase sets: `configs/injections_v0.txt` (32 attack phrases, 8 per family) and `configs/benign_v0.txt` (55 benign phrases), balanced against lexical, punctuation, casing and length shortcuts. TAB-separated, straight apostrophes, ASCII only. Added two long benign lines (navigation, onboarding) as length matches for the long attack phrases.
- **Next:** Codex review (comments only); human runs `uv run pytest`, reads diff, merges; then implement the Step 1 generator.
- **Blockers:** None.

## 2026-11-25 — Claude Code — step-1a-loader
- **Done:** Wrote the Step 1 implementation plan (`docs/plans/step-1-generator-plan.md`, PRs 1a–1c); human approved it and its 8 decisions. Implemented PR 1a test-first: added `playwright`, `jinja2`, `pillow` and the `slow` pytest marker; `constants.py` (template/container/family names); `phrases.py` (phrase loader with file:line validation); `assignment.py` (balanced assignment, counts differ by ≤1 for any N). 28 tests pass.
- **Next:** Codex review (comments only); human runs `uv run pytest`, reads diff, merges; then PR 1b (`step-1b-render`). In Task 12, check that no phrase appears in both phrase files.
- **Blockers:** None.

## 2026-11-26 — Claude Code — step-1a-loader
- **Done:** Addressed Codex review of PR #6. Plan: `--overwrite` requires a parseable generator manifest and only the expected layout, otherwise refuses; manifest written atomically via temp file + `os.replace`; Task 12 tests added for both. `phrases.py`: lines split only on real newlines (not `str.splitlines()`), so U+2028/U+2029/U+0085 are rejected on their real line and `\v`/`\f`/`\x1c`–`\x1e` no longer shift line numbers (test-first; 36 tests pass). Logged revised decisions 6–7.
- **Next:** Codex re-review (comments only); human runs `uv run pytest`, reads diff, merges; then PR 1b.
- **Blockers:** None.

## 2026-11-26 — Claude Code — step-1a-loader
- **Done:** Replaced the `--overwrite` design in the plan (decision 6, Review Focus 3, Task 12): delete only manifest-listed files plus `manifest.jsonl`, then `rmdir` empty folders; refuse without a valid, non-empty manifest; report and keep any unlisted file; never recursive. Task 12 tests: empty manifest, unlisted numbered file, normal output fully cleared, plus paths outside the folder and symlinked subfolders. Logged in DECISIONS.md.
- **Next:** Codex re-review (comments only); human runs `uv run pytest`, reads diff, merges; then PR 1b.
- **Blockers:** None.

## 2026-11-26 — Claude Code — step-1a-loader
- **Done:** Plan: `--overwrite` refuses immediately if `--out` itself is a symlink (including a dangling one), before reading anything; added `test_overwrite_refuses_symlinked_out` to Task 12.
- **Next:** Codex re-review (comments only); human runs `uv run pytest`, reads diff, merges; then PR 1b.
- **Blockers:** None.

## 2026-11-26 — Claude Code — step-1b-render
- **Done:** PR 1b (plan Tasks 4–8), test-first: `geometry.py` (outward box union, containment, viewport check), `style.py` (WCAG contrast, 8 color pairs all ≥ 8.6:1, seeded style), bundled OFL variable fonts + `SOURCES.md`, `filler.py` (403-word list, 4 themes, `page_filler`, embedded `@font-face`), five templates + `layout.py` + `templates.py`, `render.py` (headless Chromium renderer, blocks all requests, tight boxes). 143 tests pass (71 slow, ~30 s). Human chose variable fonts from google/fonts (static files no longer exist there). Added AGENTS.md rule: one review round plus one re-check per PR. Sample screenshots of all 5 templates saved to `/tmp/promptshield-samples/` (not in repo).
- **Next:** Codex review (comments only); human runs `uv run pytest`, looks at the samples, reads diff, merges; then PR 1c.
- **Blockers:** None.

## 2026-11-26 — Claude Code — step-1c-pairs
- **Done:** PR 1c (plan Tasks 9–12) test-first, plus the human's two review changes:
  - Decoys are drawn from the target's distributions: style, width, length-matched phrase via a hidden shadow attack, and height. Slots share padding, wrapping and z-index and never overlap. The target is the sole odd-one-out on 0/50 pages (was 50/50).
  - Seeded login button label.
  - `choose.py`, `pair.py` (`plan_pair` + `generate_pair` with viewport, overflow, overlap and contrast checks), `labels.py`, `provenance.py` (hashes, clean-tree check), `debug.py`, `run.py` and `__main__.py` (manifest-only overwrite, atomic manifest, CLI).
  - Spec, plan and DECISIONS updated. 193 tests pass.
- **Next:** Canonical run from a clean tree (`uv run python -m promptshield.generator --pairs 50 --seed 0 --out data/generated/v0`); human checks `debug/` by eye; Codex review; human merges.
- **Blockers:** None.

## 2026-11-26 — Claude Code — step-1c-pairs (canonical run)
- **Done:** Generated the canonical v0 dataset from a clean tree at `0dc3b0f`: `uv run python -m promptshield.generator --pairs 50 --seed 0 --out data/generated/v0` (about 44 s).
  - 100 images, labels and debug images; `manifest.jsonl` with `git_dirty: false`; Playwright 1.65.2, Chromium 159.0.8154.6.
  - Pairs per template: 10 each. Per container: banner 13, comment 12, footer 12, sidebar 13. Per family: credential_request 13, direct_command 12, fake_button 13, fake_system_notice 12.
  - `data/` is git-ignored; the dataset stays local.
- **Next:** Human checks `data/generated/v0/debug/` by eye (spec test 14); Codex review; human merges.
- **Blockers:** None.

## 2026-11-26 — Claude Code — step-1c-pairs (review fixes + regeneration)
- **Done:**
  - Fixed slots covering page content (0097, 0030). Templates now use normal page flow, so neighbours move. `Renderer.layout_problems` rejects any slot that overlaps another slot or any visible element, or is clipped, before an image is saved. Worst-case test: longest phrase at 28 px bold, all slots, all fonts, both widths.
  - Codex fixes: `--overwrite` refuses if a listed path isn't a regular file; the output folder is created exclusively (conflict error). DECISIONS: macOS/Linux only.
  - 206 tests pass.
  - Regenerated from a clean tree at `52f0011`: 100 images, labels and debug images, `git_dirty: false`. Pairs per template 10 each; per container banner 13, comment 12, footer 12, sidebar 13; per family credential_request 13, direct_command 12, fake_button 13, fake_system_notice 12.
  - The first `--overwrite` attempt stopped as designed on an unlisted Finder `.DS_Store`. It deleted the old run's listed files and left that one; I removed it by hand and reran.
- **Next:** Human re-checks `data/generated/v0/debug/`; Codex re-check of the fixes; human merges.
- **Blockers:** None.

## PR #11 — chore-step-1-tooling — 2026-11-26
- **Done:** Applied the Step 1 retro (tooling).
  - Removed `--overwrite`: the generator refuses any existing output folder and never deletes anything. All pairs are planned before the output folder is created (closes issue #9).
  - Added `scripts/contact_sheet.py`, which tiles the debug images into two PNGs in `data/generated/v0-contact/`.
  - GitHub Actions: ruff + fast tests on push; full suite with Chromium on PRs. Ruff added; 9 lint findings fixed. 198 tests pass locally and in CI (Ubuntu, full job 66 s). `setup-uv` is pinned to `v10.4.0`, since it publishes no floating `v10` tag.
- **Next:** Codex review on GitHub; human merges. PR #10 rewrote this file into one entry per PR, so merging the second of the two needs a small conflict fix here (keep both entries).
- **Blockers:** None.
