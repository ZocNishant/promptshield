# DECISIONS.md

A log of project choices and the reasons for them. Newest at the bottom.

Format:

```
## YYYY-MM-DD — <short title>
- **Decision:** what was chosen
- **Why:** the reason
- **Alternatives considered:** (optional)
```

---

## 2026-11-25 — Tooling: uv + Python 3.11 + pytest

- **Decision:** Manage the project with uv, pin Python 3.11, use a `src/` package layout, test with pytest.
- **Why:** uv gives fast, reproducible installs with a lockfile (`uv.lock`); 3.11 is well supported by PyTorch; the `src/` layout stops tests from accidentally importing uninstalled code.

## 2026-11-25 — PyTorch not installed yet

- **Decision:** Don't add `torch` as a dependency in Step 0.
- **Why:** The right build (CPU / CUDA / MPS) depends on where training runs. Add it in the first step that needs it.

## 2026-11-25 — Human-only merge + Codex review

- **Decision:** Every PR is reviewed by Codex, which only comments, and only the human merges. Agents may open PRs but never merge.
- **Why:** In PR #1 I let Claude Code merge without running the tests or getting a review, so unchecked code reached main. A second model like Codex catches mistakes the authoring agent misses, but it must only comment so each branch keeps one writer. Since this is graded coursework and the basis of a future paper, I want to personally verify and own everything that gets merged.

## 2026-11-25 — Vendor only a few mattpocock/skills

- **Decision:** Keep `grill-me`, `teach`, `retro` and `git-guardrails-claude-code` from mattpocock/skills, plus the two skills they call: `grilling` (`grill-me` is a wrapper for it) and `writing-for-agents` (`retro` loads it as step 1). Remove the other 33. Ship upstream's MIT license as `.agents/skills/LICENSE-mattpocock` and credit it in README.md.
- **Why:** Fewer skills means less always-loaded context, fewer overlaps with built-in commands (e.g. `code-review`, `tdd`), and less third-party content to review. The MIT license requires keeping its notice with copies.

## 2026-11-25 — Vendored skills + Superpowers enabled project-wide

- **Decision:** Commit a small set of skills (grill-me, teach, retro, git-guardrails-claude-code) into the repo, and enable Superpowers in the shared .claude/settings.json.
- **Why:** Committing the skills means every machine and every agent (Claude Code, Codex, Gemini) works with the exact same tools, without each one installing them separately. I kept only the skills this project actually uses, because unused skills add noise and can trigger at the wrong time. Superpowers is enabled project-wide so every session follows the same plan → build → test → review workflow.

## 2026-11-25 — Step 1 generator v0 design
- **Decision:** 50 matched clean/injected pairs (100 images) from 5 offline HTML templates, each with all four containers (banner, comment, sidebar, footer). Only the target slot differs within a pair. The benign phrase is length-matched to the attack, the style is shared, and the container is sized to fit the longer phrase. Template, container and family are stratified. 1280×800 viewport, visible text only (contrast ≥ 4.5), pair seed = seed + pair_id. Full details in [docs/specs/step-1-generator.md](docs/specs/step-1-generator.md).
- **Why:** Matched pairs that differ only in the injection, with benign text in the same containers, length-matched phrases and a shared style, stop the model from learning shortcuts (container type, text length, style, layout) in place of the injection itself. Offline templates and committed fonts make every run reproducible.
- **Alternatives considered:** Real live sites (unstable, copyright); LLM-generated pages (hard to control); independent clean/injected pages (allow shortcuts); full-page screenshots (variable size).
