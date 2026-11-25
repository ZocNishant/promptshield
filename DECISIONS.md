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
- **Why:** _DRAFT, to be replaced by the human:_ A second model catches mistakes the authoring agent misses, and keeping reviewers to comments means each branch still has one writer. Making the human the only one who merges keeps a person accountable for everything that lands on `main`, which matters for graded coursework and a paper.
