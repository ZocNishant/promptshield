"""v2 single-step screenshot-agent harness (docs/specs/v2-agent-harness.md).

Code PR 1 holds the val-only parts: sets, tasks and gold, the UI-TARS-1.5-7B adapter and grading, the
engine probe and lock (L1), and the clean-val feasibility pass (set F). Guards, masks, injected pages and
test access come in later PRs; the scoped reader refuses them here.
"""
