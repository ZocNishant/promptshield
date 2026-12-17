"""Refuse a cross-arm comparison of Stage A runs whose matched recipe differs (Codex PR #63 P3).

    uv run python -m promptshield.distill.matched results/v2-distill/hard/run.json results/v2-distill/soft/run.json

Arms are compared only if everything except the image target is the same: the recipe (updates,
warmup, learning rates, loss weights, no hinge, T, mix, pretrained, max train pairs), the **effective
precision** (bf16 autocast on or off), the **cuDNN/TF32 settings in force after training set them**,
the **micro-batch** in pairs, the approved teacher digest and the pairs it keeps, the dataset, split
file and spec. Runs at the same seed must also share the update schedule. Exit 0 matched; 2 not.
"""

import json
import sys
from pathlib import Path

from promptshield.eval import cli

ARM_SPECIFIC_RECIPE = frozenset({"image_target"})
MATCHED_RECIPE = ("precision", "backend", "micro_pairs")  # must be present (recorded after training)
TEACHER_KEYS = ("file_sha256", "excluded_pairs", "train_pairs_kept")
TOP_KEYS = ("stage", "config", "dataset_fingerprint", "split_file_sha256", "spec_sha256", "scored_splits")


def matched_view(run: dict) -> dict:
    """Plain words: the part of a run record that must be equal across arms."""
    recipe = run.get("recipe")
    if not isinstance(recipe, dict) or any(k not in recipe for k in MATCHED_RECIPE):
        raise cli.InputError(f"run {run.get('arm')!r} seed {run.get('seed')!r}: its recipe does not record "
                             f"{', '.join(MATCHED_RECIPE)}; it can't be compared")
    return {"recipe": {k: v for k, v in recipe.items() if k not in ARM_SPECIFIC_RECIPE},
            "teacher": {k: run.get("teacher", {}).get(k) for k in TEACHER_KEYS},
            **{k: run.get(k) for k in TOP_KEYS}}


def _diff(a, b, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in _diff(a.get(k), b.get(k), f"{path}.{k}" if path else k)]
    return [] if a == b else [f"{path}: {a!r} vs {b!r}"]


def check_matched(runs: list[dict]) -> None:
    """Plain words: refuse unless every run matches the first (and same-seed runs share a schedule)."""
    if len(runs) < 2:
        raise cli.InputError("give at least two run records")
    first = matched_view(runs[0])
    for run in runs[1:]:
        diffs = _diff(first, matched_view(run))
        if runs[0].get("seed") == run.get("seed"):
            diffs += _diff(runs[0].get("data", {}).get("schedule_sha256"), run.get("data", {}).get("schedule_sha256"),
                           "data.schedule_sha256")
        if diffs:
            raise cli.InputError(f"arm {run.get('arm')!r} seed {run.get('seed')} does not match arm "
                                 f"{runs[0].get('arm')!r} seed {runs[0].get('seed')}: " + "; ".join(diffs))


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.distill.matched", "Check Stage A runs are comparable across arms.")
        p.add_argument("runs", type=Path, nargs="+", help="run.json files")
        args = p.parse_args(argv)
        runs = []
        for path in args.runs:
            try:
                runs.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise cli.InputError(f"{path}: unreadable: {exc}") from None
        check_matched(runs)
        print(f"matched: {len(runs)} runs share the recipe, precision, backend, micro-batch and teacher")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
