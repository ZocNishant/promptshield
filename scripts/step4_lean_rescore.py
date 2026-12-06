"""Rewrite a lean run's scores from its stored raw logits, on CPU (Codex P1 on PR #38).

    uv run python scripts/step4_lean_rescore.py results/step-4/lean/<config> [...more folders]

Predictions written before the stable sigmoid could round strongly negative logits to a score of
exactly 0.0. For each ``predictions-{val,test_id,test_ood}.jsonl`` in the folder, every line's
``score`` is recomputed as ``eval.predictions.sigmoid(logit)`` from the line's own ``logit``; the
header, logits and slot logits keep their values. Every folder is checked before any is written; the
run is refused, with nothing written anywhere, if a header doesn't declare ``extra.logit_field`` or
any line lacks a finite logit. A folder that already has ``val_threshold.json`` or ``results.json`` is refused too: those
were computed from the old scores, so delete them first and re-run the threshold publisher and
``evaluate --threshold-rule`` afterwards. Files are replaced atomically.

Exit codes: 0 rewritten; 1 internal failure; 2 refused (nothing written).
"""

import json
import math
import os
import sys
from pathlib import Path

from promptshield.eval import cli
from promptshield.eval.dataset import EVAL_SPLITS
from promptshield.eval.predictions import LOGIT_FIELD, predictions_name, sigmoid
from promptshield.eval.val_threshold import THRESHOLD_FILE


def rescored_text(path: Path) -> str:
    lines = [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    if not lines:
        raise cli.InputError(f"{path}: empty")
    header = json.loads(lines[0])
    if header.get("kind") != "header" or (header.get("extra") or {}).get("logit_field") != LOGIT_FIELD:
        raise cli.InputError(f"{path}: header doesn't declare extra.logit_field = {LOGIT_FIELD!r}; no raw logits "
                             "to rescore from")
    out = [json.dumps(header, sort_keys=True)]
    for n, line in enumerate(lines[1:], start=2):
        row = json.loads(line)
        logit = row.get("logit")
        if isinstance(logit, bool) or not isinstance(logit, int | float) or not math.isfinite(logit):
            raise cli.InputError(f"{path}:{n}: no finite raw logit (got {logit!r}); cannot rescore")
        row["score"] = sigmoid(logit)
        out.append(json.dumps(row, sort_keys=True))
    return "\n".join(out) + "\n"


def plan_folder(folder: Path) -> dict[Path, str]:
    """Every split file's rescored text, checked; nothing is written here."""
    folder = Path(folder)
    stale = [folder / name for name in (THRESHOLD_FILE, "results.json") if (folder / name).exists()]
    if stale:
        raise cli.InputError(f"{stale[0]} was computed from the old scores; delete it, rescore, then re-publish "
                             "the threshold record and re-run evaluate")
    paths = [folder / predictions_name(split) for split in EVAL_SPLITS]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise cli.InputError(f"{missing[0]}: missing")
    return {p: rescored_text(p) for p in paths}


def write_plan(plan: dict[Path, str]) -> None:
    for p, text in plan.items():
        tmp = p.with_name(p.name + ".rescore-tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, p)


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("scripts/step4_lean_rescore.py", "Recompute scores from stored raw logits (CPU).")
        p.add_argument("folders", type=Path, nargs="+", help="lean run folders with predictions-*.jsonl")
        args = p.parse_args(argv)
        plans = [plan_folder(folder) for folder in args.folders]  # every folder checked before any write
        for plan in plans:
            write_plan(plan)
            for path in plan:
                print(f"rescored {path}")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
