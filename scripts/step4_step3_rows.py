"""Recompute the 7 Step 3 rows under the Step 4 threshold rule (PR 4d; spec "Threshold rule").

    uv run python scripts/step4_step3_rows.py --dataset data/generated/v1

For each Step 3 model, in ``results/step-4/step3-rows/<model>/``:

1. ``val_threshold.json``: the ``val_clean_fpr<=0.05`` record, published from the committed Step 3
   ``predictions-val.jsonl`` only (the publisher never opens a test file);
2. ``results.md`` and ``results.json``: ``evaluate``'s Step 4 statistics on the committed Step 3
   predictions, with that record, labelled "threshold rule chosen post hoc for baselines" (the rule
   was chosen after Step 3 test results were seen).

Nothing under ``results/step-3/`` is written. Every output folder must not exist yet (no clobber);
the check runs for all models before anything is written. Exit codes: 0 written; 1 internal
failure; 2 refused (nothing written).
"""

import sys
from pathlib import Path

from promptshield.eval import cli
from promptshield.eval.dataset import SPLIT_FILE, load_eval_dataset
from promptshield.eval.evaluate import write_step4_results
from promptshield.eval.predictions import REPO
from promptshield.eval.publish import exclusive_lock
from promptshield.eval.threshold_rule import publish_folder
from promptshield.eval.val_threshold import THRESHOLD_FILE

MODELS = ("oracle_surface", "ocr_surface", "keyword_rules", "prompt_guard_2", "distilbert", "qwen3_vl_4b",
          "gpt_6_luna_judge")


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("scripts/step4_step3_rows.py", "Step 3 rows under val_clean_fpr<=0.05 (post hoc).")
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--step3-root", type=Path, default=REPO / "results" / "step-3")
        p.add_argument("--out-root", type=Path, default=REPO / "results" / "step-4" / "step3-rows")
        p.add_argument("--models", default=",".join(MODELS), help="comma-separated (default: the 7 Step 3 models)")
        p.add_argument("--resamples", type=cli.resamples_arg, default=2000)
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        models = [m.strip() for m in args.models.split(",")]
        if not all(models) or len(set(models)) != len(models):
            raise cli.InputError(f"--models must be distinct, comma-separated ids, got {args.models!r}")
        for model in models:
            if not (args.step3_root / model).is_dir():
                raise cli.InputError(f"{args.step3_root / model}: no such Step 3 model folder")
            out = args.out_root / model
            if out.exists() or out.is_symlink():
                raise cli.InputError(f"{out} already exists; outputs are never overwritten (delete it to re-run)")
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
        for model in models:
            out = args.out_root / model
            out.mkdir(parents=True)
            with exclusive_lock(out):
                publish_folder(args.step3_root / model, dataset, record_path=out / THRESHOLD_FILE)
                write_step4_results(dataset, args.step3_root / model, out, args.resamples, threshold_dir=out,
                                    post_hoc=True)
            print(f"wrote {out}")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
