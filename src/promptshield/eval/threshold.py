"""Publish or verify a ``val_clean_fpr<=0.05`` threshold record: ``python -m promptshield.eval.threshold``.

    uv run python -m promptshield.eval.threshold publish --threshold-rule 'val_clean_fpr<=0.05' \\
        --dataset data/generated/v1 --arm results/step-4/resnet50_aux
    uv run python -m promptshield.eval.threshold verify --threshold-rule 'val_clean_fpr<=0.05' \\
        --dataset data/generated/v1 --predictions results/step-4/oracle_surface_v1aux

``publish`` reads only ``predictions-val.jsonl`` and writes ``val_threshold.json`` no-clobber (an
existing record is verified instead). ``verify`` recomputes the complete record and refuses any
difference. Exit codes: 0 done; 1 internal failure; 2 refused (nothing written); 130 Ctrl-C.
"""

import sys
from pathlib import Path

from . import cli
from .dataset import SPLIT_FILE, load_eval_dataset
from .predictions import REPO
from .threshold_rule import check_rule, publish_arm, publish_folder, verify_arm, verify_folder


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.eval.threshold", "Publish or verify a val threshold record.")
        p.add_argument("action", choices=("publish", "verify"))
        p.add_argument("--threshold-rule", required=True)
        p.add_argument("--dataset", type=Path, required=True)
        where = p.add_mutually_exclusive_group(required=True)
        where.add_argument("--predictions", type=Path, help="a single model folder with predictions-val.jsonl")
        where.add_argument("--arm", type=Path, help="an arm folder of seed-N/ folders (plus ensemble/)")
        p.add_argument("--record", type=Path, help="record path (single model only; default FOLDER/val_threshold.json)")
        p.add_argument("--model-id", help="model id for the record (single model only; default: the val header's)")
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        check_rule(args.threshold_rule)
        if args.arm and (args.record or args.model_id):
            raise cli.InputError("--record and --model-id apply to a single model, not to --arm")
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
        if args.arm:
            (publish_arm if args.action == "publish" else verify_arm)(args.arm, dataset)
        elif args.action == "publish":
            _, written = publish_folder(args.predictions, dataset, args.model_id, args.record)
            print("published" if written else "already there: verified")
        else:
            verify_folder(args.predictions, dataset, args.model_id, args.record)
        print(f"{args.action}: ok")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
