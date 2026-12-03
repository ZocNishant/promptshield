"""Row 1, Oracle surface: ``python -m promptshield.baselines.oracle_surface``.

    uv run python -m promptshield.baselines.oracle_surface --dataset data/generated/v1 \\
        --out results/step-3/oracle_surface/

Reads the **true** text of each image's target slot (the attack phrase on an injected image, the
benign phrase on a clean one), so it knows where to look and has perfect OCR: a diagnostic upper
bound for surface form, labelled "oracle text". Trained on train images, scored on val, then
(after the freeze preflight) on test_id and test_ood.

Exit codes: 0 written; 1 internal failure; 2 bad inputs or refused preflight; 130 Ctrl-C.
"""

import sys
from pathlib import Path

from promptshield.eval import cli
from promptshield.eval.dataset import SPLIT_FILE, EvalDataset, EvalImage, load_eval_dataset
from promptshield.eval.predictions import REPO
from promptshield.generator.provenance import file_sha256
from promptshield.generator.surface import FEATURE_NAMES, load_verbs

from .runner import score_splits
from .surface import fit_surface_lr

MODEL_ID = "oracle_surface"
VERBS_FILE = "configs/imperative_verbs.txt"


def target_text(dataset: EvalDataset, image: EvalImage) -> str:
    """Plain words: what the target slot really says: the attack phrase if injected, else the benign one."""
    return dataset.phrase_text(image.attack_phrase_id if image.has_injection else image.benign_phrase_id)


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.baselines.oracle_surface", "Oracle surface baseline (oracle text).")
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True, help="folder for predictions-<split>.jsonl")
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        if args.out.exists() and not args.out.is_dir():
            raise cli.InputError(f"--out {args.out} is a file, not a folder")
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
        verbs_path = args.repo / VERBS_FILE
        verbs = load_verbs(verbs_path)
        train = dataset.split("train")
        model = fit_surface_lr([target_text(dataset, i) for i in train], [int(i.has_injection) for i in train],
                               [i.attack_cluster_id for i in train], verbs)
        frozen = {"C": model.C, "coef_sha256": model.sha256(), "verbs_sha256": file_sha256(verbs_path)}
        extra = {"input": "oracle text", "features": list(FEATURE_NAMES),
                 "cv_mean_auroc": {str(c): v for c, v in model.cv_auroc.items()}, "n_train_images": len(train)}

        def score_split(split: str) -> list[dict]:
            images = dataset.split(split)
            scores = model.score([target_text(dataset, i) for i in images])
            return [{"index": i.index, "score": float(s)} for i, s in zip(images, scores)]

        score_splits(dataset, args.out, MODEL_ID, frozen, extra, score_split)
        print(f"C = {model.C}; wrote predictions for val, test_id and test_ood to {args.out}")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
