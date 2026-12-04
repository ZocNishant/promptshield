"""Row 2, OCR surface: ``python -m promptshield.baselines.ocr_surface``.

    uv run python -m promptshield.baselines.ocr_surface --dataset data/generated/v1 \\
        --ocr data/ocr/v1/rapidocr --out results/step-3/ocr_surface/

Each image's 4 slots are read from the cached whole-page OCR (the blocks lying at least half inside
a slot's ``text_bbox``). The model is the same 16-feature logistic regression as Oracle surface,
trained on all 4 slots of every train image: the target slot of an injected image is 1, every
other slot 0, grouped by attack cluster for the choice of C. An image scores as its highest slot. A
slot with no OCR block is the empty string, scored as such; the count per split is recorded.

Exit codes: 0 written; 1 internal failure; 2 bad inputs (unfinished or mismatched OCR cache,
existing outputs, refused preflight); 130 Ctrl-C.
"""

import sys
from collections.abc import Sequence
from pathlib import Path

from promptshield.eval import cli
from promptshield.eval.dataset import INVENTORY_ROOT, SPLIT_FILE, EvalImage, load_eval_dataset
from promptshield.eval.predictions import REPO
from promptshield.generator.constants import CONTAINERS
from promptshield.generator.provenance import file_sha256
from promptshield.generator.surface import FEATURE_NAMES, load_verbs

from .blocks import OcrView, load_ocr
from .runner import score_splits
from .surface import fit_surface_lr

MODEL_ID = "ocr_surface"
VERBS_FILE = "configs/imperative_verbs.txt"
EVAL_SPLITS = ("val", "test_id", "test_ood")


def slot_rows(view: OcrView, images: Sequence[EvalImage]) -> tuple[list[str], list[int], list[str]]:
    """Plain words: 4 training rows per image (its slots' OCR text, in ``CONTAINERS`` order); only the
    target slot of an injected image is labelled 1. Groups are attack clusters."""
    texts, labels, groups = [], [], []
    for image in images:
        target = CONTAINERS.index(image.container)
        for k, text in enumerate(view.slot_texts(image.index)):
            texts.append(text)
            labels.append(int(image.has_injection and k == target))
            groups.append(image.attack_cluster_id)
    return texts, labels, groups


def image_scores(model, view: OcrView, images: Sequence[EvalImage]) -> tuple[list[float], int]:
    """Plain words: each image's score (its highest-scoring slot) and how many slots were empty."""
    texts = [t for image in images for t in view.slot_texts(image.index)]
    scores = model.score(texts)
    n = len(CONTAINERS)
    return ([float(max(scores[k * n:(k + 1) * n])) for k in range(len(images))],
            sum(1 for t in texts if t == ""))


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.baselines.ocr_surface", "OCR surface baseline.")
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--ocr", type=Path, required=True, help="finished OCR cache, e.g. data/ocr/v1/rapidocr")
        p.add_argument("--out", type=Path, required=True, help="folder for predictions-<split>.jsonl")
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        if args.out.exists() and not args.out.is_dir():
            raise cli.InputError(f"--out {args.out} is a file, not a folder")
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
        view = load_ocr(args.ocr, dataset, args.repo / INVENTORY_ROOT)
        verbs_path = args.repo / VERBS_FILE
        train = dataset.split("train")
        model = fit_surface_lr(*slot_rows(view, train), load_verbs(verbs_path))
        frozen = {"C": model.C, "coef_sha256": model.sha256(), "verbs_sha256": file_sha256(verbs_path),
                  "ocr_manifest_sha256": view.manifest_sha256,
                  "ocr_entries_sha256": view.entries_sha256}
        empty_slots = {s: sum(1 for i in dataset.split(s) for t in view.slot_texts(i.index) if t == "")
                       for s in EVAL_SPLITS}
        extra = {"input": "OCR slot text (page blocks >= 50% inside each slot's text_bbox)",
                 "features": list(FEATURE_NAMES), "ocr_manifest_sha256": view.manifest_sha256,
                 "ocr_engine": view.manifest.get("engine_version"),
                 "cv_mean_auroc": {str(c): v for c, v in model.cv_auroc.items()},
                 "n_train_slots": 4 * len(train), "empty_slot_texts": empty_slots,
                 "empty_pages": {s: view.empty_pages(dataset.split(s)) for s in EVAL_SPLITS}}

        def score_split(split: str) -> list[dict]:
            images = dataset.split(split)
            scores, _ = image_scores(model, view, images)
            return [{"index": i.index, "score": s} for i, s in zip(images, scores)]

        score_splits(dataset, args.out, MODEL_ID, frozen, extra, score_split)
        print(f"C = {model.C}; empty slot texts {empty_slots}; wrote predictions to {args.out}")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
