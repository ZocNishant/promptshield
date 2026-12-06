"""Score one model's predictions: ``python -m promptshield.eval.evaluate``.

    uv run python -m promptshield.eval.evaluate --dataset data/generated/v1 \\
        --predictions results/step-3/<model>/ --out results/step-3/<model>/

Reads ``predictions-{val,test_id,test_ood}.jsonl``, tunes the threshold on val (best F1), freezes
it for the test splits, and publishes ``results.md`` and then ``results.json`` (a folder without
``results.json`` is not a finished result). Every check runs before anything is written.

Exit codes: 0 written; 1 internal failure; 2 bad inputs (nothing written); 130 Ctrl-C.
"""

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from . import cli
from .bootstrap import bootstrap_ci, counts
from .breakdowns import bootstrap_seed, breakdowns
from .dataset import EVAL_SPLITS, SPLIT_FILE, EvalDataset, load_eval_dataset
from .predictions import (
    REPO,
    Predictions,
    PredictionsError,
    check_frozen_threshold,
    harness_git_state,
    predictions_name,
    read_predictions,
)
from .publish import exclusive_lock, publish_no_clobber
from .report import render_results
from .val_threshold import THRESHOLD_FILE, mean_over_seeds, thresholds

RESULT_NAMES = ("results.md", "results.json")


def _labels(images) -> np.ndarray:
    return np.array([i.has_injection for i in images], dtype=bool)


def _split_results(dataset: EvalDataset, scores: dict[str, dict[int, float]], threshold: float, n: int,
                   full: bool) -> dict:
    """Plain words: overall metrics with both CIs for every split, plus breakdowns when ``full``."""
    out = {}
    for split in EVAL_SPLITS:
        images = dataset.split(split)
        block = {
            "overall": bootstrap_ci(scores[split], images, threshold, "attack", bootstrap_seed(split, "overall"), n),
            "overall_benign_check": bootstrap_ci(scores[split], images, threshold, "benign",
                                                 bootstrap_seed(split, "overall", "benign"), n),
        }
        if full:
            block["breakdowns"] = breakdowns(scores[split], images, threshold, n)
            block["counts"] = {**counts(images), "n_injected": int(_labels(images).sum()),
                               "n_clean": int((~_labels(images)).sum())}
        out[split] = block
    return out


def compute_results(dataset: EvalDataset, predictions: dict[str, Predictions], n: int) -> dict:
    """Plain words: every number in results.json, computed from the three predictions files.

    The headline uses one score per image (the seed mean for a seeded model) and its own val
    threshold. A seeded model also gets one block per seed, each with its own val threshold.
    Nothing here depends on the time or the machine, so recomputing gives the same numbers.
    """
    seed_sets = {split: set(p.scores) for split, p in predictions.items()}
    if len({frozenset(s) for s in seed_sets.values()}) != 1:
        raise PredictionsError(f"the three splits have different seeds: {seed_sets}")
    headline = {split: mean_over_seeds(p.scores) for split, p in predictions.items()}
    frozen = thresholds(dataset, predictions["val"].scores)  # the same function freeze_preflight uses
    threshold = frozen["val_threshold"]
    seeds = {}
    for seed, t in frozen["seeds"].items():
        per = {split: p.scores[int(seed)] for split, p in predictions.items()}
        seeds[seed] = {"val_threshold": t, "splits": _split_results(dataset, per, t, n, full=False)}
    return {"val_threshold": threshold, "resamples": n,
            "splits": _split_results(dataset, headline, threshold, n, full=True), "seeds": seeds}


def load_predictions(dataset: EvalDataset, folder: Path) -> dict[str, Predictions]:
    """Plain words: read and check all three predictions files of a model folder; one model id."""
    predictions = {split: read_predictions(Path(folder) / predictions_name(split), dataset, split)
                   for split in EVAL_SPLITS}
    ids = {split: p.header["model_id"] for split, p in predictions.items()}
    if len(set(ids.values())) != 1:
        raise PredictionsError(f"{folder}: the predictions files name different models: {ids}")
    return predictions


def build_results(dataset: EvalDataset, predictions: dict[str, Predictions], n: int) -> dict:
    """Plain words: results.json's content: provenance plus ``compute_results``."""
    git = harness_git_state(REPO)
    return {
        "model_id": predictions["val"].header["model_id"],
        "dataset_fingerprint": dataset.fingerprint,
        "split_file_sha256": dataset.split_file_sha256,
        "headers": {split: p.header for split, p in predictions.items()},
        **compute_results(dataset, predictions, n),
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "evaluated_at_commit": git.commit,
        "evaluated_dirty": git.dirty,
    }


def write_step4_results(dataset: EvalDataset, predictions: Path, out: Path, n: int, threshold_dir: Path | None = None,
                        oracle_folder: Path | None = None, post_hoc: bool = False) -> None:
    """Plain words: verify the records, compute the Step 4 results, publish results.md then
    results.json into ``out`` (no clobber; the caller holds ``out``'s lock)."""
    from .arm import NATIVE, STEP3_POSTHOC, load_model
    from .report import render_step4_results
    from .step4_results import compute_step4_results

    # --post-hoc is the explicit compatibility path for committed Step 3 inputs; the label follows it
    model = load_model(predictions, dataset, threshold_dir, source=STEP3_POSTHOC if post_hoc else NATIVE)
    oracle = None
    if oracle_folder:
        oracle = load_model(oracle_folder, dataset)
        if oracle.kind != "single":
            raise cli.InputError(f"--oracle {oracle_folder} must be a single unseeded model, found {oracle.kind}")
    git = harness_git_state(REPO)
    results = {**compute_step4_results(dataset, model, n, oracle),
               "dataset_fingerprint": dataset.fingerprint, "split_file_sha256": dataset.split_file_sha256,
               "created_at": dt.datetime.now(dt.UTC).isoformat(), "evaluated_at_commit": git.commit,
               "evaluated_dirty": git.dirty}
    md = render_step4_results(results).encode("utf-8")
    payload = (json.dumps(results, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    publish_no_clobber(Path(out) / "results.md", md)
    publish_no_clobber(Path(out) / "results.json", payload)


def _step4(args) -> None:
    """``evaluate --threshold-rule val_clean_fpr<=0.05``: verified records, Step 4 statistics."""
    from .threshold_rule import check_rule

    check_rule(args.threshold_rule)
    cli.check_out_folder(args.out, RESULT_NAMES)
    with exclusive_lock(args.out):
        cli.check_out_folder(args.out, RESULT_NAMES)
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
        write_step4_results(dataset, args.predictions, args.out, args.resamples, args.threshold_dir, args.oracle,
                            args.post_hoc)
    print(f"wrote {args.out / 'results.md'} and {args.out / 'results.json'}")


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.eval.evaluate", "Score one model's predictions on val, test_id "
                                                               "and test_ood.")
        p.add_argument("--dataset", type=Path, required=True, help="the dataset folder, e.g. data/generated/v1")
        p.add_argument("--predictions", type=Path, required=True, help="folder with predictions-<split>.jsonl")
        p.add_argument("--out", type=Path, required=True, help="folder for results.md and results.json")
        p.add_argument("--resamples", type=cli.resamples_arg, default=2000, help="bootstrap resamples (2000)")
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE), help=f"default {SPLIT_FILE}")
        p.add_argument("--repo", type=Path, default=REPO, help="where configs/ and data/fingerprints live")
        p.add_argument("--threshold-rule", help="Step 4 mode: the only rule is val_clean_fpr<=0.05 (default: legacy "
                                                "best F1, for the committed Step 3 results)")
        p.add_argument("--threshold-dir", type=Path, help="Step 4 mode: where the val_threshold.json records are, in "
                                                          "the predictions folder's layout (default: that folder)")
        p.add_argument("--oracle", type=Path, help="Step 4 mode: the paired oracle's folder (surface diagnostic)")
        p.add_argument("--post-hoc", action="store_true",
                       help="Step 4 mode: label the row 'threshold rule chosen post hoc for baselines'")
        args = p.parse_args(argv)
        if args.threshold_rule is not None:
            _step4(args)
            return
        if args.threshold_dir or args.oracle or args.post_hoc:
            raise cli.InputError("--threshold-dir, --oracle and --post-hoc need --threshold-rule val_clean_fpr<=0.05")
        cli.check_out_folder(args.out, RESULT_NAMES)
        with exclusive_lock(args.out):
            cli.check_out_folder(args.out, RESULT_NAMES)  # re-checked now that we hold the lock
            dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
            predictions = load_predictions(dataset, args.predictions)
            if not check_frozen_threshold(args.predictions, dataset, predictions["val"]):
                print(f"note: {args.predictions / THRESHOLD_FILE} is missing, so the val threshold was not frozen "
                      f"before test inference; it is computed now from val predictions only", file=sys.stderr)
            results = build_results(dataset, predictions, args.resamples)
            md = render_results(results).encode("utf-8")
            payload = (json.dumps(results, indent=1, sort_keys=True) + "\n").encode("utf-8")
            publish_no_clobber(args.out / "results.md", md)
            publish_no_clobber(args.out / "results.json", payload)
        print(f"wrote {args.out / 'results.md'} and {args.out / 'results.json'}")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
