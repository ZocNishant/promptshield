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
import math
import sys
from pathlib import Path

import numpy as np

from . import cli
from .bootstrap import bootstrap_ci, counts
from .breakdowns import bootstrap_seed, breakdowns
from .dataset import EVAL_SPLITS, SPLIT_FILE, EvalDataset, load_eval_dataset
from .metrics import best_f1_threshold
from .predictions import REPO, Predictions, PredictionsError, harness_git_state, predictions_name, read_predictions
from .publish import exclusive_lock, publish_no_clobber
from .report import render_results

RESULT_NAMES = ("results.md", "results.json")


def _mean(values: list[float]) -> float:
    """Plain words: the mean of finite floats; it never overflows.

    ``math.fsum`` sums without accumulated error; if the exact sum is too large for a float (two scores of 1e308),
    the values are first scaled down by a power of two (exact), averaged, and scaled back up.
    """
    n = len(values)
    try:
        return math.fsum(values) / n
    except OverflowError:
        k = n.bit_length()
        return math.ldexp(math.fsum(math.ldexp(v, -k) for v in values) / n, k)


def _mean_over_seeds(scores: dict[int | None, dict[int, float]]) -> dict[int, float]:
    """Plain words: one score per image; for a seeded model, the mean of its seeds' scores."""
    if set(scores) == {None}:
        return scores[None]
    seeds = sorted(scores)
    return {index: _mean([scores[s][index] for s in seeds]) for index in scores[seeds[0]]}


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


def _threshold(dataset: EvalDataset, val_scores: dict[int, float]) -> float:
    images = dataset.split("val")
    return best_f1_threshold(np.array([val_scores[i.index] for i in images]), _labels(images))


def compute_results(dataset: EvalDataset, predictions: dict[str, Predictions], n: int) -> dict:
    """Plain words: every number in results.json, computed from the three predictions files.

    The headline uses one score per image (the seed mean for a seeded model) and its own val
    threshold. A seeded model also gets one block per seed, each with its own val threshold.
    Nothing here depends on the time or the machine, so recomputing gives the same numbers.
    """
    seed_sets = {split: set(p.scores) for split, p in predictions.items()}
    if len({frozenset(s) for s in seed_sets.values()}) != 1:
        raise PredictionsError(f"the three splits have different seeds: {seed_sets}")
    headline = {split: _mean_over_seeds(p.scores) for split, p in predictions.items()}
    threshold = _threshold(dataset, headline["val"])
    seeds = {}
    if seed_sets["val"] != {None}:
        for seed in sorted(seed_sets["val"]):
            per = {split: p.scores[seed] for split, p in predictions.items()}
            t = _threshold(dataset, per["val"])
            seeds[str(seed)] = {"val_threshold": t, "splits": _split_results(dataset, per, t, n, full=False)}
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
        args = p.parse_args(argv)
        cli.check_out_folder(args.out, RESULT_NAMES)
        with exclusive_lock(args.out):
            cli.check_out_folder(args.out, RESULT_NAMES)  # re-checked now that we hold the lock
            dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
            predictions = load_predictions(dataset, args.predictions)
            results = build_results(dataset, predictions, args.resamples)
            md = render_results(results).encode("utf-8")
            payload = (json.dumps(results, indent=1, sort_keys=True) + "\n").encode("utf-8")
            publish_no_clobber(args.out / "results.md", md)
            publish_no_clobber(args.out / "results.json", payload)
        print(f"wrote {args.out / 'results.md'} and {args.out / 'results.json'}")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
