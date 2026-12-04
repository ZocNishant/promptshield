"""Compare models: ``python -m promptshield.eval.compare``.

    uv run python -m promptshield.eval.compare --dataset data/generated/v1 \\
        --models oracle_surface,ocr_surface --reference oracle_surface --out results/step-3/compare/

Recomputes every model's metrics and CIs from its predictions files (one harness version, one
run), refuses unless each model's committed ``results.json`` holds exactly the same numbers, and
computes paired differences (A − B) on identical attack-cluster resamples: every model against
the reference, plus any ``--pair a:b``. Models must share one dataset fingerprint and split-file
hash, equal to the current dataset's. Publishes ``summary.md`` then ``summary.json``.

Exit codes: 0 written; 1 internal failure; 2 bad inputs (nothing written); 130 Ctrl-C.
"""

import datetime as dt
import json
import sys
from pathlib import Path

from . import cli
from .bootstrap import paired_difference
from .breakdowns import bootstrap_seed
from .dataset import EVAL_SPLITS, SPLIT_FILE, load_eval_dataset
from .evaluate import compute_results, load_predictions
from .predictions import REPO, predictions_name, read_header
from .publish import exclusive_lock, publish_no_clobber
from .report import render_summary
from .val_threshold import mean_over_seeds

SUMMARY_NAMES = ("summary.md", "summary.json")
COMPARED_KEYS = ("val_threshold", "resamples", "splits", "seeds")


def _models_arg(text: str) -> list[str]:
    models = [m.strip() for m in text.split(",")]
    if not models or any(not m for m in models) or len(set(models)) != len(models):
        raise cli.InputError(f"--models must be distinct, comma-separated model ids, got {text!r}")
    return models


def _pair_arg(text: str) -> tuple[str, str]:
    a, sep, b = text.partition(":")
    if not sep or not a or not b or ":" in b:
        raise cli.InputError(f"--pair must look like a:b, got {text!r}")
    return a, b


def first_difference(stored, recomputed, path: str = "") -> str | None:
    """Plain words: the dotted path of the first number (or key) where two result trees differ."""
    if isinstance(stored, dict) and isinstance(recomputed, dict):
        for key in sorted(set(stored) | set(recomputed)):
            where = f"{path}.{key}" if path else str(key)
            if key not in stored or key not in recomputed:
                return where
            found = first_difference(stored[key], recomputed[key], where)
            if found:
                return found
        return None
    if isinstance(stored, list) and isinstance(recomputed, list):
        if len(stored) != len(recomputed):
            return path
        for i, (s, r) in enumerate(zip(stored, recomputed)):
            found = first_difference(s, r, f"{path}[{i}]")
            if found:
                return found
        return None
    if type(stored) is not type(recomputed) or stored != recomputed:
        return path
    return None


def _check_headers(root: Path, models: list[str]) -> tuple[str, str]:
    """Plain words: every predictions header of every model names one fingerprint and one split
    file; otherwise refuse, naming both values and the models that carry them."""
    seen: dict[str, dict[str, str]] = {"dataset_manifest_sha256": {}, "split_file_sha256": {}}
    for model in models:
        folder = root / model
        if not folder.is_dir():
            raise cli.InputError(f"{folder}: no such model folder")
        for split in EVAL_SPLITS:
            header = read_header(folder / predictions_name(split))
            for key, values in seen.items():
                values.setdefault(header[key], f"{model}/{split}")
    for key, values in seen.items():
        if len(values) > 1:
            (v1, w1), (v2, w2) = list(values.items())[:2]
            raise cli.InputError(f"models were scored on different inputs: {key} {v1} ({w1}) vs {v2} ({w2}); "
                                 f"compare only models scored on byte-identical inputs")
    return next(iter(seen["dataset_manifest_sha256"])), next(iter(seen["split_file_sha256"]))


def build_summary(args) -> dict:
    """Plain words: check every model, recompute its results, and compute the paired differences."""
    root = args.results_root
    fingerprint, split_hash = _check_headers(root, args.models)
    dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
    if fingerprint != dataset.fingerprint:
        raise cli.InputError(f"the models were scored on dataset fingerprint {fingerprint}, but the current dataset's "
                             f"is {dataset.fingerprint}")
    if split_hash != dataset.split_file_sha256:
        raise cli.InputError(f"the models were scored with split file {split_hash}, but the current split file's sha256 "
                             f"is {dataset.split_file_sha256}")
    models, headline = {}, {}
    for model in args.models:
        predictions = load_predictions(dataset, root / model)
        recomputed = json.loads(json.dumps(compute_results(dataset, predictions, args.resamples)))
        path = root / model / "results.json"
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise cli.InputError(f"{path}: missing; run promptshield.eval.evaluate on {model} first") from None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise cli.InputError(f"{path}: unreadable: {exc}") from None
        if not isinstance(stored, dict) or stored.get("dataset_fingerprint") != dataset.fingerprint:
            raise cli.InputError(f"{path}: dataset_fingerprint {stored.get('dataset_fingerprint')} differs from the "
                                 f"current dataset's {dataset.fingerprint}")
        diff = first_difference({k: stored.get(k) for k in COMPARED_KEYS}, {k: recomputed[k] for k in COMPARED_KEYS})
        if diff:
            raise cli.InputError(f"model {model}: {path} differs from the recomputation at {diff}; re-run evaluate "
                                 f"(or check --resamples)")
        models[model] = {"val_threshold": recomputed["val_threshold"],
                         "splits": {s: {k: recomputed["splits"][s][k] for k in ("overall", "overall_benign_check")}
                                    for s in EVAL_SPLITS}}
        headline[model] = {s: mean_over_seeds(p.scores) for s, p in predictions.items()}

    pairs = [(m, args.reference) for m in args.models if m != args.reference]
    pairs += [p for p in args.pair if p not in pairs]
    pair_results = []
    for a, b in pairs:
        splits = {}
        for split in EVAL_SPLITS:
            splits[split] = paired_difference(headline[a][split], headline[b][split], dataset.split(split),
                                              models[a]["val_threshold"], models[b]["val_threshold"],
                                              bootstrap_seed(split, "overall"), args.resamples)
        pair_results.append({"a": a, "b": b, "splits": splits})
    return {"dataset_fingerprint": dataset.fingerprint, "split_file_sha256": dataset.split_file_sha256,
            "reference": args.reference, "resamples": args.resamples, "models": models, "pairs": pair_results,
            "created_at": dt.datetime.now(dt.UTC).isoformat()}


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.eval.compare", "Cross-model table and paired differences.")
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--results-root", type=Path, default=REPO / "results" / "step-3")
        p.add_argument("--models", type=_models_arg, required=True, help="comma-separated model ids")
        p.add_argument("--reference", default="oracle_surface", help="every model is compared with it")
        p.add_argument("--pair", type=_pair_arg, action="append", default=[], help="extra pair a:b (repeatable)")
        p.add_argument("--out", type=Path, required=True, help="folder for summary.md and summary.json")
        p.add_argument("--resamples", type=cli.resamples_arg, default=2000)
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        if args.reference not in args.models:
            raise cli.InputError(f"--reference {args.reference} is not among --models")
        unknown = sorted({m for pair in args.pair for m in pair} - set(args.models))
        if unknown:
            raise cli.InputError(f"--pair names models not in --models: {', '.join(unknown)}")
        cli.check_out_folder(args.out, SUMMARY_NAMES)
        with exclusive_lock(args.out):
            cli.check_out_folder(args.out, SUMMARY_NAMES)
            summary = build_summary(args)
            md = render_summary(summary).encode("utf-8")
            payload = (json.dumps(summary, indent=1, sort_keys=True) + "\n").encode("utf-8")
            publish_no_clobber(args.out / "summary.md", md)
            publish_no_clobber(args.out / "summary.json", payload)
        print(f"wrote {args.out / 'summary.md'} and {args.out / 'summary.json'}")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
