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
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from . import cli
from .bootstrap import paired_difference
from .breakdowns import bootstrap_seed
from .cli import first_difference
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


def _family_arg(text: str) -> tuple[str, list[tuple[str, str]]]:
    name, sep, rest = text.partition("=")
    if not sep or not name or not rest:
        raise cli.InputError(f"--family must look like NAME=a:b[,c:d...], got {text!r}")
    return name, [_pair_arg(part) for part in rest.split(",")]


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


@dataclass(frozen=True)
class FrozenFamily:
    """A Holm family as the verified locks fix it: its comparisons (A, B) in order, its B, and each
    model's valid seeds from the six recorded run outcomes."""
    comparisons: tuple[tuple[str, str], ...]
    resamples: int
    valid_seeds: dict[str, frozenset[int]]


class ChainCheck(Protocol):
    def __call__(self, family: str, inputs: dict[str, dict]) -> FrozenFamily | None:
        """The family's frozen definition per a verified Lock 2 chain; None if the locks register no
        such family. ``inputs`` holds, for every model the family scores, ``model_identity``: the
        dataset, run (extra.frozen per seed) and prediction identities (SHA-256 of the bytes actually
        parsed). Raise unless each matches what the locks recorded."""


def model_identity(model) -> dict:
    """Plain words: what the chain check compares against the locks, for one loaded model."""
    return {"dataset_fingerprint": model.dataset_fingerprint, "split_file_sha256": model.split_file_sha256,
            "source": model.source, "runs": model.runs, "predictions_sha256": model.predictions_sha256,
            "records_sha256": model.record_sha256}


STEP4_CHECKED = ("threshold_rule", "post_hoc_note", "headline_point", "seed_points", "records_sha256",
                 "predictions_sha256", "resamples")
NO_CHAIN = "Lock 2 chain not verified (lock checks: PR 4d-locks); no Holm p and no 'beats'"
NOT_REGISTERED = "not a pre-registered family in the verified locks; no Holm p and no 'beats'"


def _stored_step4(root: Path, name: str, recomputed: dict) -> None:
    """Refuse a model whose results.json is under another rule or differs from the recomputation."""
    path = root / name / "results.json"
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise cli.InputError(f"{path}: missing; run evaluate --threshold-rule on {name} first") from None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise cli.InputError(f"{path}: unreadable: {exc}") from None
    if not isinstance(stored, dict) or stored.get("threshold_rule") != recomputed["threshold_rule"]:
        rule = stored.get("threshold_rule") if isinstance(stored, dict) else None
        raise cli.InputError(f"{path}: threshold rule {rule!r} (None = legacy best F1), not "
                             f"{recomputed['threshold_rule']!r}; compare refuses rows under different threshold rules")
    keep = {k: stored.get(k) for k in STEP4_CHECKED}
    keep["splits"] = {s: {k: v for k, v in (stored.get("splits") or {}).get(s, {}).items()
                          if k in ("per_seed_mean", "ensemble")} for s in EVAL_SPLITS}
    want = {k: recomputed[k] for k in STEP4_CHECKED}
    want["splits"] = {s: {k: v for k, v in recomputed["splits"][s].items() if k in ("per_seed_mean", "ensemble")}
                      for s in EVAL_SPLITS}
    diff = first_difference(keep, json.loads(json.dumps(want)))
    if diff:
        raise cli.InputError(f"model {name}: {path} differs from the recomputation at {diff}; re-run evaluate")


def _seeded(model, split: str, seeds: set[int] | None = None) -> dict:
    scores = model.scores[split]
    if not model.seeds:
        return {None: scores[None]}
    return {s: scores[s] for s in model.seeds if seeds is None or s in seeds}


def _resolve(args, name: str) -> tuple[Path, Path, str]:
    """Plain words: where a model's predictions and its records/results live, and its source.

    A native Step 4 model is ``<results root>/<name>`` (predictions, records and results together).
    A post-hoc Step 3 baseline has its record and results in ``<post-hoc root>/<name>`` and its
    predictions in ``<step3 root>/<name>``. A name found in both, or in neither, is refused."""
    from .arm import NATIVE, STEP3_POSTHOC

    native = Path(args.results_root) / name
    post_root = getattr(args, "post_hoc_root", None)
    step3_root = getattr(args, "step3_root", None)
    posthoc = Path(post_root) / name if post_root else None
    is_native = native.is_dir() and (posthoc is None or native.resolve() != posthoc.resolve())
    is_posthoc = posthoc is not None and posthoc.is_dir()
    if is_native and is_posthoc:
        raise cli.InputError(f"model {name}: found both as a native Step 4 model ({native}) and as a post-hoc "
                             f"Step 3 row ({posthoc}); rename one")
    if is_native:
        return native, native, NATIVE
    if is_posthoc:
        if not step3_root or not (Path(step3_root) / name).is_dir():
            raise cli.InputError(f"model {name}: post-hoc row {posthoc} needs its Step 3 predictions in "
                                 f"{Path(step3_root or '?') / name}")
        return Path(step3_root) / name, posthoc, STEP3_POSTHOC
    raise cli.InputError(f"model {name}: no folder under {args.results_root}"
                         + (f" or {post_root}" if post_root else ""))


def build_step4_summary(args, chain_check: ChainCheck | None) -> dict:
    """Plain words: verify every model's records and results, then the Holm families and the
    descriptive pairs. Without a chain check every family is exploratory: no Holm p, no 'beats'."""
    from .arm import load_model
    from .stats import CONFIRMATORY_SEEDS, beats, family3_status, family_resamples, holm, paired_seed_mean
    from .step4_results import compute_step4_results

    dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
    n = args.resamples or 2000
    models, summary_models = {}, {}
    for name in args.models:
        pred_folder, folder, source = _resolve(args, name)
        model = load_model(pred_folder, dataset, threshold_dir=None if pred_folder == folder else folder,
                           source=source)
        recomputed = compute_step4_results(dataset, model, n, oracle=None)  # the label follows the source
        _stored_step4(folder.parent, name, recomputed)
        models[name] = model
        summary_models[name] = {"kind": model.kind, "seeds": list(model.seeds), "source": model.source,
                                "post_hoc_note": recomputed["post_hoc_note"],
                                "splits": {s: {k: v for k, v in recomputed["splits"][s].items()
                                               if k in ("per_seed_mean", "ensemble")} for s in EVAL_SPLITS}}
    known = set(args.models)
    for fam_name, comps in args.family:
        for a, b in comps:
            if a not in known or b not in known:
                raise cli.InputError(f"--family {fam_name} names a model not in --models: {a}:{b}")
    for a, b in args.pair:
        if a not in known or b not in known:
            raise cli.InputError(f"--pair names a model not in --models: {a}:{b}")

    families = {}
    for fam_name, comps in args.family:
        inputs = {m: model_identity(models[m]) for pair in comps for m in pair}
        frozen = chain_check(fam_name, inputs) if chain_check is not None else None
        if frozen is not None:
            if tuple(tuple(c) for c in comps) != tuple(frozen.comparisons):
                raise cli.InputError(f"--family {fam_name}: comparisons {comps} differ from the frozen "
                                     f"definition {list(frozen.comparisons)}")
            if args.resamples is not None and args.resamples != frozen.resamples:
                raise cli.InputError(f"--family {fam_name}: --resamples {args.resamples} differs from the frozen "
                                     f"B = {frozen.resamples}")
            b_family = frozen.resamples
        else:
            b_family = args.resamples or family_resamples(len(comps))
        statuses, rows, reason = [], [], None
        for a, b in comps:
            seeds = None
            if frozen is not None:
                status = family3_status(frozen.valid_seeds.get(a, frozenset()), frozen.valid_seeds.get(b, frozenset()))
                seeds = set(status["matched_seeds"]) & CONFIRMATORY_SEEDS  # no other seed enters the contrast
                statuses.append(status["status"])
            splits = {split: paired_seed_mean(_seeded(models[a], split, seeds), _seeded(models[b], split, seeds),
                                              dataset.split(split), bootstrap_seed(split, "overall"), b_family)
                      for split in EVAL_SPLITS}
            if frozen is not None and status["status"] == "confirmatory" and any(
                    r.get("seeds_used") != sorted(CONFIRMATORY_SEEDS) for r in splits.values()):
                statuses[-1] = "exploratory"
                reason = (f"{a}:{b}: the loaded seeds used are not exactly 0, 1, 2 in every split, though the "
                          "chain lists them valid")
            rows.append({"a": a, "b": b, "metric": "auroc", "splits": splits})
        confirmatory = frozen is not None and bool(statuses) and all(s == "confirmatory" for s in statuses)
        if not confirmatory and reason is None:
            reason = (NO_CHAIN if chain_check is None else NOT_REGISTERED if frozen is None
                      else "not every matched seed 0, 1, 2 is valid in both arms")
        fam = {"n_comparisons": len(comps), "n_resamples": b_family, "endpoint": "test_ood auroc (per-seed mean)",
               "status": "confirmatory" if confirmatory else ("unavailable" if "unavailable" in statuses
                                                              else "exploratory"),
               "reason": None if confirmatory else reason, "comparisons": rows}
        if confirmatory:
            pvals = {}
            for k, row in enumerate(rows):
                t = row["splits"]["test_ood"]
                pvals[str(k)] = None if t["status"] != "ok" or t["zero_bootstrap_spread"] else t["p"]
            adjusted = holm(pvals)
            for k, row in enumerate(rows):
                row["holm_p"] = adjusted[str(k)]
                d = row["splits"]["test_ood"].get("d_hat", 0.0)
                row["beats"] = (row["a"] if beats(row["holm_p"], d, +1)
                                else row["b"] if beats(row["holm_p"], d, -1) else None)
        else:
            for row in rows:
                row["holm_p"] = None
        families[fam_name] = fam
    pairs = []
    for a, b in args.pair:
        pairs.append({"a": a, "b": b, "metric": "auroc", "note": "descriptive: in no Holm family",
                      "splits": {split: paired_seed_mean(_seeded(models[a], split), _seeded(models[b], split),
                                                         dataset.split(split), bootstrap_seed(split, "overall"), n)
                                 for split in EVAL_SPLITS}})
    return {"threshold_rule": args.threshold_rule, "dataset_fingerprint": dataset.fingerprint,
            "split_file_sha256": dataset.split_file_sha256, "resamples": n, "models": summary_models,
            "families": families, "pairs": pairs, "created_at": dt.datetime.now(dt.UTC).isoformat()}


def _step4(args) -> None:
    from .report import render_step4_summary
    from .threshold_rule import check_rule

    check_rule(args.threshold_rule)
    cli.check_out_folder(args.out, SUMMARY_NAMES)
    with exclusive_lock(args.out):
        cli.check_out_folder(args.out, SUMMARY_NAMES)
        summary = build_step4_summary(args, chain_check=None)  # the Lock 2 chain check arrives with PR 4d-locks
        md = render_step4_summary(summary).encode("utf-8")
        payload = (json.dumps(summary, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        publish_no_clobber(args.out / "summary.md", md)
        publish_no_clobber(args.out / "summary.json", payload)
    print(f"wrote {args.out / 'summary.md'} and {args.out / 'summary.json'}")


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.eval.compare", "Cross-model table and paired differences.")
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--results-root", type=Path, default=None,
                       help="model folders (default: results/step-3; Step 4 mode: results/step-4, native models)")
        p.add_argument("--models", type=_models_arg, required=True, help="comma-separated model ids")
        p.add_argument("--reference", default=None, help="every model is compared with it (legacy; default "
                                                          "oracle_surface)")
        p.add_argument("--pair", type=_pair_arg, action="append", default=[], help="extra pair a:b (repeatable)")
        p.add_argument("--out", type=Path, required=True, help="folder for summary.md and summary.json")
        p.add_argument("--resamples", type=cli.resamples_arg, default=None,
                       help="bootstrap resamples (2000; Step 4 families default to 2000, or 10000 above 10 "
                            "comparisons)")
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        p.add_argument("--post-hoc-root", type=Path, default=None,
                       help="Step 4 mode: post-hoc Step 3 rows' records and results (default: "
                            "results/step-4/step3-rows)")
        p.add_argument("--step3-root", type=Path, default=None,
                       help="Step 4 mode: the post-hoc rows' Step 3 predictions (default: results/step-3)")
        p.add_argument("--threshold-rule", help="Step 4 mode: val_clean_fpr<=0.05 (default: legacy best F1)")
        p.add_argument("--family", type=_family_arg, action="append", default=[],
                       help="Step 4 mode: a Holm family NAME=a:b[,c:d...] (repeatable)")
        args = p.parse_args(argv)
        if args.threshold_rule is not None:
            args.results_root = args.results_root or REPO / "results" / "step-4"
            args.post_hoc_root = args.post_hoc_root or REPO / "results" / "step-4" / "step3-rows"
            args.step3_root = args.step3_root or REPO / "results" / "step-3"
            _step4(args)
            return
        if args.family or args.post_hoc_root is not None or args.step3_root is not None:
            raise cli.InputError("--family, --post-hoc-root and --step3-root need --threshold-rule val_clean_fpr<=0.05")
        args.results_root = args.results_root or REPO / "results" / "step-3"
        args.reference = args.reference or "oracle_surface"
        args.resamples = args.resamples or 2000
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
