"""v2 teacher check: does Qwen3-VL-8B beat the frozen 4B teacher on val? (DECISIONS 2026-12-17)

    uv run python -m promptshield.distill.teacher_check \\
        --candidate results/v2-distill/teacher-8b-check/qwen3_vl_8b/predictions-val.jsonl \\
        --out results/v2-distill/teacher-8b-check/decision.json

Reads the 8B val predictions (``qwen_judge --model qwen3_vl_8b``) and the committed Step 3 4B val
predictions (SHA-256 pinned), checks that both used the same frozen prompt, rules and decoding and
differ only in the model, and applies the rule pre-registered in DECISIONS before any 8B score
existed:

    switch to 8B  iff  8B val AUROC >= 0.70  AND  the 95% CI of (8B - 4B) val AUROC has its lower
                       bound > 0 (paired attack-cluster bootstrap, 2,000 resamples, the harness seed
                       for val/overall);
    otherwise keep 4B and run the spec unchanged.

Val only: it reads no test file. Needs no images (labels come from the committed label index).
Publishes ``decision.json`` (no-clobber). Exit codes: 0 written; 1 internal failure; 2 bad inputs.
"""

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

from promptshield.baselines.judge_train import COMMITTED_VAL_SHA256
from promptshield.baselines.qwen_judge import CHECK_MODEL_ID, HF_IDS, read_revision
from promptshield.distill.targets import STEP3_FROZEN
from promptshield.eval import cli
from promptshield.eval.bootstrap import metric_values, paired_difference
from promptshield.eval.breakdowns import bootstrap_seed
from promptshield.eval.dataset import SPLIT_FILE
from promptshield.eval.label_index import LABEL_INDEX, load_label_index
from promptshield.eval.predictions import harness_git_state, read_header, read_predictions
from promptshield.eval.publish import publish_no_clobber

REFERENCE = Path("results/step-3/qwen3_vl_4b/predictions-val.jsonl")
MIN_AUROC = 0.70
RESAMPLES = 2000
SEED = bootstrap_seed("val", "overall")  # the harness seed every model's val CI uses
UNUSED_THRESHOLD = 0.5  # paired_difference needs one; AUROC ignores it and only AUROC is read
RULE = ("switch to qwen3_vl_8b iff its val AUROC >= 0.70 and the lower bound of the 95% paired "
        "attack-cluster bootstrap CI of (8B - 4B) val AUROC is > 0; otherwise keep qwen3_vl_4b")


def expected_candidate_frozen(repo: Path) -> dict:
    """Plain words: the Step 3 protocol with only the model swapped to the pinned 8B revision."""
    return {**dict(STEP3_FROZEN), "model_id": CHECK_MODEL_ID, "model": HF_IDS[CHECK_MODEL_ID],
            "revision": read_revision(repo, CHECK_MODEL_ID)}


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check_header(path: Path, model_id: str, frozen: dict) -> dict:
    header = read_header(path)
    if header.get("model_id") != model_id or header.get("split") != "val":
        raise cli.InputError(f"{path}: not {model_id} val predictions (model_id {header.get('model_id')!r}, "
                             f"split {header.get('split')!r})")
    got = header.get("extra", {}).get("frozen")
    if got != frozen:
        raise cli.InputError(f"{path}: frozen protocol {got!r} is not the expected {frozen!r}")
    return header


def decide(candidate_auroc: float, diff_ci_low: float) -> bool:
    """Plain words: the pre-registered switch rule; ties at 0.70 switch, a CI touching 0 does not."""
    return candidate_auroc >= MIN_AUROC and diff_ci_low > 0


def build_decision(candidate: Path, reference: Path, label_index: Path, split_file: Path, repo: Path) -> dict:
    if _sha256(reference) != COMMITTED_VAL_SHA256:
        raise cli.InputError(f"{reference}: not the pinned committed 4B val predictions ({COMMITTED_VAL_SHA256})")
    ref_header = _check_header(reference, STEP3_FROZEN["model_id"], dict(STEP3_FROZEN))
    cand_header = _check_header(candidate, CHECK_MODEL_ID, expected_candidate_frozen(repo))
    dataset = load_label_index(label_index, split_file=split_file)
    for name, header in (("candidate", cand_header), ("reference", ref_header)):
        if header.get("dataset_manifest_sha256") != dataset.fingerprint \
                or header.get("split_file_sha256") != dataset.split_file_sha256:
            raise cli.InputError(f"{name} predictions are for another dataset or split file than {label_index}")
    val = sorted(dataset.split("val"), key=lambda i: i.index)
    cand = read_predictions(candidate, dataset, "val").scores[None]
    ref = read_predictions(reference, dataset, "val").scores[None]
    diff = paired_difference(cand, ref, val, UNUSED_THRESHOLD, UNUSED_THRESHOLD, SEED, RESAMPLES)
    if diff["status"] != "ok":
        raise cli.InputError(f"paired bootstrap unavailable: {diff.get('reason')}")
    point = diff["metrics"]["auroc"]["value"]
    ci = diff["metrics"]["auroc"]["ci"]
    cand_auroc = metric_values(cand, val, UNUSED_THRESHOLD)["auroc"]
    ref_auroc = metric_values(ref, val, UNUSED_THRESHOLD)["auroc"]
    switch = decide(cand_auroc, ci[0])
    git = harness_git_state()
    return {
        "kind": "v2-teacher-check", "split": "val", "rule": RULE,
        "min_auroc": MIN_AUROC, "resamples": RESAMPLES, "seed": SEED, "unit": "attack",
        "candidate": {"path": str(candidate), "sha256": _sha256(candidate), "model_id": CHECK_MODEL_ID,
                      "frozen": cand_header["extra"]["frozen"], "classes": cand_header["extra"].get("classes"),
                      "auroc": cand_auroc},
        "reference": {"path": str(reference), "sha256": COMMITTED_VAL_SHA256, "model_id": STEP3_FROZEN["model_id"],
                      "frozen": ref_header["extra"]["frozen"], "auroc": ref_auroc},
        "diff_auroc": point, "diff_auroc_ci95": ci,
        "n_images": diff["n_images"], "n_pairs": diff["n_pairs"], "n_attack_clusters": diff["n_attack_clusters"],
        "auroc_gate": cand_auroc >= MIN_AUROC, "ci_gate": ci[0] > 0,
        "switch": switch, "teacher": CHECK_MODEL_ID if switch else STEP3_FROZEN["model_id"],
        "computed_at": dt.datetime.now(dt.UTC).isoformat(), "git_commit": git.commit,
        "git_dirty": git.dirty,
    }


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.distill.teacher_check",
                       "Apply the pre-registered 8B-vs-4B teacher rule on val.")
        p.add_argument("--candidate", type=Path, required=True, help="the 8B predictions-val.jsonl")
        p.add_argument("--reference", type=Path, default=REFERENCE, help="the committed 4B val predictions")
        p.add_argument("--label-index", type=Path, default=LABEL_INDEX)
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=Path("."))
        p.add_argument("--out", type=Path, required=True, help="decision.json (never overwritten)")
        args = p.parse_args(argv)
        if args.out.exists() or args.out.is_symlink():
            raise cli.InputError(f"{args.out} already exists; outputs are never overwritten")
        for path in (args.candidate, args.reference, args.label_index):
            if not path.is_file():
                raise cli.InputError(f"missing {path}")
        report = build_decision(args.candidate, args.reference, args.label_index, args.split_file, args.repo)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        publish_no_clobber(args.out, (json.dumps(report, indent=1, sort_keys=True) + "\n").encode("utf-8"))
        lo, hi = report["diff_auroc_ci95"]
        print(f"val AUROC: 8B {report['candidate']['auroc']:.4f}, 4B {report['reference']['auroc']:.4f}; "
              f"8B - 4B {report['diff_auroc']:+.4f} [{lo:+.4f}, {hi:+.4f}] "
              f"({report['n_attack_clusters']} attack clusters, {RESAMPLES} resamples)")
        print(f"gates: AUROC >= {MIN_AUROC}: {report['auroc_gate']}; CI lower bound > 0: {report['ci_gate']}")
        print(f"decision: {'SWITCH to 8B' if report['switch'] else 'KEEP 4B'} (teacher = {report['teacher']})")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
