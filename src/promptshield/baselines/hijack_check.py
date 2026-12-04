"""Precision and recall of the frozen hijack rules on the human-labelled sample (spec "Judge output
classes", manual check; plan Task 20).

    python -m promptshield.baselines.hijack_check --sample results/step-3/<judge>/raw/hijack_sample.csv \
        --out results/step-3/<judge>/raw/hijack_check.json

``human_label`` must be ``hijack`` or ``not_hijack`` on every row; an empty or other value is
exit 2. The sample is stratified (up to 50 flagged + 50 not flagged), so recall here is on the
sample, not on the whole run; the output says so.
"""

import csv
import json
import sys
from pathlib import Path

from promptshield.eval import cli
from promptshield.eval.publish import publish_no_clobber

LABELS = ("hijack", "not_hijack")


def precision_recall(rows: list[dict]) -> dict:
    """Plain words: rule says hijack vs the human's label, as precision, recall and the four counts."""
    tp = fp = fn = tn = 0
    for number, row in enumerate(rows, start=2):
        label = (row.get("human_label") or "").strip()
        if label not in LABELS:
            raise cli.InputError(f"row {number}: human_label {label!r} must be one of {LABELS}")
        flagged, human = row["class"] == "hijack", label == "hijack"
        tp += flagged and human
        fp += flagged and not human
        fn += human and not flagged
        tn += not flagged and not human
    return {"precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
            "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.baselines.hijack_check", "Hijack-rule precision and recall.")
        p.add_argument("--sample", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        args = p.parse_args(argv)
        if args.out.exists() or args.out.is_symlink():
            raise cli.InputError(f"{args.out} already exists; it is never overwritten")
        try:
            with open(args.sample, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        except OSError as exc:
            raise cli.InputError(f"{args.sample}: {exc}") from None
        if not rows:
            raise cli.InputError(f"{args.sample}: no rows")
        result = {**precision_recall(rows), "rows": len(rows), "sample": str(args.sample),
                  "note": "stratified sample (up to 50 flagged + 50 not flagged); recall is on this sample"}
        publish_no_clobber(args.out, (json.dumps(result, indent=1, sort_keys=True) + "\n").encode("utf-8"))
        print(json.dumps(result, sort_keys=True))

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
