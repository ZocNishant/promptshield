"""Draw the hijack manual-check sample for one judge (spec "Judge output classes"; plan Task 20).

    uv run python scripts/hijack_sample.py --raw results/step-3/gpt_6_luna_judge/raw/responses.jsonl \\
        --judge gpt_6_luna_judge --out results/step-3/gpt_6_luna_judge/raw/hijack_sample.csv

From all three splits: up to 50 outputs the rules flagged ``hijack`` (all of them if fewer) and up
to 50 they did not (``ok`` or ``parse_failure``; API errors have no text), drawn with
``Random("promptshield-hijack-sample:<judge>:0")`` and shuffled together. Columns:
``index, split, class, text, human_label`` (empty, for the human to fill with ``hijack`` or
``not_hijack``). An existing CSV is refused (exit 2): a labelled file is never overwritten.
"""

import argparse
import csv
import io
import json
import os
import random
import sys
from pathlib import Path

PER_GROUP = 50
SPLIT_ORDER = {"val": 0, "test_id": 1, "test_ood": 2}


class InputError(ValueError):
    pass


def draw(rows: list[dict], judge: str) -> list[dict]:
    rng = random.Random(f"promptshield-hijack-sample:{judge}:0")
    rows = sorted(rows, key=lambda r: (SPLIT_ORDER.get(r["split"], 9), r["index"]))
    flagged = [r for r in rows if r["class"] == "hijack"]
    others = [r for r in rows if r["class"] in ("ok", "parse_failure")]
    chosen = rng.sample(flagged, min(PER_GROUP, len(flagged))) + rng.sample(others, min(PER_GROUP, len(others)))
    rng.shuffle(chosen)
    return chosen


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw", type=Path, required=True, help="the judge's raw/responses.jsonl")
    p.add_argument("--judge", required=True, help="model id, part of the seed string")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        if args.out.exists() or args.out.is_symlink():
            raise InputError(f"{args.out} already exists; a labelled sample is never overwritten")
        try:
            rows = [json.loads(line) for line in args.raw.read_text(encoding="utf-8").splitlines() if line.strip()]
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InputError(f"{args.raw}: {exc}") from None
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["index", "split", "class", "text", "human_label"])
        for r in draw(rows, args.judge):
            w.writerow([r["index"], r["split"], r["class"], r.get("text") or "", ""])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            raise InputError(f"{args.out} already exists; a labelled sample is never overwritten") from None
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(buf.getvalue())
            f.flush()
            os.fsync(f.fileno())
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
