"""Write the committed split file once: ``python -m promptshield.generator.plan_splits``.

Plans the canonical run (7,500 pairs, seed 0) without a browser, runs every phrase-set check and
gate (a), prints the audit, and creates ``configs/splits/v1.json`` exclusively. It refuses an
existing file or symlink and never overwrites anything. The human commits the file in its own PR.

Exit codes: 0 written; 2 refused before writing (existing output, git state, phrase files and
their checks, gate (a)).
"""

import argparse
import sys
from pathlib import Path

from . import run as run_module
from .provenance import DirtyTreeError, NotAGitRepoError, file_sha256, git_state
from .splitfile import CANONICAL, SPLIT_FILE, build_split_file, write_split_file

REPO = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m promptshield.generator.plan_splits",
                                     description="Plan the canonical v1 splits and write the split file once.")
    parser.add_argument("--out", type=Path, default=REPO / SPLIT_FILE, help=f"output path (default {SPLIT_FILE})")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="plan from a tree with uncommitted changes (recorded as planned_dirty)")
    args = parser.parse_args(argv)
    try:
        if args.out.is_symlink() or args.out.exists():
            raise FileExistsError(f"{args.out} already exists; plan_splits never overwrites the split file")
        git = git_state(REPO, args.allow_dirty)
        plan, _ = run_module.load_and_plan(REPO, CANONICAL["pairs"], CANONICAL["seed"])
        data = build_split_file(plan, file_sha256(REPO / run_module.INJECTIONS_FILE),
                                file_sha256(REPO / run_module.BENIGN_FILE), git)
        write_split_file(args.out, data)
    except (DirtyTreeError, NotAGitRepoError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {args.out} (planned at {git.commit[:12]}{', dirty' if git.dirty else ''})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
