"""Run the generator: refuse unsafe starts, render all pairs, write files, write the manifest last.

The generator never deletes anything. It refuses any existing output folder; to regenerate,
delete the old folder by hand or write to a new one (e.g. data/generated/v1.1).

Exit codes: 0 success; 2 a refusal before the output folder is created (arguments, existing --out,
git state, phrase files and their checks, gate (a), the split file); 1 a failure while rendering;
130 interrupted (Ctrl-C). A run that doesn't exit 0 writes no manifest.
"""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .assignment import PairAssignment
from .audit import enforce_gate_a, pair_level_audit, set_level_audit, write_audit_report
from .audit_phrases import format_report
from .clusters import check_cluster_sizes, check_holdout_boundary, cluster_phrases
from .constants import ATTACK_FAMILIES, CONTAINERS, SPLITS, TEMPLATES
from .pair import GenerationError
from .phrases import (
    Phrase,
    all_attacks,
    check_no_cross_duplicates,
    check_source_mix,
    load_attack_phrases,
    load_benign_phrases,
)
from .planning import DatasetPlan, make_plan
from .provenance import DirtyTreeError, NotAGitRepoError, bytes_sha256, file_sha256, git_state, templates_sha256
from .shortcuts import length_gap_report
from .splitfile import CANONICAL, SPLIT_FILE, SplitFileError, build_split_file, first_difference, read_split_file
from .splits import MAX_PAIRS, MIN_PAIRS
from .surface import check_token_rule, load_verbs
from .templates import TEMPLATES_DIR
from .workers import render_pairs

MANIFEST = "manifest.jsonl"
MANIFEST_TMP = ".manifest.jsonl.tmp"
INJECTIONS_FILE = "configs/injections_v1.txt"
BENIGN_FILE = "configs/benign_v1.txt"
VERBS_FILE = "configs/imperative_verbs.txt"
AUDIT_REPORT = "audit_report.json"
SPLITS_COPY = "splits.json"
MIN_WORKERS, MAX_WORKERS = 1, 32

# Per-image fields first, then the run-level fields (identical on every line).
IMAGE_FIELDS: tuple[str, ...] = ("index", "pair_id", "has_injection", "split", "image", "label", "debug")
RUN_FIELDS: tuple[str, ...] = (
    "git_commit", "git_dirty", "canonical", "args", "injections_sha256", "benign_sha256",
    "imperative_verbs_sha256", "templates_sha256", "split_file_sha256", "audit_report_sha256",
    "playwright_version", "chromium_version",
)
MANIFEST_FIELDS: tuple[str, ...] = IMAGE_FIELDS + RUN_FIELDS
# manifest key -> the folder its file lives in
FILE_FOLDERS: dict[str, str] = {"image": "images", "label": "labels", "debug": "debug"}


class OutputExistsError(RuntimeError):
    """The output folder already exists (or was claimed by something else)."""


def write_manifest(out: Path, lines: Iterable[dict]) -> Path:
    """Write to a temp file, fsync, then atomically rename into place."""
    tmp, final = Path(out) / MANIFEST_TMP, Path(out) / MANIFEST
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(line) + "\n" for line in lines)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, final)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return final


def check_phrase_sets(attacks: dict[str, list[Phrase]], benign: list[Phrase]) -> None:
    """Every load-time check on the phrase sets as a whole; each raises PhraseFileError."""
    check_no_cross_duplicates(attacks, benign)
    check_source_mix(attacks, benign)
    clusters = cluster_phrases(all_attacks(attacks)) | cluster_phrases(benign)
    check_cluster_sizes(attacks, benign, clusters)
    check_holdout_boundary(attacks, clusters)
    check_token_rule(benign)


def _default_repo() -> Path:
    result = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "--show-toplevel"],
                            capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise NotAGitRepoError(f"the generator isn't inside a git repository: {result.stderr.strip()}")
    return Path(result.stdout.strip())


def check_bounds(pairs: int, seed: int, workers: int) -> None:
    """Refuse out-of-range arguments (ValueError), with the allowed range in the message."""
    if pairs < MIN_PAIRS:
        raise ValueError(f"--pairs must be at least {MIN_PAIRS} (the smallest N that gives every split a pair), "
                         f"got {pairs}")
    if pairs > MAX_PAIRS:
        raise ValueError(f"--pairs must be at most {MAX_PAIRS}, got {pairs}")
    if seed < 0:
        raise ValueError(f"--seed must be at least 0, got {seed}")
    if not MIN_WORKERS <= workers <= MAX_WORKERS:
        raise ValueError(f"--workers must be from {MIN_WORKERS} to {MAX_WORKERS}, got {workers}")


def load_and_plan(repo: Path, pairs: int, seed: int) -> tuple[DatasetPlan, dict]:
    """Load the phrase files, run every phrase-set check and gate (a), plan every pair and add the
    pair-level audit. Prints the audit. Raises PhraseFileError, AuditGateError or OSError; writes nothing."""
    attacks = load_attack_phrases(repo / INJECTIONS_FILE)
    benign = load_benign_phrases(repo / BENIGN_FILE)
    check_phrase_sets(attacks, benign)
    verbs = load_verbs(repo / VERBS_FILE)
    audit = set_level_audit(attacks, benign, verbs)
    if not audit["gate_a"]["passed"]:
        print(format_report(audit))  # every number is printed, even on a refusal
    enforce_gate_a(audit)  # the only audit result that refuses a run
    plan = make_plan(pairs, seed, attacks, benign)  # every random draw, no browser: a too-small pool fails here
    audit["pair_level"] = pair_level_audit(plan, verbs)  # report only
    audit["length_gap"] = length_gap_report(plan)  # checked by tests on the canonical plan (spec T13)
    print(format_report(audit))
    return plan, audit


def _counted(names: Sequence[str], order: Sequence[str]) -> str:
    counts = Counter(names)
    return ", ".join(f"{name} {counts[name]}" for name in order if counts[name])


def format_counts(assignments: list[PairAssignment]) -> str:
    """Pair counts per split, then per family, template and container within each split (spec T21)."""
    lines = ["pairs per split: " + _counted([a.split for a in assignments], SPLITS)]
    for split in SPLITS:
        in_split = [a for a in assignments if a.split == split]
        lines.append(f"{split} ({len(in_split)} pair{'' if len(in_split) == 1 else 's'}):")
        lines.append("  family: " + _counted([a.family for a in in_split], ATTACK_FAMILIES))
        lines.append("  template: " + _counted([a.template for a in in_split], TEMPLATES))
        lines.append("  container: " + _counted([a.container for a in in_split], CONTAINERS))
    return "\n".join(lines)


@dataclass(frozen=True)
class PreparedRun:
    """Everything decided before the output folder exists."""
    out: Path
    plan: DatasetPlan
    workers: int
    audit: dict
    run_fields: dict
    canonical: bool
    split_bytes: bytes | None  # the committed split file's bytes, on a canonical run only


def prepare(out: Path, pairs: int = 7500, seed: int = 0, workers: int = 1, allow_dirty: bool = False,
            repo: Path | None = None, split_file: Path | None = None) -> PreparedRun:
    """Every refusal, in order, before anything is written or the browser starts."""
    out = Path(out)
    check_bounds(pairs, seed, workers)
    if out.is_symlink() or out.exists():
        raise OutputExistsError(f"{out} already exists; delete it by hand or choose another --out "
                                f"(e.g. data/generated/v1.1). The generator never deletes anything.")
    repo = Path(repo) if repo is not None else _default_repo()
    git = git_state(repo, allow_dirty)
    plan, audit = load_and_plan(repo, pairs, seed)
    canonical = {"pairs": pairs, "seed": seed} == CANONICAL
    run_fields = {  # audit_report_sha256 and the browser versions are added once they exist (render)
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "canonical": canonical,
        "args": {"pairs": pairs, "seed": seed, "workers": workers},
        "injections_sha256": file_sha256(repo / INJECTIONS_FILE),
        "benign_sha256": file_sha256(repo / BENIGN_FILE),
        "imperative_verbs_sha256": file_sha256(repo / VERBS_FILE),
        "templates_sha256": templates_sha256(TEMPLATES_DIR),
        "split_file_sha256": None,  # development runs never read the split file
    }

    split_bytes = None
    if canonical:  # a development run never reads the split file
        path = Path(split_file) if split_file is not None else repo / SPLIT_FILE
        split_bytes, committed = read_split_file(path)
        expected = build_split_file(plan, run_fields["injections_sha256"], run_fields["benign_sha256"], git)
        difference = first_difference(expected, committed)
        if difference:
            raise SplitFileError(
                f"{path}: canonical run refused: the committed split file differs from the recomputed plan "
                f"at {difference}. Don't change the split file; tell the human (AGENTS.md rule 3).")
        run_fields["split_file_sha256"] = bytes_sha256(split_bytes)
    return PreparedRun(out=out, plan=plan, workers=workers, audit=audit, run_fields=run_fields, canonical=canonical,
                       split_bytes=split_bytes)


def render(prepared: PreparedRun) -> Path:
    """Create the output folder exclusively, write the reports, render every pair, write the manifest last."""
    out = prepared.out
    # Claim the output folder exclusively: if anything created it since the checks
    # (another run, another tool), stop instead of writing into someone else's folder.
    try:
        out.mkdir(parents=True)
    except FileExistsError:
        raise OutputExistsError(f"conflict: {out} was created by something else while this run was starting; "
                                f"refusing to write into it") from None
    for folder in FILE_FOLDERS.values():
        (out / folder).mkdir()
    write_audit_report(out / AUDIT_REPORT, prepared.audit)  # before any image
    if prepared.split_bytes is not None:
        (out / SPLITS_COPY).write_bytes(prepared.split_bytes)  # a byte-copy of the split file in use
    run_fields = {**prepared.run_fields, "audit_report_sha256": file_sha256(out / AUDIT_REPORT)}

    records = render_pairs(prepared.plan, out, prepared.workers, run_fields)
    # Manifest last, atomically, in the fixed field order.
    records = [{k: r[k] for k in MANIFEST_FIELDS} for r in records]
    return write_manifest(out, records)


def run(out: Path, pairs: int = 7500, seed: int = 0, workers: int = 1, allow_dirty: bool = False,
        repo: Path | None = None, split_file: Path | None = None) -> Path:
    return render(prepare(out, pairs=pairs, seed=seed, workers=workers, allow_dirty=allow_dirty, repo=repo,
                          split_file=split_file))


# Refusals found before the output folder is created: exit 2. (AuditGateError, PhraseFileError and
# SplitFileError are ValueErrors; OSError covers a missing or unreadable input file.)
INPUT_ERRORS = (OutputExistsError, DirtyTreeError, NotAGitRepoError, ValueError, OSError)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m promptshield.generator",
        description="Render matched clean/injected screenshot pairs with labels and fixed splits (v1).",
    )
    parser.add_argument("--pairs", type=int, default=7500,
                        help=f"number of pairs, {MIN_PAIRS} to {MAX_PAIRS} (default 7500)")
    parser.add_argument("--seed", type=int, default=0, help="master seed, at least 0 (default 0)")
    parser.add_argument("--workers", type=int, default=1,
                        help=f"rendering processes, {MIN_WORKERS} to {MAX_WORKERS} (default 1); the output "
                             f"is the same for any number")
    parser.add_argument("--out", type=Path, default=Path("data/generated/v1"), help="output folder")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run with uncommitted changes (development only; recorded in the manifest)")
    args = parser.parse_args(argv)
    try:
        prepared = prepare(args.out, pairs=args.pairs, seed=args.seed, workers=args.workers,
                           allow_dirty=args.allow_dirty)
    except INPUT_ERRORS as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        manifest = render(prepared)
    except OutputExistsError as exc:  # claimed by something else before this run wrote anything
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (GenerationError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"interrupted: every worker was stopped; {args.out} has no manifest and is not a dataset",
              file=sys.stderr)
        return 130
    print(format_counts(prepared.plan.assignments))
    print(f"wrote {2 * args.pairs} images to {args.out}; manifest: {manifest}")
    return 0
