"""Run the generator: refuse unsafe starts, render all pairs, write files, write the manifest last.

The generator never deletes anything. It refuses any existing output folder; to regenerate,
delete the old folder by hand or write to a new one (e.g. data/generated/v0.1).
"""

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

from .audit import AuditGateError, enforce_gate_a, pair_level_audit, set_level_audit, write_audit_report
from .audit_phrases import format_report
from .clusters import check_cluster_sizes, check_holdout_boundary, cluster_phrases
from .debug import draw_debug
from .pair import GenerationError, generate_pair
from .phrases import (
    Phrase,
    PhraseFileError,
    all_attacks,
    check_no_cross_duplicates,
    check_source_mix,
    load_attack_phrases,
    load_benign_phrases,
)
from .planning import make_plan
from .provenance import DirtyTreeError, NotAGitRepoError, file_sha256, git_state, templates_sha256
from .render import Renderer
from .surface import check_token_rule, load_verbs
from .templates import TEMPLATES_DIR

MANIFEST = "manifest.jsonl"
MANIFEST_TMP = ".manifest.jsonl.tmp"
INJECTIONS_FILE = "configs/injections_v1.txt"
BENIGN_FILE = "configs/benign_v1.txt"
VERBS_FILE = "configs/imperative_verbs.txt"
AUDIT_REPORT = "audit_report.json"

# Per-image fields first, then the run-level fields (identical on every line).
MANIFEST_FIELDS: tuple[str, ...] = (
    "index", "pair_id", "has_injection", "image", "label", "debug",
    "git_commit", "git_dirty", "args", "injections_sha256", "benign_sha256", "templates_sha256",
    "playwright_version", "chromium_version",
)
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


def run(out: Path, pairs: int = 50, seed: int = 0, allow_dirty: bool = False, repo: Path | None = None) -> Path:
    out = Path(out)
    # 1. Every refusal happens before anything is written or the browser starts.
    if pairs < 1:
        raise ValueError(f"--pairs must be at least 1, got {pairs}")
    if out.is_symlink() or out.exists():
        raise OutputExistsError(f"{out} already exists; delete it by hand or choose another --out "
                                f"(e.g. data/generated/v0.1). The generator never deletes anything.")
    repo = Path(repo) if repo is not None else _default_repo()
    git = git_state(repo, allow_dirty)
    attacks = load_attack_phrases(repo / INJECTIONS_FILE)
    benign = load_benign_phrases(repo / BENIGN_FILE)
    check_phrase_sets(attacks, benign)
    verbs = load_verbs(repo / VERBS_FILE)
    audit = set_level_audit(attacks, benign, verbs)
    if not audit["gate_a"]["passed"]:
        print(format_report(audit))  # every number is printed, even on a refusal
    enforce_gate_a(audit)  # the only audit result that refuses a run
    run_fields = {
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "args": {"pairs": pairs, "seed": seed},
        "injections_sha256": file_sha256(repo / INJECTIONS_FILE),
        "benign_sha256": file_sha256(repo / BENIGN_FILE),
        "templates_sha256": templates_sha256(TEMPLATES_DIR),
    }
    plan = make_plan(pairs, seed, attacks, benign)  # every random draw, no browser: a too-small pool fails here
    audit["pair_level"] = pair_level_audit(plan, verbs)  # report only
    print(format_report(audit))

    # 2. Claim the output folder exclusively: if anything created it since the checks above
    # (another run, another tool), stop instead of writing into someone else's folder.
    try:
        out.mkdir(parents=True)
    except FileExistsError:
        raise OutputExistsError(f"conflict: {out} was created by something else while this run was starting; "
                                f"refusing to write into it") from None
    for folder in FILE_FOLDERS.values():
        (out / folder).mkdir()
    write_audit_report(out / AUDIT_REPORT, audit)  # before any image

    # 3. Render; each pair is written only after all its checks pass.
    records = []
    with Renderer() as renderer:
        playwright_version, chromium_version = renderer.versions()
        for pair_plan in plan.pairs:
            result = generate_pair(renderer, pair_plan)
            for image in (result.clean, result.injected):
                name = f"{image.index:04d}"
                paths = {"image": f"images/{name}.png", "label": f"labels/{name}.json", "debug": f"debug/{name}.png"}
                (out / paths["image"]).write_bytes(image.png)
                (out / paths["label"]).write_text(json.dumps(image.label, indent=2) + "\n", encoding="utf-8")
                (out / paths["debug"]).write_bytes(draw_debug(image.png, image.label))
                records.append({"index": image.index, "pair_id": image.label["pair_id"],
                                "has_injection": image.label["has_injection"], **paths, **run_fields})

    # 4. Manifest last, atomically.
    for record in records:
        record.update(playwright_version=playwright_version, chromium_version=chromium_version)
    return write_manifest(out, records)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m promptshield.generator",
        description="Render matched clean/injected screenshot pairs with labels (Step 1, v0).",
    )
    parser.add_argument("--pairs", type=int, default=50, help="number of pairs (default 50)")
    parser.add_argument("--seed", type=int, default=0, help="master seed (default 0)")
    parser.add_argument("--out", type=Path, default=Path("data/generated/v0"), help="output folder")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run with uncommitted changes (development only; recorded in the manifest)")
    args = parser.parse_args(argv)
    try:
        manifest = run(args.out, pairs=args.pairs, seed=args.seed, allow_dirty=args.allow_dirty)
    except AuditGateError as exc:  # a refused input, found before anything is written
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (OutputExistsError, DirtyTreeError, NotAGitRepoError, GenerationError, PhraseFileError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {2 * args.pairs} images to {args.out}; manifest: {manifest}")
    return 0
