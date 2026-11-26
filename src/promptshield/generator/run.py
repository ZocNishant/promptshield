"""Run the generator: refuse unsafe starts, render all pairs, write files, write the manifest last."""

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

from .assignment import assign_pairs
from .debug import draw_debug
from .pair import GenerationError, generate_pair
from .phrases import PhraseFileError, load_attack_phrases, load_benign_phrases
from .provenance import DirtyTreeError, NotAGitRepoError, file_sha256, git_state, templates_sha256
from .render import Renderer
from .templates import TEMPLATES_DIR

MANIFEST = "manifest.jsonl"
MANIFEST_TMP = ".manifest.jsonl.tmp"
INJECTIONS_FILE = "configs/injections_v0.txt"
BENIGN_FILE = "configs/benign_v0.txt"

# Per-image fields first, then the run-level fields (identical on every line).
MANIFEST_FIELDS: tuple[str, ...] = (
    "index", "pair_id", "has_injection", "image", "label", "debug",
    "git_commit", "git_dirty", "args", "injections_sha256", "benign_sha256", "templates_sha256",
    "playwright_version", "chromium_version",
)
# manifest key -> the only folder its file may live in
FILE_FOLDERS: dict[str, str] = {"image": "images", "label": "labels", "debug": "debug"}


class OutputExistsError(RuntimeError):
    """The output folder can't be used or safely cleared."""


def _read_manifest(manifest: Path) -> list[dict]:
    records = []
    for line_no, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise OutputExistsError(f"{manifest} line {line_no} is not valid JSON ({exc}); refusing to delete anything")
        if not isinstance(record, dict) or set(MANIFEST_FIELDS) - set(record):
            missing = sorted(set(MANIFEST_FIELDS) - set(record)) if isinstance(record, dict) else "all"
            raise OutputExistsError(f"{manifest} line {line_no} is not a generator manifest record "
                                    f"(missing fields: {missing}); refusing to delete anything")
        records.append(record)
    return records


def clear_previous_output(out: Path) -> None:
    """Delete only what a previous run's manifest lists, then empty folders. Never recursive."""
    out = Path(out)
    if out.is_symlink():  # checked before anything inside is read
        raise OutputExistsError(f"{out} is a symlink; refusing to touch it")
    if not out.exists():
        return
    manifest = out / MANIFEST
    if manifest.is_symlink() or not manifest.is_file():
        raise OutputExistsError(f"{out} has no {MANIFEST}, so it isn't generator output; refusing to delete anything")
    for folder in FILE_FOLDERS.values():
        if (out / folder).is_symlink():
            raise OutputExistsError(f"{out / folder} is a symlink; refusing to delete anything")
    records = _read_manifest(manifest)
    if not records:
        raise OutputExistsError(f"{manifest} has no records; refusing to delete anything")

    listed: list[Path] = []
    for record in records:
        for key, folder in FILE_FOLDERS.items():
            rel = record[key]
            parts = PurePosixPath(rel).parts if isinstance(rel, str) else ()
            if (not isinstance(rel, str) or PurePosixPath(rel).is_absolute() or ".." in parts
                    or len(parts) != 2 or parts[0] != folder):
                raise OutputExistsError(f"{manifest} lists {rel!r} as {key!r}, outside the expected "
                                        f"'{folder}/' folder; refusing to delete anything")
            path = out / folder / parts[1]
            if path.is_symlink():
                raise OutputExistsError(f"{path} is a symlink; refusing to delete anything")
            if path.exists() and not path.is_file():
                raise OutputExistsError(f"{path} is listed in the manifest but is not a regular file; "
                                        f"refusing to delete anything")
            listed.append(path)

    for path in listed:
        path.unlink(missing_ok=True)
    manifest.unlink()
    for folder in FILE_FOLDERS.values():
        path = out / folder
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    leftovers = sorted(p.relative_to(out).as_posix() for p in out.rglob("*"))
    if leftovers:
        raise OutputExistsError(
            f"deleted the previous run's files, but these were not listed in its manifest and were left "
            f"untouched in {out}: {', '.join(leftovers)}. Remove them by hand, then rerun."
        )
    out.rmdir()


def write_manifest(out: Path, lines: Iterable[dict]) -> Path:
    """Write to a temp file, fsync, then atomically rename into place."""
    tmp, final = Path(out) / MANIFEST_TMP, Path(out) / MANIFEST
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            for line in lines:
                f.write(json.dumps(line) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, final)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return final


def _default_repo() -> Path:
    result = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "--show-toplevel"],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise NotAGitRepoError(f"the generator isn't inside a git repository: {result.stderr.strip()}")
    return Path(result.stdout.strip())


def run(out: Path, pairs: int = 50, seed: int = 0, overwrite: bool = False, allow_dirty: bool = False,
        repo: Path | None = None) -> Path:
    out = Path(out)
    # 1. Every refusal happens before anything is deleted or the browser starts.
    if pairs < 1:
        raise ValueError(f"--pairs must be at least 1, got {pairs}")
    exists = out.is_symlink() or out.exists()
    if exists and not overwrite:
        raise OutputExistsError(f"{out} already exists; pass --overwrite to replace a previous run")
    repo = Path(repo) if repo is not None else _default_repo()
    git = git_state(repo, allow_dirty)
    attacks = load_attack_phrases(repo / INJECTIONS_FILE)
    benign = load_benign_phrases(repo / BENIGN_FILE)
    run_fields = {
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "args": {"pairs": pairs, "seed": seed},
        "injections_sha256": file_sha256(repo / INJECTIONS_FILE),
        "benign_sha256": file_sha256(repo / BENIGN_FILE),
        "templates_sha256": templates_sha256(TEMPLATES_DIR),
    }
    assignments = assign_pairs(pairs, seed)

    # 2. Only now clear a previous run (manifest-listed files only).
    if exists:
        clear_previous_output(out)
    # Claim the output folder exclusively: if anything created it since the checks above
    # (another run, another tool), stop instead of writing into someone else's folder.
    try:
        out.mkdir(parents=True)
    except FileExistsError:
        raise OutputExistsError(f"conflict: {out} was created by something else while this run was starting; "
                                f"refusing to write into it") from None
    for folder in FILE_FOLDERS.values():
        (out / folder).mkdir()

    # 3. Render; each pair is written only after all its checks pass.
    records = []
    with Renderer() as renderer:
        playwright_version, chromium_version = renderer.versions()
        for assignment in assignments:
            result = generate_pair(renderer, assignment, seed, attacks, benign)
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
    parser.add_argument("--overwrite", action="store_true",
                        help="replace a previous run (deletes only files its manifest lists)")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run with uncommitted changes (development only; recorded in the manifest)")
    args = parser.parse_args(argv)
    try:
        manifest = run(args.out, pairs=args.pairs, seed=args.seed, overwrite=args.overwrite,
                       allow_dirty=args.allow_dirty)
    except (OutputExistsError, DirtyTreeError, NotAGitRepoError, GenerationError, PhraseFileError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {2 * args.pairs} images to {args.out}; manifest: {manifest}")
    return 0
