"""Copy a judge cache between Colab's local disk and Google Drive, never hiding a difference.

    python3 scripts/cache_sync.py restore --drive DRIVE_CACHE --local LOCAL_CACHE
    python3 scripts/cache_sync.py backup  --local LOCAL_CACHE --drive DRIVE_CACHE [--with-manifest]

The cache runs on local disk because Drive's FUSE mount refuses hard links, which no-clobber
publishing needs (DECISIONS 2026-12-04). Only cache entries (``NNNNN.json``) are copied, plus
``manifest.json`` on the final ``backup --with-manifest``. Never copied: the lock, temp files and
anything else; a restore never brings a manifest back (a finished cache is not resumed).

**Assumption: one sync writer per Drive cache folder** (the notebook runs one background copy and
stops it before the final copy). Drive has no atomic no-replace rename, so the "is the target
there?" check and the rename are two steps; with two writers at once, a file landing between
them could be replaced. Concurrent-writer safety is issue #30.

A file present on both sides is compared byte for byte:

- identical: nothing to do;
- different: reported and not written to (exit 3), with the exact repair commands: move both
  copies aside into ``<drive cache>_conflicts/``, so the image is scored again on the next run.

A new file is written to a hidden temp name next to the target, fsynced, then renamed if the
target doesn't exist (checked just before the rename; see the assumption above); an existing
target is compared instead. ``backup --with-manifest`` needs the local ``manifest.json`` (a
finished cache; exit 2 otherwise) and copies it only after every entry was copied or found
identical, so a manifest on Drive means every entry is there. It prints "backup complete" only
then. Exit codes: 0 done; 1 a copy failed (I/O); 2 bad arguments, a missing source folder or
missing manifest; 3 files differ.

Standard library only, so the background copy can run with the system ``python3``.
"""

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ENTRY_RE = re.compile(r"^\d{5}\.json$")  # the same pattern as promptshield.baselines.cache.ENTRY_RE (tested)
MANIFEST = "manifest.json"
CHUNK = 1 << 20


@dataclass
class Report:
    copied: list[str] = field(default_factory=list)
    identical: list[str] = field(default_factory=list)
    mismatched: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)


def _same_bytes(a: Path, b: Path) -> bool:
    if a.stat().st_size != b.stat().st_size:
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x, y = fa.read(CHUNK), fb.read(CHUNK)
            if x != y:
                return False
            if not x:
                return True


def _rename_no_clobber(src: Path, dst: Path) -> None:
    """Rename ``src`` to ``dst`` unless ``dst`` exists. Not atomic: the check and the rename are two
    steps (Drive has no atomic no-replace rename and no hard links), so this is safe only with a
    single sync writer per folder (issue #30)."""
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(str(dst))
    os.rename(src, dst)


def _copy_new(src: Path, dst: Path) -> None:
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.partial"
    try:
        with open(src, "rb") as fi, open(tmp, "xb") as fo:
            while chunk := fi.read(CHUNK):
                fo.write(chunk)
            fo.flush()
            os.fsync(fo.fileno())
        _rename_no_clobber(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)  # only our own temp file


def _entries(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.is_file() and ENTRY_RE.match(p.name))


def _sync_names(src: Path, dst: Path, names: list[str], report: Report) -> None:
    for name in names:
        a, b = src / name, dst / name
        try:
            if not (b.exists() or b.is_symlink()):
                try:
                    _copy_new(a, b)
                    report.copied.append(name)
                    continue
                except FileExistsError:
                    pass  # it appeared meanwhile: compare it like any existing file, don't write to it
            (report.identical if b.is_file() and _same_bytes(a, b) else report.mismatched).append(name)
        except OSError as exc:
            report.failed.append((name, f"{type(exc).__name__}: {exc}"))


def sync(src: Path, dst: Path, include_manifest: bool) -> Report:
    """Plain words: copy every entry missing at ``dst`` and compare every entry on both sides; then,
    if asked and only if every entry is copied or identical, the manifest, last."""
    report = Report()
    dst.mkdir(parents=True, exist_ok=True)
    _sync_names(src, dst, _entries(src), report)
    if include_manifest and not report.mismatched and not report.failed:
        _sync_names(src, dst, [MANIFEST], report)
    return report


def _repair(names: list[str], local: Path, drive: Path) -> str:
    conflicts = drive.parent / f"{drive.name}_conflicts"
    lines = [f"mkdir -p '{conflicts}'"]
    for name in names:
        stem = name.removesuffix(".json")
        lines.append(f"mv '{drive / name}' '{conflicts / (stem + '.drive.json')}'")
        lines.append(f"mv '{local / name}' '{conflicts / (stem + '.local.json')}'")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("restore", help="Drive -> local disk, entries only (resume a run)")
    r.add_argument("--drive", type=Path, required=True)
    r.add_argument("--local", type=Path, required=True)
    b = sub.add_parser("backup", help="local disk -> Drive")
    b.add_argument("--local", type=Path, required=True)
    b.add_argument("--drive", type=Path, required=True)
    b.add_argument("--with-manifest", action="store_true", help="the final backup: include manifest.json")
    args = p.parse_args(argv)

    src, dst = (args.drive, args.local) if args.command == "restore" else (args.local, args.drive)
    if not src.is_dir():
        print(f"error: {src} is not a folder", file=sys.stderr)
        return 2
    final = args.command == "backup" and args.with_manifest
    if final and not (src / MANIFEST).is_file():
        print(f"error: {src / MANIFEST} is missing: the run did not finish, so there is no finished cache to back "
              f"up\nthe cache backup to Drive is NOT complete", file=sys.stderr)
        return 2
    try:
        report = sync(src, dst, include_manifest=final)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        if args.command == "backup":
            print("the cache backup to Drive is NOT complete", file=sys.stderr)
        return 1
    print(f"{args.command} {src} -> {dst}: {len(report.copied)} copied, {len(report.identical)} identical, "
          f"{len(report.mismatched)} different, {len(report.failed)} failed")
    for name, error in report.failed:
        print(f"failed: {name}: {error}", file=sys.stderr)
    if report.mismatched:
        print(f"{len(report.mismatched)} file(s) differ between {args.local} and {args.drive}; neither copy was "
              f"written to: {', '.join(report.mismatched)}\n"
              f"Repair: move both copies aside (the images are then scored again on the next run), then re-run "
              f"this step:\n{_repair(report.mismatched, args.local, args.drive)}", file=sys.stderr)
    if report.failed or report.mismatched:
        if args.command == "backup":
            print("the cache backup to Drive is NOT complete", file=sys.stderr)
        return 3 if report.mismatched else 1
    if final and MANIFEST in report.copied + report.identical:
        print(f"backup complete: all {len(report.copied) + len(report.identical)} local files are on Drive, "
              f"byte-identical")
    return 0


if __name__ == "__main__":
    sys.exit(main())
