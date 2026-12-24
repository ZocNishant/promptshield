"""Hash manifests for Phase 2 data (follow-up issue 1).

A manifest is one JSON file: a header (source, pinned revision, what was hashed) and a ``files`` list
sorted by path, each with ``path``, ``size``, ``sha256`` and ``git_blob`` (the git blob SHA-1, which the
Hub and GitHub publish for every file, so a copy fetched later can be checked against either hash).
``sha256`` may be ``null`` only in a manifest built from Hub metadata without downloading, for a file
that is not stored in LFS; such a file is checked by ``git_blob``.

Manifests are written once: temp file, fsync, then a hard link to the final name, so an existing
manifest is never replaced (exit 2 from the CLIs).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

CHUNK = 1 << 20


class ManifestError(Exception):
    """A refused input or a hash mismatch. CLIs turn it into exit 2."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """The id git gives this file's content: sha1(b"blob <size>\\0" + content)."""
    size = path.stat().st_size
    digest = hashlib.sha1(f"blob {size}\0".encode())
    with open(path, "rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def file_entry(root: Path, path: Path) -> dict:
    if path.is_symlink():
        raise ManifestError(f"symlink refused: {path}")
    return {
        "path": path.relative_to(root).as_posix(),
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
        "git_blob": git_blob_sha1(path),
    }


def scan(root: Path, prefixes: list[str] | None = None) -> list[dict]:
    """Every regular file under ``root`` (only under ``prefixes`` if given), sorted by path. Skips ``.git``."""
    root = Path(root)
    if not root.is_dir():
        raise ManifestError(f"not a folder: {root}")
    entries = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if rel == ".git" or rel.startswith(".git/") or "/.git/" in rel:
            continue
        if prefixes is not None and not any(rel.startswith(p) for p in prefixes):
            continue
        if path.is_symlink():
            raise ManifestError(f"symlink refused: {path}")
        if path.is_file():
            entries.append(file_entry(root, path))
    entries.sort(key=lambda e: e["path"])
    return entries


def check_entries(entries: list[dict]) -> None:
    seen = set()
    for entry in entries:
        if entry["path"] in seen:
            raise ManifestError(f"duplicate path in manifest: {entry['path']}")
        seen.add(entry["path"])
    if [e["path"] for e in entries] != sorted(seen):
        raise ManifestError("manifest files are not sorted by path")


def manifest_bytes(header: dict, entries: list[dict]) -> bytes:
    """The exact bytes ``write_manifest`` writes for ``header`` and ``entries``."""
    check_entries(entries)
    if "files" in header:
        raise ManifestError("header may not hold 'files'")
    body = dict(header)
    body["n_files"] = len(entries)
    body["total_bytes"] = sum(e["size"] for e in entries)
    body["files"] = entries
    return (json.dumps(body, indent=1, sort_keys=False, ensure_ascii=False) + "\n").encode("utf-8")


def write_manifest(out: Path, header: dict, entries: list[dict]) -> str:
    """Write ``out`` once (never replaced) and return its SHA-256."""
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise ManifestError(f"refusing to overwrite {out}; delete it by hand to rebuild")
    data = manifest_bytes(header, entries)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, out)
        except FileExistsError as exc:
            raise ManifestError(f"refusing to overwrite {out}; it appeared while writing") from exc
    finally:
        os.unlink(tmp)
    return hashlib.sha256(data).hexdigest()


def _well_formed(entry: dict) -> bool:
    """A path, and a SHA-256 or (``null``, only for a file that has a git blob id instead)."""
    sha = entry["sha256"]
    return isinstance(entry["path"], str) and (isinstance(sha, str) or
                                               (sha is None and isinstance(entry.get("git_blob"), str)))


def read_manifest(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ManifestError(f"manifest not found: {path}")
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
        if bad := [n for n, e in enumerate(body["files"]) if not _well_formed(e)]:
            raise ManifestError(f"{path}: entry {bad[0]} has a malformed path or sha256")
        check_entries(body["files"])
    except (ValueError, KeyError, TypeError) as exc:
        raise ManifestError(f"{path} is not a manifest: {type(exc).__name__}: {exc}") from exc
    if body.get("n_files") != len(body["files"]):
        raise ManifestError(f"{path}: n_files does not match the files list")
    return body


def verify(root: Path, manifest: dict, *, only: set[str] | None = None, exact: bool = True) -> int:
    """Check files under ``root`` against ``manifest``; return how many were checked.

    ``only``: check just these paths (they must all be in the manifest), e.g. the files a later issue
    fetched. ``exact``: with ``only`` unset, also refuse files under ``root`` that the manifest lacks.
    """
    root = Path(root)
    by_path = {e["path"]: e for e in manifest["files"]}
    wanted = set(by_path) if only is None else set(only)
    missing_from_manifest = wanted - set(by_path)
    if missing_from_manifest:
        raise ManifestError(f"not in the manifest: {sorted(missing_from_manifest)[:5]}")
    for rel in sorted(wanted):
        entry = by_path[rel]
        path = root / rel
        if path.is_symlink():
            raise ManifestError(f"symlink refused: {path}")
        if not path.is_file():
            raise ManifestError(f"missing file: {path}")
        if path.stat().st_size != entry["size"]:
            raise ManifestError(f"size mismatch: {rel}")
        if entry.get("sha256") is not None and sha256_file(path) != entry["sha256"]:
            raise ManifestError(f"sha256 mismatch: {rel}")
        if entry.get("git_blob") is not None and git_blob_sha1(path) != entry["git_blob"]:
            raise ManifestError(f"git blob mismatch: {rel}")
    if only is None and exact:
        prefixes = manifest.get("prefixes")
        extra = {e["path"] for e in _paths_only(root, prefixes)} - set(by_path)
        if extra:
            raise ManifestError(f"files not in the manifest: {sorted(extra)[:5]}")
    return len(wanted)


def _paths_only(root: Path, prefixes: list[str] | None) -> list[dict]:
    out = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if rel == ".git" or rel.startswith(".git/") or "/.git/" in rel:
            continue
        if prefixes is not None and not any(rel.startswith(p) for p in prefixes):
            continue
        if path.is_file() or path.is_symlink():
            out.append({"path": rel})
    return out
