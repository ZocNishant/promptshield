"""Fetch Phase 2 benchmark data at pinned versions into a staging folder (follow-up issue 1).

Usage:
    uv run --group hf python -m promptshield.phase2.fetch wainjectbench --staging ~/promptshield-staging/phase2
    uv run --group hf python -m promptshield.phase2.fetch vpibench --staging ~/promptshield-staging/phase2
    uv run --group hf python -m promptshield.phase2.fetch browsesafepp-manifest --staging ~/promptshield-staging/phase2

Pins come from ``configs/phase2/sources.json``. The staging folder holds items that will later be
final-only, so it must be outside the repository (``data/`` included); the split builder (issue 5)
moves dev items to ``data/phase2/`` and final items to Drive, and the human deletes the staging folder.

- ``wainjectbench``: sparse git clone of ``data/image/`` at the pinned commit; every file's git blob id
  is checked against the commit's tree; writes ``wainjectbench.manifest.json``.
- ``vpibench``: Hub snapshot at the pinned revision; every file is checked against the Hub's hashes
  (LFS SHA-256, else the git blob id); writes ``vpibench.manifest.json``. The Hub client's download
  bookkeeping (``.cache/``) is moved out of the snapshot to ``vpibench.hf-cache/``, so the data root holds
  only dataset files and ``manifest.verify`` needs no exclusions.
- ``browsesafepp-manifest``: no bulk download (about 97 GB; DECISIONS 2026-12-20). Writes
  ``browsesafepp.manifest.json`` from the Hub's per-file metadata. Later issues fetch only the files
  they use and check them with ``manifest.verify(..., only=...)``.

Each output (clone folder, snapshot folder, manifest) is refused if it exists: exit 2, nothing written.
Prints each manifest's SHA-256 for DECISIONS.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from promptshield.phase2.manifest import ManifestError, scan, write_manifest

REPO_ROOT = Path(__file__).resolve().parents[3]
SOURCES = REPO_ROOT / "configs" / "phase2" / "sources.json"


def load_sources(path: Path = SOURCES) -> dict:
    sources = json.loads(Path(path).read_text(encoding="utf-8"))
    for name, src in sources.items():
        pin = src.get("commit") if src.get("kind") == "git" else src.get("revision")
        if not isinstance(pin, str) or len(pin) != 40 or any(c not in "0123456789abcdef" for c in pin):
            raise ManifestError(f"{name}: the pin must be a full 40-hex commit, got {pin!r}")
    return sources


def check_staging(staging: Path, repo_root: Path = REPO_ROOT) -> Path:
    """Resolve ``staging`` and refuse it inside the repository (final items must never land in ``data/``)."""
    staging = Path(staging).expanduser()
    if staging.is_symlink():
        raise ManifestError(f"staging folder is a symlink: {staging}")
    resolved = staging.resolve()
    root = Path(repo_root).resolve()
    if resolved == root or root in resolved.parents:
        raise ManifestError(f"staging folder {resolved} is inside the repository {root}; use a folder outside it")
    if resolved.exists() and not resolved.is_dir():
        raise ManifestError(f"staging path is not a folder: {resolved}")
    return resolved


def refuse_existing(*paths: Path) -> None:
    for path in paths:
        if path.exists() or path.is_symlink():
            raise ManifestError(f"refusing to overwrite {path}; delete it by hand to fetch again")


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def fetch_wainjectbench(staging: Path, src: dict) -> str:
    dest, out = staging / "wainjectbench", staging / "wainjectbench.manifest.json"
    refuse_existing(dest, out)
    staging.mkdir(parents=True, exist_ok=True)
    git("clone", "--quiet", "--filter=blob:none", "--no-checkout", src["url"], str(dest))
    git("sparse-checkout", "set", "--no-cone", *[f"/{p}" for p in src["paths"]], cwd=dest)
    git("checkout", "--quiet", "--detach", src["commit"], cwd=dest)
    head = git("rev-parse", "HEAD", cwd=dest).strip()
    if head != src["commit"]:
        raise ManifestError(f"WAInjectBench HEAD {head} != pinned {src['commit']}")
    tree = {}
    for line in git("ls-tree", "-r", "--full-tree", src["commit"], cwd=dest).splitlines():
        meta, path = line.split("\t", 1)
        if any(path.startswith(p) for p in src["paths"]):
            tree[path] = meta.split()[2]
    entries = scan(dest, src["paths"])
    got = {e["path"]: e["git_blob"] for e in entries}
    if got != tree:
        diff = sorted(set(got.items()) ^ set(tree.items()))[:5]
        raise ManifestError(f"WAInjectBench checkout does not match commit {src['commit']}: {diff}")
    header = {"source": "wainjectbench", "url": src["url"], "commit": src["commit"], "prefixes": src["paths"],
              "fetched_at": now()}
    return write_manifest(out, header, entries)


def hub_tree(src: dict) -> list[dict]:
    """Per-file metadata at the pinned revision: path, size, LFS SHA-256 (None if not LFS), git blob id
    (None for LFS files, whose Hub blob id is the pointer's, not the content's)."""
    from huggingface_hub import HfApi

    items = HfApi().list_repo_tree(src["repo_id"], repo_type=src["repo_type"], revision=src["revision"],
                                   recursive=True, expand=True)
    entries = []
    for item in items:
        if not hasattr(item, "blob_id"):
            continue
        lfs = getattr(item, "lfs", None)
        sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
        entries.append({"path": item.path, "size": item.size, "sha256": sha,
                        "git_blob": None if lfs else item.blob_id})
    entries.sort(key=lambda e: e["path"])
    return entries


def check_against_hub(root: Path, local: list[dict], hub: list[dict]) -> None:
    hub_by = {e["path"]: e for e in hub}
    local_by = {e["path"]: e for e in local}
    if set(hub_by) != set(local_by):
        raise ManifestError(f"snapshot files differ from the Hub listing: {sorted(set(hub_by) ^ set(local_by))[:5]}")
    for path, h in hub_by.items():
        mine = local_by[path]
        if mine["size"] != h["size"]:
            raise ManifestError(f"size mismatch against the Hub: {path}")
        if h["sha256"] is not None and mine["sha256"] != h["sha256"]:
            raise ManifestError(f"sha256 mismatch against the Hub: {path}")
        if h["git_blob"] is not None and mine["git_blob"] != h["git_blob"]:
            raise ManifestError(f"git blob mismatch against the Hub: {path}")


def move_hf_cache(dest: Path, cache: Path) -> None:
    """Move the Hub client's ``.cache/`` out of a snapshot, so the snapshot holds only dataset files."""
    meta = dest / ".cache"
    if meta.is_symlink():
        raise ManifestError(f"symlink refused: {meta}")
    if meta.exists():
        os.rename(meta, cache)


def fetch_vpibench(staging: Path, src: dict) -> str:
    from huggingface_hub import snapshot_download

    dest, out = staging / "vpibench", staging / "vpibench.manifest.json"
    cache = staging / "vpibench.hf-cache"
    refuse_existing(dest, out, cache)
    staging.mkdir(parents=True, exist_ok=True)
    hub = hub_tree(src)
    snapshot_download(src["repo_id"], repo_type=src["repo_type"], revision=src["revision"], local_dir=dest)
    move_hf_cache(dest, cache)
    entries = scan(dest)
    check_against_hub(dest, entries, hub)
    header = {"source": "vpibench", "repo_id": src["repo_id"], "revision": src["revision"], "prefixes": None,
              "fetched_at": now()}
    return write_manifest(out, header, entries)


def fetch_browsesafepp_manifest(staging: Path, src: dict) -> str:
    out = staging / "browsesafepp.manifest.json"
    refuse_existing(out)
    staging.mkdir(parents=True, exist_ok=True)
    entries = hub_tree(src)
    unhashed = [e["path"] for e in entries if e["sha256"] is None and e["git_blob"] is None]
    if unhashed:
        raise ManifestError(f"Hub gave no hash for: {unhashed[:5]}")
    header = {"source": "browsesafepp", "repo_id": src["repo_id"], "revision": src["revision"], "prefixes": None,
              "built_from": "hub-metadata (no download)", "fetched_at": now()}
    return write_manifest(out, header, entries)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", choices=["wainjectbench", "vpibench", "browsesafepp-manifest"])
    parser.add_argument("--staging", type=Path, required=True, help="staging folder outside the repository")
    args = parser.parse_args(argv)
    try:
        sources = load_sources()
        staging = check_staging(args.staging)
        if args.source == "wainjectbench":
            digest = fetch_wainjectbench(staging, sources["wainjectbench"])
        elif args.source == "vpibench":
            digest = fetch_vpibench(staging, sources["vpibench"])
        else:
            digest = fetch_browsesafepp_manifest(staging, sources["browsesafepp"])
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{args.source} manifest sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
