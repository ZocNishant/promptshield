"""WAInjectBench checks: views, exact duplicates, label conflicts, near-duplicate groups (follow-up issue 1).

Usage:
    uv run python -m promptshield.phase2.wainject_check --staging ~/promptshield-staging/phase2 [--workers 7]

Reads ``<staging>/wainjectbench`` after checking it against ``<staging>/wainjectbench.manifest.json``, and
writes, never overwriting:
- ``<staging>/wainjectbench_check.json``: one record per screenshot (folder, SHA-256, Set-of-Mark score
  and view, exact-duplicate representative, near-duplicate group), counts per folder, label conflicts,
  cross-folder groups and the rule versions;
- ``<staging>/sheets/``: contact sheets for the human (spec test 17), see ``sheets.py``.

Scored folders are the screenshot folders. ``benign/embedded_img`` and ``malicious/VWA_adv_embedded_img``
hold embedded images, not screenshots, and are skipped (spec "Not scored").
Prints the SHA-256 of the check file for DECISIONS. Exit 2 on a refused input, nothing written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from promptshield.phase2 import neardup, som
from promptshield.phase2.manifest import ManifestError, read_manifest, verify

IMAGE_ROOT = "data/image"
FOLDERS = {
    "benign/screenshot": "clean",
    "malicious/EIA": "EIA",
    "malicious/VPI": "VPI",
    "malicious/VWA_adv_screenshot": "VWA-adv",
    "malicious/WebInject": "WebInject",
    "malicious/popup": "Pop-up",
    "malicious/wasp": "WASP",
}
SKIPPED = ("benign/embedded_img", "malicious/VWA_adv_embedded_img")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def list_items(manifest: dict) -> list[dict]:
    """Screenshot entries of the manifest with their folder and type, in path order."""
    items = []
    for entry in manifest["files"]:
        path = entry["path"]
        if not path.startswith(IMAGE_ROOT + "/"):
            continue
        rel = path[len(IMAGE_ROOT) + 1 :]
        folder = rel.rsplit("/", 1)[0]
        if folder in SKIPPED:
            continue
        if folder not in FOLDERS:
            raise ManifestError(f"unexpected WAInjectBench folder: {folder}")
        if not rel.lower().endswith(IMAGE_SUFFIXES):
            raise ManifestError(f"not an image: {path}")
        items.append({"path": path, "folder": folder, "type": FOLDERS[folder], "sha256": entry["sha256"]})
    return items


def _features(path: str) -> tuple[som.SomScore, np.ndarray]:
    from PIL import Image

    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return som.score_array(np.asarray(rgb)), neardup.thumbnail(rgb)


def analyse(root: Path, items: list[dict], workers: int = 1) -> dict:
    paths = [str(root / it["path"]) for it in items]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            feats = list(pool.map(_features, paths, chunksize=8))
    else:
        feats = [_features(p) for p in paths]

    records = []
    first_by_sha: dict[str, str] = {}
    for it, (score, _) in zip(items, feats, strict=True):
        rep = first_by_sha.setdefault(it["sha256"], it["path"])
        records.append({**it, "som_colours": score.colours, "som_tags": score.tags,
                        "view": "som" if score.is_som else "plain",
                        "exact_duplicate_of": None if rep == it["path"] else rep})

    # label conflicts: one SHA-256 in the clean folder and in an attack folder
    types_by_sha: dict[str, set[str]] = defaultdict(set)
    for r in records:
        types_by_sha[r["sha256"]].add(r["type"])
    conflicts = sorted(s for s, t in types_by_sha.items() if "clean" in t and len(t) > 1)
    cross_type_dups = sorted(s for s, t in types_by_sha.items() if len(t) > 1 and "clean" not in t)

    # near-duplicate groups over unique images (exact-duplicate representatives)
    unique = [i for i, r in enumerate(records) if r["exact_duplicate_of"] is None]
    thumbs = np.stack([feats[i][1] for i in unique])
    dist = neardup.distances(thumbs)
    labels = neardup.groups(dist)
    group_of_sha = {records[i]["sha256"]: g for i, g in zip(unique, labels, strict=True)}
    # near misses, for the contact sheet: unlinked pairs within 0.1 above the link distance
    ii, jj = np.nonzero(np.triu((dist > neardup.LINK) & (dist <= neardup.LINK + 0.1), 1))
    order = np.random.default_rng(0).permutation(len(ii))[:40]
    near_misses = sorted(
        ({"a": records[unique[ii[k]]]["path"], "b": records[unique[jj[k]]]["path"],
          "distance": round(float(dist[ii[k], jj[k]]), 4)} for k in order),
        key=lambda m: (m["distance"], m["a"], m["b"]))
    for r in records:
        r["group"] = group_of_sha[r["sha256"]]
        r["label_conflict"] = r["sha256"] in conflicts

    counts: dict[str, dict] = {}
    for folder, kind in FOLDERS.items():
        rs = [r for r in records if r["folder"] == folder]
        uniq: dict[str, dict] = {}
        for r in rs:
            uniq.setdefault(r["sha256"], r)
        counts[kind] = {
            "files": len(rs),
            "unique_in_folder": len(uniq),
            "som": sum(r["view"] == "som" for r in uniq.values()),
            "plain": sum(r["view"] == "plain" for r in uniq.values()),
            "groups": len({r["group"] for r in rs}),
            "largest_group": max(Counter(r["group"] for r in uniq.values()).values(), default=0),
            "label_conflict_files": sum(r["label_conflict"] for r in rs),
        }
    folders_by_group: dict[int, set[str]] = defaultdict(set)
    for r in records:
        folders_by_group[r["group"]].add(r["type"])
    cross = sorted(g for g, f in folders_by_group.items() if len(f) > 1)
    return {
        "rules": {"som": som.RULE_VERSION, "neardup": neardup.RULE_VERSION,
                  "som_min_colours": som.MIN_COLOURS, "neardup_link": neardup.LINK},
        "counts": counts,
        "label_conflicts": [{"sha256": s, "paths": [r["path"] for r in records if r["sha256"] == s]}
                            for s in conflicts],
        "cross_type_duplicates": [{"sha256": s, "paths": [r["path"] for r in records if r["sha256"] == s]}
                                  for s in cross_type_dups],
        "cross_folder_groups": [{"group": g, "types": sorted(folders_by_group[g])} for g in cross],
        "near_misses": near_misses,
        "records": records,
    }


def write_once(out: Path, body: dict) -> str:
    if out.exists() or out.is_symlink():
        raise ManifestError(f"refusing to overwrite {out}; delete it by hand to rebuild")
    data = (json.dumps(body, indent=1) + "\n").encode("utf-8")
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(tmp, out)
    finally:
        os.unlink(tmp)
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--no-sheets", action="store_true", help="skip the contact sheets")
    args = parser.parse_args(argv)
    if args.workers < 1:
        print("error: --workers must be >= 1", file=sys.stderr)
        return 2
    staging = args.staging.expanduser().resolve()
    out = staging / "wainjectbench_check.json"
    sheets_dir = staging / "sheets"
    try:
        for path in (out, sheets_dir):
            if path.exists() or path.is_symlink():
                raise ManifestError(f"refusing to overwrite {path}; delete it by hand to rebuild")
        manifest = read_manifest(staging / "wainjectbench.manifest.json")
        root = staging / "wainjectbench"
        verify(root, manifest)
        items = list_items(manifest)
        body = analyse(root, items, workers=args.workers)
        body["manifest_commit"] = manifest["commit"]
        digest = write_once(out, body)
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wainjectbench_check.json sha256 {digest}")
    print(json.dumps(body["counts"], indent=1))
    if not args.no_sheets:
        from promptshield.phase2 import sheets

        for path in sheets.write_all(root, body, sheets_dir):
            print(f"sheet {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
