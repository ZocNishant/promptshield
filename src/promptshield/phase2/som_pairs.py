"""The matched plain and Set-of-Mark clean images of WAInjectBench (spec metric 4; issues #122 and #123).

The pairs were fixed in follow-up 1, before any scoring, in ``wainjectbench_check.json`` (its SHA-256 is pinned in
``configs/phase2/manifests.json`` and in both split files). That file also names final items, so only the dev pairs are
committed; the final ones are taken from the same file at the unlock, and refused before it.

    uv run python -m promptshield.phase2.som_pairs --check-file <wainjectbench_check.json> [--portion final]

writes ``configs/phase2/som_pairs_<portion>_v1.json`` once. Exit 2 on a refused input, nothing written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from promptshield.phase2 import final_guard as fg
from promptshield.phase2.fetch import REPO_ROOT
from promptshield.phase2.manifest import ManifestError
from promptshield.phase2.real_clean_sample import write_once
from promptshield.phase2.split import IMAGE_ROOT, load_splits, parse_json

PATHS = {p: f"configs/phase2/som_pairs_{p}_v1.json" for p in ("dev", "final")}
PATH = PATHS["dev"]
CHECK = "wainjectbench_check.json"
RULE = "som-pairs-v1"  # one pair per near-duplicate group with both clean views: the two closest images


def check(body: dict, split: dict, portion: str = "dev") -> list[dict]:
    """The pairs, if they are from the split's check file and are exactly one per group of the portion that has both
    views. ``split``: the portion's split file."""
    path = PATHS[portion]
    if not isinstance(body, dict) or (body.get("rule"), body.get("portion")) != (RULE, portion):
        raise ManifestError(f"{path} does not hold the {portion} pairs of {RULE}")
    if body.get("check_sha256") != split["inputs"][CHECK]:
        raise ManifestError(f"{path} is not from the {CHECK} that the split was made from")
    clean = {i["id"]: (i["view"], i["group"]) for i in split["sets"]["wainjectbench"]["items"] if i["type"] == "clean"}
    views = defaultdict(set)
    for view, group in clean.values():
        views[group].add(view)
    try:
        pairs = body["pairs"]
        wrong = [p for p in pairs for v in ("plain", "som") if clean.get(p[v]) != (v, p["group"])]
        groups = sorted(p["group"] for p in pairs)
    except (KeyError, TypeError) as exc:
        raise ManifestError(f"{path}: malformed pairs: {type(exc).__name__}: {exc}") from exc
    if wrong or groups != sorted(g for g, v in views.items() if len(v) == 2):
        raise ManifestError(f"the pairs are not one per {portion} group with both clean views: {wrong[:3]}")
    return pairs


def extract(data: bytes, split: dict, portion: str = "dev") -> dict:
    """The committed file's content, from the bytes of the check file. A pair with no image in the portion is left out."""
    digest = hashlib.sha256(data).hexdigest()
    if digest != split["inputs"][CHECK]:
        raise ManifestError(f"not the pinned {CHECK}: its SHA-256 is {digest}")
    ids = {i["id"] for i in split["sets"]["wainjectbench"]["items"]}
    pairs = [{"group": p["group"]} | {v: p[v].removeprefix(IMAGE_ROOT) for v in ("plain", "som")}
             for p in parse_json(data, CHECK)["som_pairs"]]
    body = {"rule": RULE, "portion": portion, "check_sha256": digest,
            "pairs": [p for p in pairs if ids & {p["plain"], p["som"]}]}
    check(body, split, portion)
    return body


def load(root: Path, split: dict, portion: str = "dev") -> list[dict]:
    """The pairs as committed at ``HEAD``."""
    return check(parse_json(fg._at_head(root, PATHS[portion]), PATHS[portion]), split, portion)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check-file", type=Path, required=True)
    parser.add_argument("--portion", choices=PATHS, default="dev", help="final: only after the unlock")
    args = parser.parse_args(argv)
    path = REPO_ROOT / PATHS[args.portion]
    try:
        if args.portion == "final":
            fg.read_unlock(REPO_ROOT)
        body = extract(args.check_file.read_bytes(), load_splits()[args.portion == "final"], args.portion)
        write_once(path, (json.dumps(body, indent=1) + "\n").encode())
    except (ManifestError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{len(body['pairs'])} pairs: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
