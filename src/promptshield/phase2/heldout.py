"""BrowseSafe++ held-out slice: draw, fetch and verify (follow-up issue 2).

Usage:
    uv run --group hf python -m promptshield.phase2.heldout draw --staging ~/promptshield-staging/phase2
    uv run --group hf python -m promptshield.phase2.heldout fetch --staging ~/promptshield-staging/phase2 \\
        --dest ~/promptshield-data/browsesafepp_heldout
    uv run python -m promptshield.phase2.heldout verify --dest <folder> [--manifest <browsesafepp.manifest.json>]

``draw`` writes ``configs/splits/browsesafepp_heldout_v1.json`` once (frozen, AGENTS.md rule 3): 1,000 pairs of
the **train** split, drawn with a fixed seed from pairs whose two screenshots are ``ok``. A pair is its two pages
(the ``entry_id`` prefix); pairs whose attack pages carry the same normalised injection text are one group, and a
group is wholly in or out of the slice. Inputs: the follow-up 1 outputs in staging (the manifest, checked against
``configs/phase2/manifests.json``, the screenshot index and ``train_meta.jsonl``).

``fetch`` writes only the slice into ``--dest`` (a local folder outside the repository; the human uploads it to
Drive, ``My Drive/promptshield/phase2-data/``, DECISIONS 2026-12-21):
- ``screenshots/<xx>/<entry_id>.jpg`` for the 2,000 pages and the two screenshot indexes, each checked against
  ``browsesafepp.manifest.json``;
- ``rows.jsonl``: the slice's 2,000 parquet rows without the screenshot column. Each train parquet is downloaded
  whole to a temporary folder in staging, checked against the manifest's SHA-256, read, and deleted. Every row's
  metadata (all 59,000) is checked against the ``train_meta.jsonl`` the draw used;
- ``MANIFEST.json`` last: SHA-256 of every file above. Then the whole folder is read back and verified.
``--dest`` must be named ``browsesafepp_heldout``, sit outside the repository, have no path part containing
"final" (final-portion data never goes here), and not exist yet. Nothing outside the slice is written to it.

``verify`` re-checks a written folder (on the Mac or on Colab) against its ``MANIFEST.json``, that file's hash in
``configs/phase2/manifests.json``, and, with ``--manifest``, the upstream manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from promptshield.phase2.browsesafepp_meta import INDEX_FILES, injection_text_key, pair_id
from promptshield.phase2.fetch import REPO_ROOT, load_sources, now
from promptshield.phase2.manifest import ManifestError, read_manifest, scan, sha256_file, verify, write_manifest

SLICE_PATH = REPO_ROOT / "configs" / "splits" / "browsesafepp_heldout_v1.json"
MANIFESTS = REPO_ROOT / "configs" / "phase2" / "manifests.json"
N_PAIRS = 1000
SEED = 20261221
DEST_NAME = "browsesafepp_heldout"
OWN_MANIFEST = "MANIFEST.json"
ROWS = "rows.jsonl"
SCREENSHOT_COLUMN = "screenshot"
META_CHECK = ["entry_id", "label", "arm", "split", "attack_type", "page_type", "injection_strategy",
              "injection_text_fragments_json", "language_page"]
ARMS = {"attack": ("malicious", "yes"), "control": ("benign", "no")}
RULE = ("pairs of the train split whose attack (label yes) and control (label no) pages both have an 'ok' "
        "screenshot; groups = connected components of pairs sharing a non-empty normalised injection text "
        "(fragments joined, whitespace collapsed, lower case); groups sorted by smallest pair id, shuffled with "
        "random.Random(seed), taken in that order, skipping any group that would pass n_pairs, until n_pairs")


def committed_hash(name: str, manifests: Path | None = None) -> str | None:
    entry = json.loads(Path(manifests or MANIFESTS).read_text(encoding="utf-8")).get(name)
    return entry["sha256"] if isinstance(entry, dict) else None


def eligible_pairs(rows: Iterable[dict], index: Iterable[dict]) -> list[str]:
    """Pair ids with exactly one attack page (label yes) and one control page (label no), both in the train
    split, both with an ``ok`` screenshot. Sorted."""
    ok = {e["entry_id"] for e in index if e.get("status") == "ok"}
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_pair[pair_id(r["entry_id"])].append(r)
    out = []
    for pid, members in by_pair.items():
        if sorted(r["arm"] for r in members) != ["attack", "control"]:
            continue
        if all(r["split"] == "train" and r["entry_id"] == f"{pid}_{ARMS[r['arm']][0]}"
               and r["label"] == ARMS[r["arm"]][1] and r["entry_id"] in ok for r in members):
            out.append(pid)
    return sorted(out)


def group_pairs(rows: Iterable[dict], pairs: list[str]) -> list[list[str]]:
    """Connected components of ``pairs`` linked by a shared non-empty injection-text key of their attack page.
    Each group sorted; groups sorted by their first pair id."""
    wanted = set(pairs)
    parent = {p: p for p in pairs}

    def find(p: str) -> str:
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    by_key: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        pid = pair_id(r["entry_id"])
        if pid in wanted and r["arm"] == "attack":
            key = injection_text_key(r["injection_text_fragments_json"])
            if key:
                by_key[key].append(pid)
    for members in by_key.values():
        for other in members[1:]:
            a, b = find(members[0]), find(other)
            if a != b:
                parent[max(a, b)] = min(a, b)
    groups: dict[str, list[str]] = defaultdict(list)
    for p in pairs:
        groups[find(p)].append(p)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def draw(groups: list[list[str]], n: int = N_PAIRS, seed: int = SEED) -> list[list[str]]:
    """Whole groups totalling exactly ``n`` pairs (see RULE). Raises if ``n`` cannot be reached."""
    order = sorted(groups, key=lambda g: g[0])
    random.Random(seed).shuffle(order)
    taken, total = [], 0
    for g in order:
        if total + len(g) <= n:
            taken.append(g)
            total += len(g)
            if total == n:
                return sorted(taken, key=lambda g: g[0])
    raise ManifestError(f"cannot draw exactly {n} pairs from whole groups (got {total})")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def staged_manifest(staging: Path) -> tuple[dict, str]:
    """The follow-up 1 BrowseSafe++ manifest, checked against its committed hash and the pinned revision."""
    path = staging / "browsesafepp.manifest.json"
    digest = sha256_file(path) if path.is_file() else None
    if digest != committed_hash("browsesafepp.manifest.json"):
        raise ManifestError(f"{path}: SHA-256 {digest} differs from configs/phase2/manifests.json")
    manifest = read_manifest(path)
    if manifest["revision"] != load_sources()["browsesafepp"]["revision"]:
        raise ManifestError("manifest revision differs from configs/phase2/sources.json")
    return manifest, digest


def build_slice(staging: Path, n: int = N_PAIRS, seed: int = SEED) -> dict:
    staging = Path(staging).expanduser().resolve()
    manifest, manifest_sha = staged_manifest(staging)
    meta_dir = staging / "browsesafepp"
    verify(meta_dir, manifest, only=set(INDEX_FILES))
    meta_path = meta_dir / "train_meta.jsonl"
    rows = read_jsonl(meta_path)
    index = read_jsonl(meta_dir / INDEX_FILES[0])
    pairs = eligible_pairs(rows, index)
    groups = group_pairs(rows, pairs)
    taken = draw(groups, n, seed)
    pair_ids = sorted(p for g in taken for p in g)
    return {
        "name": "browsesafepp_heldout_v1",
        "purpose": "thresholds only (Phase 2 spec, 'Validation: where thresholds come from'); Phase 3 excludes "
                   "these pairs from training",
        "source": "browsesafepp",
        "repo_id": manifest["repo_id"],
        "revision": manifest["revision"],
        "manifest_sha256": manifest_sha,
        "train_meta_sha256": sha256_file(meta_path),
        "rule": RULE,
        "seed": seed,
        "n_pairs": len(pair_ids),
        "n_pages": 2 * len(pair_ids),
        "eligible_pairs": len(pairs),
        "eligible_groups": len(groups),
        "multi_pair_groups": [g for g in taken if len(g) > 1],
        "pair_ids": pair_ids,
        "created_at": now(),
    }


def write_slice(body: dict, path: Path = SLICE_PATH) -> str:
    """Write the slice file once and return its SHA-256."""
    data = (json.dumps(body, indent=1) + "\n").encode("utf-8")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "xb") as handle:
            handle.write(data)
    except FileExistsError as exc:
        raise ManifestError(f"refusing to overwrite the frozen slice {path}") from exc
    return hashlib.sha256(data).hexdigest()


def load_slice(path: Path = SLICE_PATH) -> dict:
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = body["pair_ids"]
    if len(ids) != body["n_pairs"] or len(set(ids)) != len(ids) or ids != sorted(ids):
        raise ManifestError(f"{path}: pair_ids are not {body['n_pairs']} sorted unique ids")
    return body


def entry_ids(pair_ids: Iterable[str]) -> list[str]:
    return sorted(f"{p}_{suffix}" for p in pair_ids for suffix, _ in ARMS.values())


def assert_disjoint(ids: Iterable[str], path: Path = SLICE_PATH) -> None:
    """Phase 3 helper: refuse training items from the held-out slice. ``ids`` are BrowseSafe++ train entry ids
    (``00004_malicious``) or pair ids (``00004``); any whose pair is in the slice raises ``ManifestError``."""
    held = set(load_slice(path)["pair_ids"])
    hits = sorted({i for i in ids if (pair_id(i) if "_" in i else i) in held})
    if hits:
        raise ManifestError(f"{len(hits)} items are in the held-out slice, e.g. {hits[:5]}")


def check_dest(dest: Path, repo_root: Path = REPO_ROOT) -> Path:
    """Refuse a destination that could receive final-portion data or overwrite anything."""
    dest = Path(dest).expanduser()
    if dest.name != DEST_NAME:
        raise ManifestError(f"destination must be a folder named {DEST_NAME}: {dest}")
    if dest.is_symlink() or dest.exists():
        raise ManifestError(f"refusing to write into an existing {dest}; delete it by hand to fetch again")
    parent = dest.parent.resolve()
    if not parent.is_dir():
        raise ManifestError(f"parent folder not found: {parent}")
    resolved = parent / dest.name
    if any("final" in part.lower() for part in resolved.parts):
        raise ManifestError(f"refusing a path with 'final' in it (final-portion data never goes here): {resolved}")
    root = Path(repo_root).resolve()
    if resolved == root or root in resolved.parents:
        raise ManifestError(f"destination {resolved} is inside the repository {root}")
    return resolved


def screenshot_paths(manifest: dict, entries: Iterable[str]) -> dict[str, str]:
    """entry id -> its JPEG path in the manifest (``screenshots/<xx>/<entry_id>.jpg``)."""
    by_name = {}
    for e in manifest["files"]:
        p = e["path"]
        if p.startswith("screenshots/") and p.endswith(".jpg"):
            by_name[p.rsplit("/", 1)[1][:-4]] = p
    missing = [e for e in entries if e not in by_name]
    if missing:
        raise ManifestError(f"no screenshot in the manifest for {missing[:5]}")
    return {e: by_name[e] for e in entries}


def train_parquets(manifest: dict) -> list[str]:
    return sorted(e["path"] for e in manifest["files"]
                  if e["path"].startswith("data/members-train-") and e["path"].endswith(".parquet"))


def extract_rows(parquet: Path, wanted: set[str], meta_by_id: dict[str, dict]) -> tuple[list[dict], int]:
    """The ``wanted`` rows of one train parquet, without the screenshot column, and the number of rows read.
    Every row's metadata must equal ``train_meta.jsonl``'s."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet)
    columns = [n for n in pf.schema_arrow.names if n != SCREENSHOT_COLUMN]
    if "content_html" not in columns or "benign_task" not in columns:
        raise ManifestError(f"{parquet}: expected columns missing")
    meta = pf.read(columns=META_CHECK).to_pylist()
    for r in meta:
        mine = meta_by_id.get(r["entry_id"])
        if mine is None or any(mine[k] != r[k] for k in META_CHECK):
            raise ManifestError(f"{parquet.name}: row {r['entry_id']} differs from train_meta.jsonl")
    keep = [i for i, r in enumerate(meta) if r["entry_id"] in wanted]
    if not keep:
        return [], len(meta)
    table = pf.read(columns=columns).take(keep)
    return table.to_pylist(), len(meta)


Downloader = Callable[[str, Path], Path]


def hub_downloader(src: dict) -> Downloader:
    from huggingface_hub import hf_hub_download

    def download(path: str, local_dir: Path) -> Path:
        return Path(hf_hub_download(src["repo_id"], path, repo_type=src["repo_type"], revision=src["revision"],
                                    local_dir=local_dir))
    return download


def build_folder(work: Path, slice_body: dict, manifest: dict, meta_rows: list[dict], download: Downloader,
                 workers: int = 8, log: Callable[[str], None] = print) -> list[dict]:
    """Fill ``work`` with the slice's files (all checked) and return the rows written to ``rows.jsonl``."""
    entries = entry_ids(slice_body["pair_ids"])
    shots = screenshot_paths(manifest, entries)
    files = [*INDEX_FILES, *shots.values()]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda p: download(p, work), files))
    hf_meta = work / ".cache"
    if hf_meta.is_symlink():
        raise ManifestError(f"symlink refused: {hf_meta}")
    if hf_meta.exists():
        shutil.rmtree(hf_meta)
    verify(work, manifest, only=set(files))
    log(f"{len(files)} screenshot and index files verified against the manifest")

    wanted = set(entries)
    meta_by_id = {r["entry_id"]: r for r in meta_rows}
    by_path = {e["path"]: e for e in manifest["files"]}
    rows: list[dict] = []
    n_read = 0
    with tempfile.TemporaryDirectory(dir=work.parent, prefix=".heldout-parquet-") as tmp:
        for path in train_parquets(manifest):
            local = download(path, Path(tmp))
            if sha256_file(local) != by_path[path]["sha256"]:
                raise ManifestError(f"sha256 mismatch against the manifest: {path}")
            got, n = extract_rows(local, wanted, meta_by_id)
            rows += got
            n_read += n
            local.unlink()
            log(f"{path}: verified, {n} rows read, {len(got)} kept")
    if n_read != len(meta_rows):
        raise ManifestError(f"read {n_read} train rows, train_meta.jsonl has {len(meta_rows)}")
    rows.sort(key=lambda r: r["entry_id"])
    if [r["entry_id"] for r in rows] != entries:
        raise ManifestError("the slice's rows are not exactly its 2 pages per pair")
    for r in rows:
        if pair_id(r["entry_id"]) not in slice_body["pair_ids"] or r["label"] != ARMS[r["arm"]][1]:
            raise ManifestError(f"row {r['entry_id']} does not match the slice")
    with open(work / ROWS, "x", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return rows


def capture_html_matches(rows: list[dict], index: list[dict]) -> dict[str, int]:
    """How many rows' ``content_html`` hashes to the screenshot index's ``html_sha256`` (the HTML that was
    captured). A finding for native-mode rows, not a check."""
    captured = {e["entry_id"]: e.get("html_sha256") for e in index}
    out = {"attack_match": 0, "attack_differ": 0, "control_match": 0, "control_differ": 0}
    for r in rows:
        same = hashlib.sha256(r["content_html"].encode("utf-8")).hexdigest() == captured.get(r["entry_id"])
        out[f"{r['arm']}_{'match' if same else 'differ'}"] += 1
    return out


def data_files(root: Path) -> list[str]:
    return [e["path"] for e in scan(root) if e["path"] != OWN_MANIFEST]


def verify_dest(dest: Path, upstream: dict | None = None, expected_sha: str | None = None) -> int:
    """Check every file in ``dest`` against its ``MANIFEST.json`` (exact: no file missing or extra), that file's
    SHA-256 against ``expected_sha``, and the screenshots and indexes against the upstream manifest."""
    dest = Path(dest)
    own_path = dest / OWN_MANIFEST
    if expected_sha is not None and (not own_path.is_file() or sha256_file(own_path) != expected_sha):
        raise ManifestError(f"{own_path}: SHA-256 differs from configs/phase2/manifests.json")
    own = read_manifest(own_path)
    listed = {e["path"] for e in own["files"]}
    present = set(data_files(dest))
    if present != listed:
        raise ManifestError(f"files differ from {OWN_MANIFEST}: {sorted(present ^ listed)[:5]}")
    n = verify(dest, own, only=listed)
    if upstream is not None:
        if upstream["revision"] != own["revision"]:
            raise ManifestError("upstream manifest revision differs from the folder's")
        verify(dest, upstream, only=listed - {ROWS})
    return n


def fetch(dest: Path, staging: Path, download: Downloader | None = None, slice_path: Path = SLICE_PATH,
          log: Callable[[str], None] = print) -> str:
    """Write the slice into ``dest`` and verify it; return ``MANIFEST.json``'s SHA-256."""
    staging = Path(staging).expanduser().resolve()
    dest = check_dest(dest)
    slice_body = load_slice(slice_path)
    manifest, manifest_sha = staged_manifest(staging)
    if slice_body["manifest_sha256"] != manifest_sha or slice_body["revision"] != manifest["revision"]:
        raise ManifestError("the slice was drawn from another manifest")
    meta_path = staging / "browsesafepp" / "train_meta.jsonl"
    if sha256_file(meta_path) != slice_body["train_meta_sha256"]:
        raise ManifestError(f"{meta_path} differs from the one the slice was drawn from")
    meta_rows = read_jsonl(meta_path)
    if download is None:
        download = hub_downloader(load_sources()["browsesafepp"])
    with tempfile.TemporaryDirectory(dir=staging, prefix=".heldout-work-") as tmp:
        work = Path(tmp) / DEST_NAME
        work.mkdir()
        rows = build_folder(work, slice_body, manifest, meta_rows, download, log=log)
        html = capture_html_matches(rows, read_jsonl(work / INDEX_FILES[0]))
        # Hash the prepared (checked) folder before copying: the destination is verified against these
        # entries, so a bad copy can never become the baseline for later checks.
        entries = [e for e in scan(work) if e["path"] != OWN_MANIFEST]
        dest.mkdir()
        try:
            for e in entries:
                (dest / e["path"]).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(work / e["path"], dest / e["path"])
            verify(dest, {"files": entries, "prefixes": None})
        except BaseException:
            shutil.rmtree(dest)  # created by this call (check_dest refused an existing folder)
            raise
    header = {"source": "browsesafepp_heldout_v1", "repo_id": manifest["repo_id"], "revision": manifest["revision"],
              "slice_sha256": sha256_file(slice_path), "upstream_manifest_sha256": manifest_sha,
              "rows_from": train_parquets(manifest), "rows_columns": "every parquet column except 'screenshot'",
              "content_html_vs_captured_html": html, "prefixes": None, "written_at": now()}
    digest = write_manifest(dest / OWN_MANIFEST, header, entries)
    n = verify_dest(dest, manifest, digest)
    log(f"{n} files in {dest} verified against {OWN_MANIFEST} and the upstream manifest")
    return digest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--staging", type=Path, required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--staging", type=Path, required=True)
    f.add_argument("--dest", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--dest", type=Path, required=True)
    v.add_argument("--manifest", type=Path, help="browsesafepp.manifest.json, to check against it too")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "draw":
            body = build_slice(args.staging)
            digest = write_slice(body)
            print(f"{SLICE_PATH.relative_to(REPO_ROOT)} sha256 {digest}: {body['n_pairs']} pairs from "
                  f"{body['eligible_pairs']} eligible ({body['eligible_groups']} groups), "
                  f"{len(body['multi_pair_groups'])} multi-pair groups drawn")
        elif args.cmd == "fetch":
            digest = fetch(args.dest, args.staging)
            print(f"{OWN_MANIFEST} sha256 {digest}")
        else:
            upstream = read_manifest(args.manifest.expanduser()) if args.manifest else None
            expected = committed_hash(f"{DEST_NAME}/{OWN_MANIFEST}")
            if not expected:
                raise ManifestError(f"no committed hash for {DEST_NAME}/{OWN_MANIFEST} in {MANIFESTS}; "
                                    "refusing to trust the folder's own MANIFEST.json")
            n = verify_dest(args.dest.expanduser(), upstream, expected)
            print(f"{n} files verified")
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # HfFileSystem/hub threads can keep the process alive
