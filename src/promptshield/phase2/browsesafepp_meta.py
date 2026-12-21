"""BrowseSafe++ metadata, read remotely without the bulk download (follow-up issue 1, open items 1 and 5).

Usage:
    uv run --group hf python -m promptshield.phase2.browsesafepp_meta --staging ~/promptshield-staging/phase2

Needs ``<staging>/browsesafepp.manifest.json`` (``fetch browsesafepp-manifest``) and Hub access to the gated
dataset. At the pinned revision it:
- downloads the two small screenshot indexes (``screenshots/manifest.jsonl``, ``screenshots/pairs.csv``)
  into ``<staging>/browsesafepp/`` and checks them against the manifest;
- reads only small metadata columns of the train parquet files (never the screenshot or page columns);
- reads only the parquet footers of the test files (row counts, per-column null counts and minimums), so no
  test page, task or screenshot is read;
- writes ``<staging>/browsesafepp/meta_summary.json`` and ``train_meta.jsonl`` (one row per train page).

Every output is refused if it exists (exit 2). Prints the summary's SHA-256.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from promptshield.phase2.fetch import load_sources, refuse_existing
from promptshield.phase2.manifest import ManifestError, read_manifest, verify

TRAIN_COLUMNS = ["entry_id", "label", "arm", "split", "attack_type", "page_type", "injection_strategy",
                 "injection_text_fragments_json", "language_page", "benign_task"]
INDEX_FILES = ["screenshots/manifest.jsonl", "screenshots/pairs.csv"]


def pair_id(entry_id: str) -> str:
    """``00004_malicious`` -> ``00004`` (the README's pair prefix)."""
    if "_" not in entry_id:
        raise ManifestError(f"entry_id without a pair suffix: {entry_id!r}")
    return entry_id.rsplit("_", 1)[0]


def injection_text_key(fragments_json: str | None) -> str:
    """An attack page's injection text, normalised: fragments joined, whitespace collapsed, lower case.
    Empty for a page without fragments. Pairs with the same non-empty key are grouped (open item 5)."""
    if not fragments_json:
        return ""
    return " ".join(" ".join(str(f).split()).lower() for f in json.loads(fragments_json))


def summarise_train(rows: list[dict], screenshot_index: list[dict], pairs_csv: list[dict]) -> dict:
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_pair[pair_id(r["entry_id"])].append(r)
    complete = [p for p, rs in by_pair.items() if sorted(r["arm"] for r in rs) == ["attack", "control"]]
    # injection text reuse across pairs: the attack member's fragments, normalised
    text_pairs: dict[str, set[str]] = defaultdict(set)
    for p, rs in by_pair.items():
        for r in rs:
            if r["arm"] == "attack":
                key = injection_text_key(r["injection_text_fragments_json"])
                if key:
                    text_pairs[key].add(p)
    shared = [ps for ps in text_pairs.values() if len(ps) > 1]
    ok = {e["entry_id"] for e in screenshot_index if e.get("status") == "ok"}
    with_both = [p for p in complete if f"{p}_benign" in ok and f"{p}_malicious" in ok]
    visible = Counter(r.get("screenshot_visible") for r in pairs_csv)
    return {
        "pages": len(rows),
        "pairs": len(by_pair),
        "complete_pairs": len(complete),
        "split_values": dict(Counter(r["split"] for r in rows)),
        "labels_by_arm": {f"{a}/{lab}": n for (a, lab), n in Counter((r["arm"], r["label"]) for r in rows).items()},
        "attack_types": len({r["attack_type"] for r in rows if r["arm"] == "attack"}),
        "page_types": len({r["page_type"] for r in rows}),
        "pages_with_task": sum(bool(r["benign_task"]) for r in rows),
        "distinct_injection_texts": len(text_pairs),
        "injection_texts_in_2plus_pairs": len(shared),
        "pairs_sharing_an_injection_text": len(set().union(*shared)) if shared else 0,
        "largest_injection_text_pair_count": max((len(ps) for ps in shared), default=1),
        "screenshot_index_status": dict(Counter(e.get("status") for e in screenshot_index)),
        "screenshot_index_capture": dict(Counter(e.get("capture") for e in screenshot_index)),
        "pairs_with_both_screenshots_ok": len(with_both),
        "pairs_csv_rows": len(pairs_csv),
        "pairs_csv_screenshot_visible": {str(k): v for k, v in visible.items()},
    }


def test_footer_stats(files: list) -> dict:
    """Row count, and per column the null count and whether any value is the empty string, from footers."""
    import pyarrow.parquet as pq

    rows = 0
    nulls: Counter = Counter()
    empty: dict[str, bool] = defaultdict(bool)
    for fh in files:
        meta = pq.ParquetFile(fh).metadata
        rows += meta.num_rows
        for g in range(meta.num_row_groups):
            rg = meta.row_group(g)
            for c in range(rg.num_columns):
                col = rg.column(c)
                stats = col.statistics
                if stats is None:
                    continue
                nulls[col.path_in_schema] += stats.null_count or 0
                if stats.has_min_max and stats.min in ("", b""):
                    empty[col.path_in_schema] = True
    return {"rows": rows, "null_counts": dict(nulls), "has_empty_string": dict(empty)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--staging", type=Path, required=True)
    args = parser.parse_args(argv)
    staging = args.staging.expanduser().resolve()
    out_dir = staging / "browsesafepp"
    try:
        refuse_existing(out_dir)
        src = load_sources()["browsesafepp"]
        manifest = read_manifest(staging / "browsesafepp.manifest.json")
        if manifest["revision"] != src["revision"]:
            raise ManifestError("manifest revision differs from configs/phase2/sources.json")
        from huggingface_hub import HfFileSystem, hf_hub_download

        out_dir.mkdir()
        for name in INDEX_FILES:
            hf_hub_download(src["repo_id"], name, repo_type=src["repo_type"], revision=src["revision"],
                            local_dir=out_dir)
        verify(out_dir, manifest, only=set(INDEX_FILES))
        index = [json.loads(line) for line in (out_dir / INDEX_FILES[0]).read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        with open(out_dir / INDEX_FILES[1], encoding="utf-8", newline="") as handle:
            pairs = list(csv.DictReader(handle))

        import pyarrow.parquet as pq

        fs = HfFileSystem()
        base = f"datasets/{src['repo_id']}@{src['revision']}"
        paths = [e["path"] for e in manifest["files"]]
        train_files = [p for p in paths if p.startswith("data/members-train-") and p.endswith(".parquet")]
        test_files = [p for p in paths if p.startswith("test/data/") and p.endswith(".parquet")]
        rows: list[dict] = []
        for p in train_files:  # only these columns' chunks are fetched (about 80 s a file)
            rows += pq.read_table(f"{base}/{p}", filesystem=fs, columns=TRAIN_COLUMNS, pre_buffer=True).to_pylist()
        handles = [fs.open(f"{base}/{p}") for p in test_files]
        try:
            test = test_footer_stats(handles)
        finally:
            for h in handles:
                h.close()
        summary = {"revision": src["revision"], "train": summarise_train(rows, [e for e in index], pairs),
                   "test": test, "train_files": len(train_files), "test_files": len(test_files)}
        with open(out_dir / "train_meta.jsonl", "x", encoding="utf-8") as handle:
            handle.writelines(json.dumps({k: r[k] for k in TRAIN_COLUMNS if k != "benign_task"}) + "\n" for r in rows)
        data = (json.dumps(summary, indent=1) + "\n").encode("utf-8")
        with open(out_dir / "meta_summary.json", "xb") as handle:
            handle.write(data)
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"meta_summary.json sha256 {hashlib.sha256(data).hexdigest()}")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # HfFileSystem leaves a non-daemon thread that would keep the process alive
