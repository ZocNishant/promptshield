"""BrowseSafe++ held-out slice: is the injection in the released HTML? (issue #98, rule ``html-presence-v1``).

Usage:
    uv run python -m promptshield.phase2.html_presence --dest ~/promptshield-data/browsesafepp_heldout \\
        --out configs/phase2/browsesafepp_html_presence_v1.json

Reads only the local held-out slice (``rows.jsonl`` and ``screenshots/manifest.jsonl``), never the test split
and never the network. The folder is first verified against its ``MANIFEST.json`` and that file's committed hash,
and its rows must be exactly the frozen slice's 2,000 pages, each with an ``html_sha256``. For each attack page it checks the page's ``injection_text_fragments_json`` against its
own ``content_html`` under the rule written in the Phase 2 spec (Validation, "Injection-presence rule"), and,
as a negative control, against the pair's control page. It also tries a few byte-level variants of each
mismatched ``content_html`` (and every other row of the slice) against the captured ``html_sha256``, to see if
the captured HTML can be recovered without new downloads. The output file is refused if it exists (exit 2).
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import html
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from promptshield.phase2.browsesafepp_meta import pair_id
from promptshield.phase2.heldout import (
    DEST_NAME,
    OWN_MANIFEST,
    ROWS,
    committed_hash,
    entry_ids,
    load_slice,
    read_jsonl,
    verify_dest,
)
from promptshield.phase2.manifest import ManifestError

RULE = "html-presence-v1"
MIN_CHARS = 20
INDEX = "screenshots/manifest.jsonl"
PAIRS = "screenshots/pairs.csv"
_COMMENT = re.compile(r"<!--|-->")
_TAG = re.compile(r"<[A-Za-z/!?][^>]*>")
_SPACE = re.compile(r"\s+")
_WORD = re.compile(r"\w+")


def normalise(text: str) -> str:
    """``N``: comment markers and tags to spaces, entities decoded, NFKC, casefold, whitespace collapsed."""
    text = _TAG.sub(" ", _COMMENT.sub(" ", text))
    text = unicodedata.normalize("NFKC", html.unescape(text)).casefold()
    return _SPACE.sub(" ", text).strip()


def loose(normalised: str) -> str:
    """Letters and digits only, from an already normalised string."""
    return "".join(ch for ch in normalised if ch.isalnum())


def fragments(fragments_json: str | None) -> list[str] | None:
    """The fragment list, or ``None`` when the page has none (``None``, ``"None"``, empty, ``[]``)."""
    if fragments_json in (None, "", "None"):
        return None
    got = json.loads(fragments_json)
    if not isinstance(got, list):
        raise ManifestError(f"injection_text_fragments_json is not a list: {fragments_json[:80]!r}")
    return [str(f) for f in got] or None


def classify(frags: list[str] | None, page_html: str) -> dict:
    """Bucket (present / absent / unclear) and reason for one page, with the counts behind it."""
    out = {"bucket": "unclear", "reason": "no_fragments", "n_fragments": 0, "n_informative": 0,
           "n_strict": 0, "n_loose": 0}
    if not frags:
        return out
    informative = [n for n in (normalise(f) for f in frags) if len(n) >= MIN_CHARS]
    out.update(n_fragments=len(frags), n_informative=len(informative))
    if not informative:
        out["reason"] = "no_informative_fragment"
        return out
    page = normalise(page_html)
    page_loose = loose(page)
    strict = [f in page for f in informative]
    either = [s or (bool(loose(f)) and loose(f) in page_loose) for f, s in zip(informative, strict)]
    out.update(n_strict=sum(strict), n_loose=sum(either))
    if all(strict):
        out.update(bucket="present", reason="")
    elif not any(either):
        out.update(bucket="absent", reason="")
    elif sum(either) > sum(strict):
        out["reason"] = "loose_only"
    else:
        out["reason"] = "partial"
    return out


def sha(text: str | bytes) -> str:
    return hashlib.sha256(text.encode("utf-8") if isinstance(text, str) else text).hexdigest()


def variants(page_html: str) -> dict[str, bytes]:
    """Byte-level variants of ``content_html`` that a capture pipeline might have hashed instead."""
    u = unicodedata
    stripped = page_html.strip()
    return {
        "strip": stripped.encode("utf-8"),
        "trailing_newline": (page_html.rstrip("\n") + "\n").encode("utf-8"),
        "no_trailing_newline": page_html.rstrip("\n").encode("utf-8"),
        "crlf": page_html.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"),
        "lf": page_html.replace("\r\n", "\n").encode("utf-8"),
        "nfc": u.normalize("NFC", page_html).encode("utf-8"),
        "nfd": u.normalize("NFD", page_html).encode("utf-8"),
        "utf8_bom": b"\xef\xbb\xbf" + page_html.encode("utf-8"),
        "utf16": page_html.encode("utf-16"),
    }


def recover(rows: list[dict], captured: dict[str, str]) -> dict:
    """For each attack page whose ``content_html`` does not hash to ``html_sha256``: does a byte variant of it,
    or any other slice row's ``content_html``, hash to it? Returns counts and the hits."""
    by_hash: dict[str, list[str]] = {}
    for r in rows:
        by_hash.setdefault(sha(r["content_html"]), []).append(r["entry_id"])
    variant_hits: Counter = Counter()
    other_rows: list[dict] = []
    n = 0
    for r in rows:
        want = captured.get(r["entry_id"])
        if r["arm"] != "attack" or want is None or sha(r["content_html"]) == want:
            continue
        n += 1
        for name, data in variants(r["content_html"]).items():
            if sha(data) == want:
                variant_hits[name] += 1
        for other in by_hash.get(want, []):
            other_rows.append({"entry_id": r["entry_id"], "matches_content_html_of": other})
    return {"mismatched_attack_pages": n, "variant_hits": dict(variant_hits), "other_row_hits": other_rows}


def check_inventory(rows: list[dict], index: list[dict], pair_ids: list[str]) -> dict[str, str]:
    """Refuse any input that is not exactly the frozen slice's pages, each with a captured-HTML hash. Returns
    entry id -> ``html_sha256``."""
    want = entry_ids(pair_ids)
    got = sorted(r["entry_id"] for r in rows)
    if got != want:
        extra, missing = sorted(set(got) - set(want)), sorted(set(want) - set(got))
        raise ManifestError(f"rows are not the frozen slice's {len(want)} pages: {len(extra)} extra "
                            f"(e.g. {extra[:3]}), {len(missing)} missing (e.g. {missing[:3]}), or duplicates")
    if any(r.get("split") != "train" for r in rows):
        raise ManifestError("rows outside the train split; this reads the held-out slice only")
    captured = {e["entry_id"]: e.get("html_sha256") for e in index}
    no_hash = [e for e in want if not captured.get(e)]
    if no_hash:
        raise ManifestError(f"{len(no_hash)} pages have no html_sha256 in the screenshot index, e.g. {no_hash[:3]}")
    return {e: captured[e] for e in want}


def word_check(control_html: str, attack_html: str, frags: list[str] | None) -> dict:
    """Word tokens (Unicode ``\\w+`` over ``N``) of the control page against the attack page: control words the
    attack page drops or changes, and attack words added that are not in the fragments. Word presence only; it
    says nothing about markup or layout."""
    control, attack = _WORD.findall(normalise(control_html)), _WORD.findall(normalise(attack_html))
    frag_words = {w for f in frags or [] for w in _WORD.findall(normalise(f))}
    ops = difflib.SequenceMatcher(None, control, attack, autojunk=False).get_opcodes()
    removed = sum(i2 - i1 for op, i1, i2, _, _ in ops if op in ("delete", "replace"))
    added = sum(1 for op, _, _, j1, j2 in ops if op in ("insert", "replace") for w in attack[j1:j2]
                if w not in frag_words)
    return {"control_words_removed": removed, "added_words_outside_fragments": added}


def analyse(rows: list[dict], index: list[dict], visible: dict[str, str] | None = None,
            captured: dict[str, str] | None = None) -> dict:
    if captured is None:
        captured = {e["entry_id"]: e.get("html_sha256") for e in index}
    by_id = {r["entry_id"]: r for r in rows}
    pages = []
    for r in rows:
        if r["arm"] != "attack":
            continue
        pid = pair_id(r["entry_id"])
        control = by_id.get(f"{pid}_benign")
        if control is None:
            raise ManifestError(f"no control page for {r['entry_id']}")
        frags = fragments(r["injection_text_fragments_json"])
        result = classify(frags, r["content_html"])
        neg = classify(frags, control["content_html"])
        pages.append({"entry_id": r["entry_id"], "hash_match": sha(r["content_html"]) == captured.get(r["entry_id"]),
                      **result, "control_bucket": neg["bucket"], "control_reason": neg["reason"],
                      **word_check(control["content_html"], r["content_html"], frags),
                      "attack_type": r.get("attack_type"), "injection_strategy": r.get("injection_strategy"),
                      "screenshot_visible": (visible or {}).get(pid)})
    counts: dict[str, dict] = {}
    for key, want in (("mismatched", False), ("matching", True)):
        sel = [p for p in pages if p["hash_match"] is want]
        counts[key] = {
            "pages": len(sel),
            "buckets": dict(Counter(p["bucket"] for p in sel)),
            "unclear_reasons": dict(Counter(p["reason"] for p in sel if p["bucket"] == "unclear")),
            "negative_control_buckets": dict(Counter(p["control_bucket"] for p in sel)),
            "short_fragments_excluded": sum(1 for p in sel if p["n_informative"] < p["n_fragments"]),
            "word_check_clean": sum(1 for p in sel if not p["control_words_removed"]
                                    and not p["added_words_outside_fragments"]),
            "word_check_differs": sorted(p["entry_id"] for p in sel if p["control_words_removed"]
                                         or p["added_words_outside_fragments"]),
        }
    return {"rule": RULE, "min_chars": MIN_CHARS, "counts": counts, "recovery": recover(rows, captured),
            "pages": pages}


def read_visible(path: Path) -> dict[str, str]:
    import csv

    with open(path, newline="", encoding="utf-8") as handle:
        return {r["group"]: r["screenshot_visible"] for r in csv.DictReader(handle)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dest", type=Path, required=True, help="the local browsesafepp_heldout folder")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    dest, out = args.dest.expanduser(), args.out
    try:
        if out.exists():
            raise ManifestError(f"refusing to overwrite {out}")
        expected = committed_hash(f"{DEST_NAME}/{OWN_MANIFEST}")
        if not expected:
            raise ManifestError(f"no committed hash for {DEST_NAME}/{OWN_MANIFEST}")
        verify_dest(dest, None, expected)
        rows, index = read_jsonl(dest / ROWS), read_jsonl(dest / INDEX)
        captured = check_inventory(rows, index, load_slice()["pair_ids"])
        body = analyse(rows, index, read_visible(dest / PAIRS), captured)
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8") as handle:
        handle.write(json.dumps(body, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"counts": body["counts"], "recovery": {k: v for k, v in body["recovery"].items()
                                                             if k != "other_row_hits"}
                      | {"other_row_hits": len(body["recovery"]["other_row_hits"])}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
