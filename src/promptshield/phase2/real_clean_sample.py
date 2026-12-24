"""Real clean set: site sample, cells, reserve queues and the dev/final assignment, before capture
(Phase 2 spec, "Real clean set" and "Dev and final portions"; follow-up issue 3).

Rule (``RULE``):
- Candidates: Tranco entries with rank in a stratum that are their own registered domain (pinned Public Suffix
  List, ``psl.py``) and are not in the UT1 ``adult`` list (the domain or any parent of it). A Tranco entry that
  is a public suffix (``github.io``) or a subdomain is skipped and counted. A duplicate domain is refused.
- Strata: ranks 1-10,000 and 10,001-1,000,000. The size is split evenly (odd: the first stratum gets the extra);
  within a stratum, home and inner likewise (home gets the extra); within each stratum x kind, the final count is
  ceil(share x quota) (rounds toward final) and the rest is dev.
- Order: each stratum's candidates sorted by rank, then shuffled with a seed derived from (seed, "order",
  stratum). The first ``quota`` are the initial sample; the rest, in order, is the stratum's **reserve queue**.
- Cells: the stratum's list of cell labels (kind x portion, exact counts) is shuffled with a seed derived from
  (seed, "cells", stratum) and given to the initial sample in order.
- A dropped domain's cell passes to the next unused reserve domain of the same stratum (``real_clean_capture``).

Written once (refused if present):
- ``configs/phase2/real_clean/assignment_dev.csv`` (repo): the initial sample's dev rows.
- ``<final-dir>/assignment_final.csv`` (the human's final folder, never the repo): the final rows.
- ``configs/phase2/real_clean/sample.json`` (repo): inputs and their hashes, the rule, counts, and the SHA-256
  of both assignment files. The reserve is not written: it is recomputed from the same inputs at capture, and
  the recomputed assignment must hash to the recorded values.

Usage:
    uv run python -m promptshield.phase2.real_clean_sample \\
        --tranco top-1m.csv.zip --tranco-id <ID> --tranco-date YYYY-MM-DD \\
        --blocklist adult.tar.gz --blocklist-version <version> \\
        --final-dir "<...>/promptshield-phase2-final/real_clean" [--seed 20261222] [--size 3000]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import sys
import tarfile
import zipfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from promptshield.phase2 import psl
from promptshield.phase2.fetch import REPO_ROOT, now
from promptshield.phase2.manifest import ManifestError, sha256_file

CONFIG_DIR = REPO_ROOT / "configs" / "phase2" / "real_clean"
SAMPLE_JSON = "sample.json"
ASSIGN_DEV = "assignment_dev.csv"
ASSIGN_FINAL = "assignment_final.csv"
SEED = 20261222
SIZE = 3000
FINAL_SHARE = Fraction(2, 3)
STRATA = (("top10k", 1, 10_000), ("tail", 10_001, 1_000_000))
KINDS = ("home", "inner")
ASSIGN_COLUMNS = ["stratum", "position", "rank", "domain", "page_kind", "portion"]
RULE_VERSION = "real-clean-sample-v1"
RULE = ("candidates = Tranco entries in a stratum's rank range that are their own registered domain (pinned PSL, "
        "ICANN + private) and not in UT1 adult (self or any parent); size split evenly over strata, then kinds "
        "(first gets the extra); final per stratum x kind = ceil(share x quota); per stratum: candidates by rank, "
        "shuffled with Random(derive(seed, 'order', stratum)); first quota = initial sample, rest = reserve queue "
        "in order; cell labels shuffled with Random(derive(seed, 'cells', stratum)) onto the initial sample; a "
        "dropped domain's cell passes to the next unused reserve domain of its stratum")


@dataclass(frozen=True)
class Cell:
    stratum: str
    kind: str
    portion: str

    def name(self) -> str:
        return f"{self.stratum}/{self.kind}/{self.portion}"


@dataclass(frozen=True)
class Candidate:
    stratum: str
    position: int
    rank: int
    domain: str


def derive(seed: int, *parts: str) -> int:
    """A sub-seed from (seed, parts): the first 8 bytes of SHA-256, so it never depends on Python's hash."""
    text = "|".join([str(seed), *parts])
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def check_size(size: int, share: Fraction) -> None:
    if not isinstance(size, int) or size <= 0:
        raise ManifestError(f"size must be a positive integer, got {size!r}")
    if not 0 < share < 1:
        raise ManifestError(f"final share must lie strictly between 0 and 1, got {share}")


def split_even(n: int, k: int) -> list[int]:
    """``n`` split into ``k`` near-equal parts; the first parts get the extras."""
    return [n // k + (1 if i < n % k else 0) for i in range(k)]


def quotas(size: int, share: Fraction) -> dict[Cell, int]:
    """Exact kept-page quota per cell."""
    check_size(size, share)
    out: dict[Cell, int] = {}
    for (stratum, _, _), s_n in zip(STRATA, split_even(size, len(STRATA)), strict=True):
        for kind, k_n in zip(KINDS, split_even(s_n, len(KINDS)), strict=True):
            final = math.ceil(share * k_n)
            out[Cell(stratum, kind, "final")] = final
            out[Cell(stratum, kind, "dev")] = k_n - final
    return out


# --- inputs ------------------------------------------------------------------------------------------------


def _text_lines(data: bytes, name: str) -> list[str]:
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    return data.decode("utf-8").replace("\r\n", "\n").split("\n")


def read_tranco(path: Path) -> list[tuple[int, str]]:
    """``rank,domain`` rows from a Tranco CSV, or from the single CSV inside a Tranco zip. Domains in IDNA form.
    Refuses a duplicate domain, a duplicate or non-positive rank, or a malformed row (with its line number)."""
    path = Path(path)
    data = path.read_bytes()
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith(".csv")]
            if len(names) != 1:
                raise ManifestError(f"{path}: expected one CSV in the zip, found {names}")
            data = z.read(names[0])
    out, seen_d, seen_r = [], set(), set()
    for n, line in enumerate(_text_lines(data, str(path)), 1):
        if not line.strip():
            continue
        parts = line.split(",")
        if len(parts) != 2 or not parts[0].strip().isdigit():
            raise ManifestError(f"{path}: line {n}: expected 'rank,domain', got {line[:80]!r}")
        rank, domain = int(parts[0]), psl.to_ascii(parts[1])
        if rank <= 0 or rank in seen_r:
            raise ManifestError(f"{path}: line {n}: bad or duplicate rank {rank}")
        if domain in seen_d:
            raise ManifestError(f"{path}: line {n}: duplicate domain {domain}")
        seen_d.add(domain)
        seen_r.add(rank)
        out.append((rank, domain))
    return sorted(out)


def read_blocklist(path: Path) -> frozenset[str]:
    """Domains of the UT1 ``adult`` category: the ``adult/domains`` member of ``adult.tar.gz`` (or of the full
    ``blacklists.tar.gz``), or a plain ``domains`` file. Lower-case IDNA form."""
    path = Path(path)
    if tarfile.is_tarfile(path):
        with tarfile.open(path) as t:
            members = [m for m in t.getmembers() if m.isfile() and m.name.rstrip("/").endswith("adult/domains")]
            if len(members) != 1:
                raise ManifestError(f"{path}: expected one adult/domains member, found {[m.name for m in members]}")
            data = t.extractfile(members[0]).read()
    else:
        data = path.read_bytes()
    out = set()
    for line in _text_lines(data, str(path)):
        line = line.strip()
        if line and not line.startswith("#"):
            try:
                out.add(psl.to_ascii(line))
            except psl.PSLError:
                continue  # a malformed blocklist line cannot match a valid Tranco domain
    if not out:
        raise ManifestError(f"{path}: blocklist is empty")
    return frozenset(out)


def blocked(domain: str, blocklist: frozenset[str]) -> bool:
    labels = domain.split(".")
    return any(".".join(labels[i:]) in blocklist for i in range(len(labels) - 1))


def candidates(tranco: list[tuple[int, str]], blocklist: frozenset[str]) -> tuple[dict[str, list], dict]:
    """Per stratum, (rank, domain) candidates sorted by rank; and the exclusion counts."""
    by_stratum: dict[str, list[tuple[int, str]]] = {s: [] for s, _, _ in STRATA}
    counts = {"out_of_range": 0, "not_registered_domain": 0, "blocklisted": 0}
    for rank, domain in tranco:
        stratum = next((s for s, lo, hi in STRATA if lo <= rank <= hi), None)
        if stratum is None:
            counts["out_of_range"] += 1
            continue
        try:
            reg = psl.registered_domain(domain)
        except psl.PSLError:
            reg = None
        if reg != domain:
            counts["not_registered_domain"] += 1
            continue
        if blocked(domain, blocklist):
            counts["blocklisted"] += 1
            continue
        by_stratum[stratum].append((rank, domain))
    return by_stratum, counts


# --- the plan ----------------------------------------------------------------------------------------------


@dataclass
class Plan:
    order: dict[str, list[Candidate]]  # per stratum: initial sample, then reserve
    initial_cells: dict[str, list[Cell]]  # per stratum: the cell of each initial position
    quotas: dict[Cell, int]

    def initial(self, stratum: str) -> list[tuple[Candidate, Cell]]:
        cells = self.initial_cells[stratum]
        return list(zip(self.order[stratum][:len(cells)], cells, strict=True))

    def rows(self, portion: str) -> list[dict]:
        out = []
        for s, _, _ in STRATA:
            for c, cell in self.initial(s):
                if cell.portion == portion:
                    out.append({"stratum": s, "position": c.position, "rank": c.rank, "domain": c.domain,
                                "page_kind": cell.kind, "portion": portion})
        return out


def build_plan(by_stratum: dict[str, list[tuple[int, str]]], seed: int = SEED, size: int = SIZE,
               share: Fraction = FINAL_SHARE) -> Plan:
    if not isinstance(seed, int) or seed < 0:
        raise ManifestError(f"seed must be a non-negative integer, got {seed!r}")
    q = quotas(size, share)
    order, cells = {}, {}
    for stratum, _, _ in STRATA:
        pool = sorted(by_stratum[stratum])
        need = sum(n for c, n in q.items() if c.stratum == stratum)
        if len(pool) < need:
            raise ManifestError(f"stratum {stratum}: {len(pool)} candidates, fewer than its quota {need}")
        random.Random(derive(seed, "order", stratum)).shuffle(pool)
        order[stratum] = [Candidate(stratum, i, r, d) for i, (r, d) in enumerate(pool)]
        labels = [c for c in sorted(q, key=lambda c: (KINDS.index(c.kind), c.portion != "final"))
                  if c.stratum == stratum for _ in range(q[c])]
        random.Random(derive(seed, "cells", stratum)).shuffle(labels)
        cells[stratum] = labels
    return Plan(order, cells, q)


def csv_bytes(rows: list[dict], columns: list[str]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def read_csv_strict(path: Path, key: str | None = None) -> list[dict]:
    """A CSV we wrote: UTF-8 without BOM, ``\\n`` line endings, no duplicate ``key``. Refusals name the line."""
    return parse_csv_strict(Path(path).read_bytes(), path, key)


def parse_csv_strict(data: bytes, path: Path | str, key: str | None = None) -> list[dict]:
    """``read_csv_strict`` on bytes already read; ``path`` only names them in an error."""
    if data.startswith(b"\xef\xbb\xbf"):
        raise ManifestError(f"{path}: line 1: byte-order mark")
    for n, line in enumerate(data.split(b"\n"), 1):
        if line.endswith(b"\r"):
            raise ManifestError(f"{path}: line {n}: CRLF line ending")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ManifestError(f"{path}: not UTF-8: {exc}") from exc
    rows = list(csv.DictReader(io.StringIO(text, newline="")))
    if key is not None:
        seen = set()
        for n, r in enumerate(rows, 2):
            if r[key] in seen:
                raise ManifestError(f"{path}: line {n}: duplicate {key} {r[key]}")
            seen.add(r[key])
    return rows


def write_once(path: Path, data: bytes) -> str:
    """Write ``data`` to ``path`` atomically and never over an existing file; return its SHA-256."""
    import os
    import tempfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise ManifestError(f"refusing to overwrite {path}; delete it by hand to redo")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError as exc:
            raise ManifestError(f"refusing to overwrite {path}; it appeared while writing") from exc
    finally:
        os.unlink(tmp)
    return hashlib.sha256(data).hexdigest()


def check_final_dir(final_dir: Path, repo_root: Path = REPO_ROOT) -> Path:
    """The final folder must be outside the repository and say "final" in its path, so it can never be a
    working folder by mistake. Created if missing (its parent must exist)."""
    final_dir = Path(final_dir).expanduser()
    if final_dir.is_symlink():
        raise ManifestError(f"symlink refused: {final_dir}")
    if not final_dir.parent.resolve().is_dir():
        raise ManifestError(f"parent folder not found: {final_dir.parent}")
    resolved = final_dir.parent.resolve() / final_dir.name
    root = Path(repo_root).resolve()
    if resolved == root or root in resolved.parents:
        raise ManifestError(f"final folder {resolved} is inside the repository {root}")
    if not any("final" in part.lower() for part in resolved.parts):
        raise ManifestError(f"final folder must have 'final' in its path: {resolved}")
    if resolved.exists() and not resolved.is_dir():
        raise ManifestError(f"not a folder: {resolved}")
    resolved.mkdir(exist_ok=True)
    return resolved


def inputs_header(tranco: Path, tranco_id: str, tranco_date: str, blocklist: Path, blocklist_version: str,
                  seed: int, size: int, share: Fraction) -> dict:
    if not tranco_id or not tranco_date or not blocklist_version:
        raise ManifestError("the Tranco list ID and date and the blocklist version are required")
    return {"tranco_list_id": tranco_id, "tranco_date": tranco_date, "tranco_sha256": sha256_file(Path(tranco)),
            "blocklist": "UT1 adult", "blocklist_version": blocklist_version,
            "blocklist_sha256": sha256_file(Path(blocklist)), "psl_version": psl.PSL_VERSION,
            "psl_sha256": psl.PSL_SHA256, "seed": seed, "size": size, "final_share": str(share),
            "strata": [list(s) for s in STRATA], "rule_version": RULE_VERSION, "rule": RULE}


def load_plan(tranco: Path, blocklist: Path, seed: int, size: int, share: Fraction) -> tuple[Plan, dict]:
    by_stratum, excluded = candidates(read_tranco(tranco), read_blocklist(blocklist))
    plan = build_plan(by_stratum, seed, size, share)
    counts = {"excluded": excluded, "candidates": {s: len(v) for s, v in by_stratum.items()},
              "quotas": {c.name(): n for c, n in plan.quotas.items()}}
    return plan, counts


def sample(tranco: Path, tranco_id: str, tranco_date: str, blocklist: Path, blocklist_version: str,
           final_dir: Path, seed: int = SEED, size: int = SIZE, share: Fraction = FINAL_SHARE,
           config_dir: Path = CONFIG_DIR, repo_root: Path = REPO_ROOT) -> dict:
    """Write the assignment files and ``sample.json``; return ``sample.json``'s body."""
    final_dir = check_final_dir(final_dir, repo_root)
    config_dir = Path(config_dir)
    for p in (config_dir / ASSIGN_DEV, config_dir / SAMPLE_JSON, final_dir / ASSIGN_FINAL):
        if p.exists() or p.is_symlink():
            raise ManifestError(f"refusing to overwrite {p}; the sample is written once")
    header = inputs_header(tranco, tranco_id, tranco_date, blocklist, blocklist_version, seed, size, share)
    plan, counts = load_plan(tranco, blocklist, seed, size, share)
    final_sha = write_once(final_dir / ASSIGN_FINAL, csv_bytes(plan.rows("final"), ASSIGN_COLUMNS))
    dev_sha = write_once(config_dir / ASSIGN_DEV, csv_bytes(plan.rows("dev"), ASSIGN_COLUMNS))
    body = {**header, **counts, "assignment_dev_sha256": dev_sha, "assignment_final_sha256": final_sha,
            "created_at": now()}
    write_once(config_dir / SAMPLE_JSON, (json.dumps(body, indent=1) + "\n").encode("utf-8"))
    return body


def parse_share(text: str) -> Fraction:
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise ManifestError(f"bad final share {text!r}") from exc


def add_input_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tranco", type=Path, required=True, help="Tranco list CSV or zip")
    p.add_argument("--blocklist", type=Path, required=True, help="UT1 adult.tar.gz or its domains file")
    p.add_argument("--final-dir", type=Path, required=True, help="the final folder (outside the repo)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--size", type=int, default=SIZE)
    p.add_argument("--final-share", default=str(FINAL_SHARE))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_input_args(parser)
    parser.add_argument("--tranco-id", required=True)
    parser.add_argument("--tranco-date", required=True)
    parser.add_argument("--blocklist-version", required=True)
    args = parser.parse_args(argv)
    try:
        for p in (args.tranco, args.blocklist):
            if not Path(p).is_file():
                raise ManifestError(f"input file not found: {p}")
        body = sample(args.tranco, args.tranco_id, args.tranco_date, args.blocklist, args.blocklist_version,
                      args.final_dir, args.seed, args.size, parse_share(args.final_share))
    except (ManifestError, psl.PSLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"sample written: {body['quotas']}; candidates {body['candidates']}; excluded {body['excluded']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
