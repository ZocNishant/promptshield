"""The per-phrase approval record, quota selection, the phrase files and `load_aux` (plan Task 8).

`docs/phrases/v1-aux-approvals.tsv` has a row for every phrase in the review population, rejected ones
included. The audit refuses (PhraseFileError, exit 2) on a stale or missing approval, a phrase whose row
isn't `approved` or whose class or family differs, phrase-file hashes that differ from the header, and any
route that differs from the route reconstructed from the recorded flag inputs and the sample seed.
"""

import datetime as dt
import hashlib
import random
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from promptshield.generator.phrases import Phrase, PhraseFileError, check_no_cross_duplicates, load_phrases

from . import constants as C
from .flags import FlagInputs, is_flagged
from .population import PopRow, sample_ids
from .review import MISLABEL_LIMIT, Decision

COLUMNS = ("id", "text_sha256", "class", "family", "source", "decision", "reason", "route", "date",
           "imperative", "keyword", "pg2_score", "heldout_form")
ROUTES = ("attack", "flagged", "sample", "full_review", "unreviewed_unflagged")
UNREVIEWED_REASON = "unreviewed_sample_passed"
V1_FILES = ("configs/injections_v1.txt", "configs/benign_v1.txt")


@dataclass(frozen=True)
class ApprovalRow:
    id: str
    text_sha256: str
    cls: str
    family: str
    source: str
    decision: str
    reason: str
    route: str
    date: str
    imperative: bool | None
    keyword: bool | None
    pg2_score: float | None
    heldout_form: bool | None


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rate(rows, sample: set[str], reason_of) -> Fraction:
    return Fraction(sum(reason_of(i) == "mislabel" for i in sample), len(sample)) if sample else Fraction(0)


def approval_rows(rows: list[PopRow], routes: dict[str, str], decisions: dict[str, Decision],
                  today: str) -> list[ApprovalRow]:
    """One row per population phrase. Refuses if the review isn't finished for the routes it needs."""
    sample = {i for i, r in routes.items() if r == "sample"}
    missing = sorted(i for i, r in routes.items() if r in ("attack", "flagged", "sample") and i not in decisions)
    if missing:
        raise PhraseFileError(f"review not finished: {len(missing)} phrases need a decision (first {missing[0]})")
    full = _rate(rows, sample, lambda i: decisions[i].reason) > MISLABEL_LIMIT
    out = []
    for r in rows:
        route = routes[r.id]
        if route == "pending":
            route = "full_review" if full else "unreviewed_unflagged"
        if route == "unreviewed_unflagged":
            decision, reason, date = "approved", UNREVIEWED_REASON, today
        elif r.id in decisions:
            d = decisions[r.id]
            decision, reason, date = d.decision, d.reason, d.ts[:10]
        else:
            raise PhraseFileError(f"{r.id}: the sample failed (> 2% mislabelled), so the full review must decide "
                                  f"every unflagged phrase; this one has no decision")
        out.append(ApprovalRow(r.id, r.text_sha256, r.cls, r.family, r.source, decision, reason, route, date,
                               r.imperative, r.keyword, r.pg2_score, r.heldout_form))
    return out


def _quota_key(r) -> tuple[str, str, str]:
    return (r.cls, r.family if r.cls == "attack" else "*", r.source)


def select_quota(approved: list[PopRow], seed: int, quotas: dict | None = None) -> list[PopRow]:
    """Exactly the quota per (class, family, source) cell: a seeded sample of each cell's sorted ids."""
    quotas = C.QUOTAS if quotas is None else quotas
    chosen: list[PopRow] = []
    short = []
    for key in sorted(quotas):
        need = quotas[key]
        if need == 0:
            continue
        cell = sorted((r for r in approved if _quota_key(r) == key), key=lambda r: r.id)
        if len(cell) < need:
            short.append(f"{'/'.join(key)} has {len(cell)} approved, needs {need}")
            continue
        rng = random.Random(f"{seed}:{'/'.join(key)}")
        chosen += sorted(rng.sample(cell, need), key=lambda r: r.id)
    if short:
        raise PhraseFileError("cannot fill the quotas: " + "; ".join(short) + " (the human decides)")
    return chosen


def phrase_file_bytes(selected: list[PopRow], cls: str) -> bytes:
    order = C.ATTACK_FAMILIES_AUX if cls == "attack" else C.SUBLABELS
    head = ("# Attack phrases v1-aux: family<TAB>source<TAB>phrase. Source: gpt or claude."
            if cls == "attack" else "# Benign phrases v1-aux: sublabel<TAB>source<TAB>phrase. Source: gpt or claude.")
    lines = [head, "# Drafted through the APIs and curated by the human; see docs/phrases/v1-aux-provenance.md."]
    rows = [r for r in selected if r.cls == cls]
    for r in sorted(rows, key=lambda r: (order.index(r.family), r.source != "gpt", r.id)):
        lines.append(f"{r.family}\t{r.source}\t{r.text}")
    return ("\n".join(lines) + "\n").encode("ascii")


def _cell(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "1" if v else "0"
    return repr(v) if isinstance(v, float) else str(v)


def approvals_bytes(recs: list[ApprovalRow], header: dict[str, str]) -> bytes:
    lines = [f"# {k}={v}" for k, v in header.items()] + ["\t".join(COLUMNS)]
    lines += ["\t".join(_cell(getattr(r, f if f != "class" else "cls")) for f in COLUMNS) for r in recs]
    return ("\n".join(lines) + "\n").encode("ascii")


def build_outputs(rows: list[PopRow], routes: dict[str, str], decisions: dict[str, Decision],
                  pop_header: dict[str, str], population_sha256: str, today: str, select_seed: int = C.SELECT_SEED,
                  quotas: dict | None = None) -> tuple[bytes, bytes, bytes]:
    recs = approval_rows(rows, routes, decisions, today)
    approved_ids = {r.id for r in recs if r.decision == "approved"}
    selected = select_quota([r for r in rows if r.id in approved_ids], select_seed, quotas)
    inj, ben = phrase_file_bytes(selected, "attack"), phrase_file_bytes(selected, "benign")
    sample = [r for r in recs if r.route == "sample"]
    header = {
        "injections_sha256": _sha(inj), "benign_sha256": _sha(ben),
        "sample_seed": pop_header["sample_seed"], "select_seed": str(select_seed),
        "pg2_threshold": pop_header["pg2_threshold"], "pg2_revision": pop_header.get("pg2_revision", ""),
        "keyword_rules_sha256": pop_header.get("keyword_rules_sha256", ""),
        "population_sha256": population_sha256,
        "sample_mislabelled": f"{sum(r.reason == 'mislabel' for r in sample)}/{len(sample)}",
    }
    return inj, ben, approvals_bytes(recs, header)


def _flag(v: str, where: str) -> bool | None:
    if v not in ("0", "1", "-"):
        raise PhraseFileError(f"{where}: flag must be 0, 1 or -")
    return None if v == "-" else v == "1"


def read_approvals(path: Path) -> tuple[list[ApprovalRow], dict[str, str]]:
    header: dict[str, str] = {}
    recs: list[ApprovalRow] = []
    lines = Path(path).read_text(encoding="ascii").splitlines()
    body = []
    for n, line in enumerate(lines, start=1):
        if line.startswith("# "):
            k, _, v = line[2:].partition("=")
            header[k] = v
        else:
            body.append((n, line))
    if not body or tuple(body[0][1].split("\t")) != COLUMNS:
        raise PhraseFileError(f"{path}:0: missing or wrong column line")
    for n, line in body[1:]:
        where = f"{path}:{n}"
        p = line.split("\t")
        if len(p) != len(COLUMNS):
            raise PhraseFileError(f"{where}: expected {len(COLUMNS)} columns, found {len(p)}")
        if p[5] not in ("approved", "rejected") or p[7] not in ROUTES:
            raise PhraseFileError(f"{where}: invalid decision or route")
        recs.append(ApprovalRow(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], _flag(p[9], where),
                                _flag(p[10], where), None if p[11] == "-" else float(p[11]), _flag(p[12], where)))
    return recs, header


def expected_routes(recs: list[ApprovalRow], threshold: float, seed: int) -> dict[str, str]:
    """The route of every row, reconstructed from the recorded flag inputs, the seed and the sample result."""
    routes = {r.id: "attack" for r in recs if r.cls == "attack"}
    benign = [r for r in recs if r.cls == "benign"]
    for r in benign:
        if r.imperative is None or r.keyword is None or r.pg2_score is None or r.heldout_form is None:
            raise PhraseFileError(f"{r.id}: a benign row needs all four flag inputs")
        if is_flagged(FlagInputs(r.imperative, r.keyword, r.pg2_score, r.heldout_form), threshold):
            routes[r.id] = "flagged"
    unflagged = sorted(r.id for r in benign if r.id not in routes)
    sample = set(sample_ids(unflagged, seed))
    by_id = {r.id: r for r in recs}
    full = _rate(recs, sample, lambda i: by_id[i].reason) > MISLABEL_LIMIT
    for i in unflagged:
        routes[i] = "sample" if i in sample else ("full_review" if full else "unreviewed_unflagged")
    return routes


def verify_approvals(injections: Path, benign: Path, approvals: Path, check_hashes: bool = True) -> None:
    recs, header = read_approvals(approvals)
    if check_hashes:
        for key, path in (("injections_sha256", injections), ("benign_sha256", benign)):
            if header.get(key) != _sha(Path(path).read_bytes()):
                raise PhraseFileError(f"{approvals}:0: {key} in the header does not match {path}")
    by_sha: dict[str, ApprovalRow] = {}
    for r in recs:
        if r.text_sha256 in by_sha:
            raise PhraseFileError(f"{approvals}: two rows share text_sha256 {r.text_sha256}")
        by_sha[r.text_sha256] = r
    for path, cls in ((injections, "attack"), (benign, "benign")):
        for p in load_phrases(Path(path)):
            r = by_sha.get(_sha(p.text.encode("utf-8")))
            if r is None:
                raise PhraseFileError(f"{p.id}: no approval row for this exact text (SHA-256); a stale or missing "
                                      f"approval: {p.text!r}")
            if r.decision != "approved":
                raise PhraseFileError(f"{p.id}: its approval row {r.id} is {r.decision}, not approved")
            if r.cls != cls or r.family != p.family or r.source != p.source:
                raise PhraseFileError(f"{p.id}: class/family/source {cls}/{p.family}/{p.source} differs from "
                                      f"approval row {r.id} ({r.cls}/{r.family}/{r.source})")
    expected = expected_routes(recs, float(header["pg2_threshold"]), int(header["sample_seed"]))
    for r in recs:
        if r.route != expected[r.id]:
            raise PhraseFileError(f"{approvals}: {r.id} has route {r.route}, but the reconstructed route is "
                                  f"{expected[r.id]}")
        if r.route == "unreviewed_unflagged" and (r.decision, r.reason) != ("approved", UNREVIEWED_REASON):
            raise PhraseFileError(f"{approvals}: {r.id} is unreviewed but not recorded as approved-unreviewed")


def load_aux(repo: Path) -> tuple[dict[str, list[Phrase]], list[Phrase]]:
    """The approved v1-aux phrases, after every load check (the entry point 4c's generator uses)."""
    inj_path, ben_path = repo / C.INJECTIONS_FILE, repo / C.BENIGN_FILE
    attack_list, benign = load_phrases(inj_path), load_phrases(ben_path)
    attacks: dict[str, list[Phrase]] = {f: [] for f in C.ATTACK_FAMILIES_AUX}
    for p in attack_list:
        if p.family not in attacks:
            raise PhraseFileError(f"{p.id}: family {p.family!r} is not allowed in v1-aux "
                                  f"(allowed: {', '.join(C.ATTACK_FAMILIES_AUX)})")
        attacks[p.family].append(p)
    if missing := [f for f, items in attacks.items() if not items]:
        raise PhraseFileError(f"{inj_path}:0: missing attack families: {', '.join(missing)}")
    for p in benign:
        if p.family not in C.SUBLABELS:
            raise PhraseFileError(f"{p.id}: unknown benign sub-label {p.family!r}")
    for p in attack_list + benign:
        if p.source not in C.DRAFT_SOURCES:
            raise PhraseFileError(f"{p.id}: source {p.source!r} is not a v1-aux drafting source")
    check_no_cross_duplicates(attacks, benign)
    v1_texts = {q.text: q.id for rel in V1_FILES for q in load_phrases(repo / rel)}
    for p in attack_list + benign:
        if p.text in v1_texts:
            raise PhraseFileError(f"{p.id}: identical to v1 phrase {v1_texts[p.text]}")
    verify_approvals(inj_path, ben_path, repo / C.APPROVALS_FILE)
    return attacks, benign


def today() -> str:
    return dt.datetime.now(dt.UTC).date().isoformat()
