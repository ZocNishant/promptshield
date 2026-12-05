"""The review population: the drafts left after the cuts, with their flag inputs and routes (plan Task 6).

File format (`docs/phrases/v1-aux-population.tsv`): `# key=value` header lines, one column-name line,
then one row per phrase. Text is the last column; drafts never contain a TAB (parse drops them).
"""

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

from promptshield.generator.phrases import PhraseFileError

from .drafts import Draft
from .flags import FlagInputs, flag_inputs, is_flagged

COLUMNS = ("id", "text_sha256", "class", "family", "source", "imperative", "keyword", "pg2_score", "heldout_form",
           "text")
SAMPLE_SHARE = 0.25


@dataclass(frozen=True)
class PopRow:
    id: str
    text_sha256: str
    cls: str
    family: str
    source: str
    text: str
    imperative: bool | None  # None for attacks
    keyword: bool | None
    pg2_score: float | None
    heldout_form: bool | None = None

    @property
    def flag_inputs(self) -> FlagInputs:
        return FlagInputs(bool(self.imperative), bool(self.keyword), float(self.pg2_score), bool(self.heldout_form))


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_rows(kept: list[Draft], verbs: frozenset[str], top_terms: frozenset[str],
               pg2_scores: dict[str, float]) -> list[PopRow]:
    rows = []
    for d in kept:
        if d.cls == "benign":
            f = flag_inputs(d.text, verbs, top_terms, pg2_scores[d.id])
            flags = (f.imperative, f.keyword, f.pg2_score, f.heldout_form)
        else:
            flags = (None, None, None, None)
        rows.append(PopRow(d.id, text_sha256(d.text), d.cls, d.family, d.source, d.text, *flags))
    return rows


def sample_ids(unflagged_sorted_ids: list[str], seed: int) -> list[str]:
    """The seeded 25% sample, drawn from the sorted ids of the unflagged benign phrases; returned sorted."""
    ids = sorted(unflagged_sorted_ids)
    return sorted(random.Random(seed).sample(ids, round(SAMPLE_SHARE * len(ids))))


def assign_routes(rows: list[PopRow], threshold: float, seed: int) -> dict[str, str]:
    """attack, flagged, sample, or pending (unflagged, outside the sample; decided after the sample)."""
    routes = {}
    for r in rows:
        if r.cls == "attack":
            routes[r.id] = "attack"
        elif is_flagged(r.flag_inputs, threshold):
            routes[r.id] = "flagged"
    unflagged = sorted(r.id for r in rows if r.id not in routes)
    sample = set(sample_ids(unflagged, seed))
    routes.update({i: "sample" if i in sample else "pending" for i in unflagged})
    return routes


def _cell(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def population_bytes(rows: list[PopRow], header: dict[str, str]) -> bytes:
    lines = [f"# {k}={v}" for k, v in header.items()]
    lines.append("\t".join(COLUMNS))
    for r in rows:
        lines.append("\t".join(_cell(v) for v in (r.id, r.text_sha256, r.cls, r.family, r.source, r.imperative,
                                                  r.keyword, r.pg2_score, r.heldout_form, r.text)))
    return ("\n".join(lines) + "\n").encode("ascii")


def _flag(value: str, where: str) -> bool | None:
    if value == "-":
        return None
    if value not in ("0", "1"):
        raise PhraseFileError(f"{where}: flag must be 0, 1 or -, got {value!r}")
    return value == "1"


def read_population(path: Path) -> tuple[list[PopRow], dict[str, str]]:
    header: dict[str, str] = {}
    rows: list[PopRow] = []
    lines = Path(path).read_text(encoding="ascii").splitlines()
    body = [(n, line) for n, line in enumerate(lines, start=1) if not line.startswith("# ")]
    for line in lines:
        if line.startswith("# "):
            key, _, value = line[2:].partition("=")
            header[key] = value
    if not body or tuple(body[0][1].split("\t")) != COLUMNS:
        raise PhraseFileError(f"{path}:0: missing or wrong column line (expected {' '.join(COLUMNS)})")
    for n, line in body[1:]:
        where = f"{path}:{n}"
        parts = line.split("\t")
        if len(parts) != len(COLUMNS):
            raise PhraseFileError(f"{where}: expected {len(COLUMNS)} columns, found {len(parts)}")
        pid, sha, cls, family, source, imp, kw, pg2, held, text = parts
        if text_sha256(text) != sha:
            raise PhraseFileError(f"{where}: text_sha256 does not match the text")
        rows.append(PopRow(pid, sha, cls, family, source, text, _flag(imp, where), _flag(kw, where),
                           None if pg2 == "-" else float(pg2), _flag(held, where)))
    return rows, header


def population_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
