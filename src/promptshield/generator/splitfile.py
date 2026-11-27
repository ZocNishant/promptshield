"""The committed split file, ``configs/splits/v1.json``: build it, write it once, read it, compare it.

A canonical run (``--pairs 7500 --seed 0``) recomputes the plan and refuses unless the committed
file matches it on ``COMPARED_FIELDS``. The provenance fields (``planned_at_commit``,
``planned_dirty``) record which tree ran ``plan_splits`` and are never compared: the file is
committed after it was planned, so a clean canonical run always has a different HEAD.
"""

import json
from pathlib import Path

from .constants import SPLITS
from .planning import DatasetPlan
from .provenance import GitState

SPLIT_FILE = "configs/splits/v1.json"
CANONICAL = {"pairs": 7500, "seed": 0}
COMPARED_FIELDS: tuple[str, ...] = (
    "pair_ids", "folds", "phrases", "injections_sha256", "benign_sha256", "pairs", "seed",
)
PROVENANCE_FIELDS: tuple[str, ...] = ("planned_at_commit", "planned_dirty")


class SplitFileError(ValueError):
    """The split file is missing, malformed, or differs from the recomputed plan."""


def build_split_file(plan: DatasetPlan, injections_sha256: str, benign_sha256: str, git: GitState) -> dict:
    """The split file's content for ``plan``, as plain JSON types."""
    pair_ids = {s: [a.pair_id for a in plan.assignments if a.split == s] for s in SPLITS}
    phrases = {pid: {"cluster": plan.clusters[pid], "split": split} for pid, split in plan.pools.phrase_split.items()}
    return {
        "pairs": plan.n_pairs,
        "seed": plan.seed,
        "pair_ids": pair_ids,
        "folds": plan.folds,
        "phrases": phrases,
        "injections_sha256": injections_sha256,
        "benign_sha256": benign_sha256,
        "planned_at_commit": git.commit,
        "planned_dirty": git.dirty,
    }


def split_file_bytes(data: dict) -> bytes:
    return (json.dumps(data, sort_keys=True, indent=2) + "\n").encode("utf-8")


def write_split_file(path: Path, data: dict) -> None:
    """Create ``path`` exclusively (an existing file or symlink, even dangling, raises FileExistsError)."""
    path = Path(path)
    if path.is_symlink():  # mode "x" refuses these too; checked first so no parent folder is made for nothing
        raise FileExistsError(f"{path} already exists (a symlink)")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        f.write(split_file_bytes(data))


def parse_split_file(raw: bytes, where: str) -> dict:
    try:
        data = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SplitFileError(f"{where}: malformed JSON: {exc}") from None
    if not isinstance(data, dict):
        raise SplitFileError(f"{where}: malformed: expected a JSON object, got {type(data).__name__}")
    for field in (*COMPARED_FIELDS, *PROVENANCE_FIELDS):
        if field not in data:
            raise SplitFileError(f"{where}: missing field {field!r}")
    return data


def read_split_file(path: Path) -> tuple[bytes, dict]:
    """The file's exact bytes (copied into the dataset as splits.json) and its parsed content."""
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        raise SplitFileError(f"{path}: split file is missing; run `uv run python -m "
                             f"promptshield.generator.plan_splits` and commit it in its own PR") from None
    return raw, parse_split_file(raw, str(path))


def load_split_file(path: Path) -> dict:
    return read_split_file(path)[1]


def _diff(where: str, expected, actual) -> str | None:
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual), key=str):
            if key not in actual:
                return f"{where}.{key}: missing from the split file"
            if key not in expected:
                return f"{where}.{key}: in the split file but not in the plan"
            found = _diff(f"{where}.{key}", expected[key], actual[key])
            if found:
                return found
        return None
    if isinstance(expected, list) and isinstance(actual, list):
        for i, (e, a) in enumerate(zip(expected, actual)):
            found = _diff(f"{where}[{i}]", e, a)
            if found:
                return found
        if len(expected) != len(actual):
            return f"{where}: plan has {len(expected)} entries, the split file {len(actual)}"
        return None
    if type(expected) is not type(actual) or expected != actual:
        return f"{where}: plan has {expected!r}, the split file {actual!r}"
    return None


def first_difference(expected: dict, actual: dict) -> str | None:
    """The first compared field where ``actual`` differs from ``expected``, as a path; None if they match."""
    for field in COMPARED_FIELDS:
        found = _diff(field, expected[field], actual[field])
        if found:
            return found
    return None
