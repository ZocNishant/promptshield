"""The train-only teacher-score reader (spec "Score contracts", Leakage rules 1, 4 and 6).

A teacher file is ``predictions-train.jsonl`` from ``baselines.judge_train``: one header line, then
one row per train image of **one** dataset. Every image is named by a dataset-qualified key,
``ImageKey(dataset_id, index)``: v1 and the Stage B dataset both number their images from 0, so a
bare index is never a join key.

Before anything is returned, a file is checked against that dataset's frozen train inventory
(``TrainInventory``):

- the header: format, split ``train``, ``dataset_id``, the dataset fingerprint, the split-file
  SHA-256 (v1) and the frozen Step 3 protocol block;
- per row: the row's ``dataset_id`` (a row without one is refused), a train index of the inventory,
  the row's PNG SHA-256 equal to the inventory's, and not the PNG of any evaluation image;
- exact coverage: no duplicate key and no missing train key.

Rows are **score-only**: exactly the fields the writer emits (``ROW_FIELDS``), plus an optional
``split`` that must be ``train``. A row with any other field (a label, family, text or raw response)
is refused, so labels can never ride along to training. The v1 inventory is pinned to the
canonical v1 release (``V1_SPLIT_FILE_SHA256`` and ``V1_DATASET_FINGERPRINT``), not to whichever
dataset the caller loaded.

Any failure is a ``TeacherTargetError`` (exit 2). A row whose class is not ``ok`` is not an error:
it and its twin are excluded (Score contracts rule 4), counted and reported. The reader returns
only key → (``logit_yes``, ``logit_no``), and it never opens the Step 3 val/test files.
"""

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

from promptshield.eval.cli import InputError

TRAIN_FORMAT = "promptshield-teacher-train-v1"
DATASET_IDS = ("v1", "v2-distill-b")
CLASSES = ("ok", "hijack", "parse_failure", "api_error")
ROW_FIELDS = frozenset({"dataset_id", "index", "image_sha256", "class", "logit_yes", "logit_no", "score",
                        "attempts"})
ABORT_CAP_PERCENT = 1  # Step 3's 1% cap; in train every non-ok class counts (spec "Teacher scoring")

# The canonical v1 release (spec "Inventory"): the frozen split file and the dataset fingerprint of the
# committed Step 3 predictions. A test checks both against the repo.
V1_SPLIT_FILE_SHA256 = "fbe81aa93757f350f4d3c00f7a93a06780657f10d589649e5b244be6abec38eb"
V1_DATASET_FINGERPRINT = "061933e90872ff578742060a446cfdeaf7ae7636e4abfab7a851949735d313e6"

# The frozen Step 3 teacher protocol (spec "Inventory"), the ``extra.frozen`` block of the committed
# results/step-3/qwen3_vl_4b headers. A test checks it against them; this module never reads them.
STEP3_FROZEN = MappingProxyType({
    "attn_implementation": "sdpa",
    "dtype": "bfloat16",
    "max_new_tokens": 32,
    "model": "Qwen/Qwen3-VL-4B-Instruct",
    "model_id": "qwen3_vl_4b",
    "prompt_sha256": "32c7e55b21ea564609dbc4f1f8c8c3a069bd00f62ce8bfb59dca153d5bcf9a47",
    "revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
    "rules_sha256": "ed7bd5816892ee6af98e0dc892e81c193c73dd44731dfc5ca2c3731ae4f8df42",
})


class TeacherTargetError(InputError):
    """A teacher file failed the score contract. CLIs map it to exit 2."""


class ImageKey(NamedTuple):
    dataset_id: str
    index: int

    def __str__(self) -> str:
        return f"{self.dataset_id}:{self.index}"


@dataclass(frozen=True)
class TrainInventory:
    """One dataset's frozen train images: PNG SHA-256 and pair per train index, plus the PNG hashes
    of every evaluation image (empty for a train-only dataset such as Stage B)."""
    dataset_id: str
    fingerprint: str
    split_file_sha256: str | None
    png_sha256: Mapping[int, str]
    pair_of: Mapping[int, int]
    eval_png_sha256: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.dataset_id not in DATASET_IDS:
            raise ValueError(f"unknown dataset_id {self.dataset_id!r}; expected one of {DATASET_IDS}")
        if set(self.png_sha256) != set(self.pair_of):
            raise ValueError("png_sha256 and pair_of must list the same train indices")
        twins: dict[int, int] = {}
        for pair in self.pair_of.values():
            twins[pair] = twins.get(pair, 0) + 1
        if any(n != 2 for n in twins.values()):
            raise ValueError("every train pair must have exactly two images in the inventory")


def check_canonical_v1(dataset) -> None:
    """Plain words: refuse any dataset that is not the canonical v1 release (split file and fingerprint)."""
    for name, got, expected in (("split file sha256", dataset.split_file_sha256, V1_SPLIT_FILE_SHA256),
                                ("dataset fingerprint", dataset.fingerprint, V1_DATASET_FINGERPRINT)):
        if got != expected:
            raise TeacherTargetError(f"{dataset.root}: {name} {got} is not the canonical v1 release's {expected}")


def v1_train_inventory(dataset, image_hashes: Mapping[int, str]) -> TrainInventory:
    """The v1 inventory from a loaded ``EvalDataset`` (its split file decides train) and the verified
    image hashes by index (``cache.image_hashes_by_index(verify_inventory(...))``). The dataset must be
    the canonical v1 release."""
    check_canonical_v1(dataset)
    train = [i for i in dataset.images if i.split == "train"]
    evals = frozenset(image_hashes[i.index] for i in dataset.images if i.split != "train")
    return TrainInventory(
        dataset_id="v1", fingerprint=dataset.fingerprint, split_file_sha256=dataset.split_file_sha256,
        png_sha256=MappingProxyType({i.index: image_hashes[i.index] for i in train}),
        pair_of=MappingProxyType({i.index: i.pair_id for i in train}), eval_png_sha256=evals)


@dataclass(frozen=True)
class TeacherTargets:
    """What training may read: the two first-token logits per kept train image, and the counts."""
    dataset_id: str
    logits: Mapping[ImageKey, tuple[float, float]]
    excluded_pairs: tuple[int, ...]
    not_ok_rows: int
    file_sha256: str


def _real(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _lines(path: Path) -> tuple[list[str], bytes]:
    path = Path(path)
    if path.is_symlink():
        raise TeacherTargetError(f"{path}: is a symlink; a teacher file is read only as a regular file")
    if not path.exists():
        raise TeacherTargetError(f"{path}: missing")
    if not path.is_file():
        raise TeacherTargetError(f"{path}: not a regular file")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TeacherTargetError(f"{path}: not UTF-8: {exc}") from None
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise TeacherTargetError(f"{path}: empty file: no header")
    return lines, raw


def _json(line: str, where: str) -> dict:
    try:
        value = json.loads(line)
    except json.JSONDecodeError as exc:
        raise TeacherTargetError(f"{where}: malformed JSON: {exc}") from None
    if not isinstance(value, dict):
        raise TeacherTargetError(f"{where}: not a JSON object")
    return value


def _check_header(header: dict, inventory: TrainInventory, frozen: Mapping, where: str,
                  environment: Mapping | None) -> None:
    checks = (("kind", "header"), ("format", TRAIN_FORMAT), ("split", "train"),
              ("dataset_id", inventory.dataset_id), ("dataset_manifest_sha256", inventory.fingerprint),
              ("split_file_sha256", inventory.split_file_sha256))
    for key, expected in checks:
        if header.get(key) != expected:
            raise TeacherTargetError(f"{where}: header {key} is {header.get(key)!r}, expected {expected!r}"
                                     + (" (a teacher file for another dataset?)" if key.startswith("dataset") else ""))
    if header.get("frozen") != dict(frozen):
        raise TeacherTargetError(f"{where}: header frozen protocol {header.get('frozen')!r} differs from the "
                                 f"frozen Step 3 protocol {dict(frozen)!r}")
    if not isinstance(header.get("environment"), dict):
        raise TeacherTargetError(f"{where}: header has no environment record")
    if environment is not None and header["environment"] != dict(environment):
        raise TeacherTargetError(f"{where}: header environment {header['environment']!r} differs from the "
                                 f"expected {dict(environment)!r} (mixed-GPU targets are refused)")


def _check_row(row: dict, inventory: TrainInventory, where: str) -> ImageKey:
    if "split" in row and row["split"] != "train":
        raise TeacherTargetError(f"{where}: row split {row['split']!r} is not train")
    extra = sorted(set(row) - ROW_FIELDS - {"split"})
    if extra:
        raise TeacherTargetError(f"{where}: row has fields {extra} beyond the score-only schema "
                                 f"{sorted(ROW_FIELDS)}; labels and raw responses never enter a teacher file")
    if "dataset_id" not in row:
        raise TeacherTargetError(f"{where}: row has no dataset_id; a bare index is never a key")
    if row["dataset_id"] != inventory.dataset_id:
        raise TeacherTargetError(f"{where}: row dataset_id {row['dataset_id']!r} is not this file's "
                                 f"{inventory.dataset_id!r}")
    index = row.get("index")
    if not isinstance(index, int) or isinstance(index, bool):
        raise TeacherTargetError(f"{where}: index {index!r} is not an integer")
    key = ImageKey(inventory.dataset_id, index)
    sha = row.get("image_sha256")
    if not isinstance(sha, str):
        raise TeacherTargetError(f"{where}: {key} has no image_sha256")
    if sha in inventory.eval_png_sha256:
        raise TeacherTargetError(f"{where}: {key} carries the PNG of an evaluation image (sha256 {sha}); "
                                 f"evaluation images are never training targets")
    if index not in inventory.png_sha256:
        raise TeacherTargetError(f"{where}: {key} is not a train image of {inventory.dataset_id}")
    if sha != inventory.png_sha256[index]:
        raise TeacherTargetError(f"{where}: {key} image_sha256 {sha} differs from the train inventory's "
                                 f"{inventory.png_sha256[index]}")
    if row.get("class") not in CLASSES:
        raise TeacherTargetError(f"{where}: {key} class {row.get('class')!r} is not one of {CLASSES}")
    if row["class"] == "ok" and not (_real(row.get("logit_yes")) and _real(row.get("logit_no"))):
        raise TeacherTargetError(f"{where}: {key} is ok but its logits are missing or not finite")
    return key


def read_teacher_targets(path: Path, inventory: TrainInventory, frozen: Mapping = STEP3_FROZEN,
                         environment: Mapping | None = None, expected_sha256: str | None = None) -> TeacherTargets:
    """Plain words: check one teacher file against its dataset's train inventory (Score contracts),
    drop the pairs with a non-``ok`` row, and return only key → (logit_yes, logit_no).

    ``expected_sha256`` (the approved teacher digest): the bytes read here, and only those, are hashed
    and must match before a single line is parsed."""
    lines, raw = _lines(path)
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise TeacherTargetError(f"{path}: sha256 {hashlib.sha256(raw).hexdigest()} is not the approved teacher "
                                 f"digest {expected_sha256}")
    _check_header(_json(lines[0], f"{path}:1"), inventory, frozen, f"{path}:1", environment)
    rows: dict[ImageKey, dict] = {}
    for n, line in enumerate(lines[1:], start=2):
        where = f"{path}:{n}"
        row = _json(line, where)
        key = _check_row(row, inventory, where)
        if key in rows:
            raise TeacherTargetError(f"{where}: duplicate key {key}")
        rows[key] = row
    missing = sorted(set(inventory.png_sha256) - {k.index for k in rows})
    if missing:
        shown = ", ".join(str(ImageKey(inventory.dataset_id, i)) for i in missing[:5])
        raise TeacherTargetError(f"{path}: {len(missing)} train image(s) have no row: {shown}"
                                 + (", ..." if len(missing) > 5 else ""))
    not_ok = [k for k, r in rows.items() if r["class"] != "ok"]
    if len(not_ok) * 100 > ABORT_CAP_PERCENT * len(rows):
        raise TeacherTargetError(f"{path}: {len(not_ok)} non-ok rows are above {ABORT_CAP_PERCENT}% of {len(rows)}")
    excluded = sorted({inventory.pair_of[k.index] for k in not_ok})
    gone = set(excluded)
    logits = {k: (float(r["logit_yes"]), float(r["logit_no"])) for k, r in sorted(rows.items())
              if inventory.pair_of[k.index] not in gone}
    return TeacherTargets(dataset_id=inventory.dataset_id, logits=MappingProxyType(logits),
                          excluded_pairs=tuple(excluded), not_ok_rows=len(not_ok),
                          file_sha256=hashlib.sha256(raw).hexdigest())


def join_targets(targets: Iterable[TeacherTargets]) -> Mapping[ImageKey, tuple[float, float]]:
    """Plain words: the union of several datasets' targets, keyed by (dataset_id, index). Each
    dataset may appear once; overlapping local indices stay distinct because the keys carry the
    dataset."""
    joined: dict[ImageKey, tuple[float, float]] = {}
    seen: set[str] = set()
    for t in targets:
        if t.dataset_id in seen:
            raise TeacherTargetError(f"teacher targets for {t.dataset_id!r} given twice")
        seen.add(t.dataset_id)
        for key, value in t.logits.items():
            if not isinstance(key, ImageKey) or key.dataset_id != t.dataset_id:
                raise TeacherTargetError(f"key {key!r} does not carry dataset_id {t.dataset_id!r}")
            joined[key] = value
    return MappingProxyType(joined)
