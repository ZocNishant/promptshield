"""The predictions contract: one ``predictions-<split>.jsonl`` per split, written by every model.

Line 1 is a header (model id, split, dataset fingerprint, split-file hash, git state, time, extra).
Every other line is ``{"index": int, "score": finite float}``, with an optional ``"seed"``. Models
write this file and never compute their own metrics; the harness reads it and checks everything.
"""

import datetime as dt
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from promptshield.generator.provenance import GitState, _git

from .dataset import EVAL_SPLITS, EvalDataset
from .publish import publish_no_clobber
from .val_threshold import THRESHOLD_FILE, thresholds

REPO = Path(__file__).resolve().parents[3]
HEADER_FIELDS = ("model_id", "split", "dataset_manifest_sha256", "split_file_sha256", "git_commit", "git_dirty",
                 "created_at", "extra")
SHOWN = 5  # offending indices named in a message
LOGIT_FIELD = "image_head_logit"  # header extra.logit_field: each line carries the raw image-head logit
SLOT_LOGITS_RULE = "max_cell_logit_overlap>=0.10"  # header extra.slot_logits_rule: each line carries 4 slot logits
LOGIT_TOLERANCE = 1e-6
N_SLOTS = 4


def predictions_name(split: str) -> str:
    return f"predictions-{split}.jsonl"


class PredictionsError(ValueError):
    """A predictions file is missing, malformed, incomplete, or doesn't match the dataset. Exit 2."""


@dataclass(frozen=True)
class Predictions:
    header: dict
    scores: dict[int | None, dict[int, float]]  # seed (None if the file has no seeds) -> index -> score
    # Step 4 fields, empty unless the header declares them: the raw image-head logit, and the four
    # slot logits in the label's ``slots`` order.
    logits: dict[int | None, dict[int, float]] = field(default_factory=dict)
    slot_logits: dict[int | None, dict[int, tuple[float, ...]]] = field(default_factory=dict)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def sigmoid(x: float) -> float:
    """Plain words: the logistic function in float64, computed without overflow for any finite x and
    without cancellation: for x < 0 it is exp(x) / (1 + exp(x)), so strongly negative logits keep
    distinct, non-zero scores (Codex P1 on PR #38: the earlier 0.5 * (1 + tanh(x / 2)) rounded
    sigmoid(-40) and sigmoid(-45) both to 0.0, tying them)."""
    x = float(x)
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _step4_fields(row: dict, extra: dict, where: str,
                  strict: bool = False) -> tuple[float | None, tuple[float, ...] | None]:
    """Plain words: check a line's ``logit`` and ``slot_logits`` against what the header declares.

    A declared logit must be finite and agree with the score (|score − sigmoid(logit)| ≤ 1e-6). An
    undeclared one is never read: the reader ignores it, as the legacy contract ignores extra keys,
    and the writer (``strict``) refuses it so new files always declare what they carry.
    """
    logit = slots = None
    if extra.get("logit_field") == LOGIT_FIELD:
        if not _is_finite_number(row.get("logit")):
            raise PredictionsError(f"{where}: index {row.get('index')}: logit missing or not a finite number")
        logit = float(row["logit"])
        if abs(float(row["score"]) - sigmoid(logit)) > LOGIT_TOLERANCE:
            raise PredictionsError(f"{where}: index {row.get('index')}: score {row['score']!r} differs from "
                                   f"sigmoid(logit {logit!r}) by more than {LOGIT_TOLERANCE}")
    elif strict and "logit" in row:
        raise PredictionsError(f"{where}: index {row.get('index')}: a logit, but the header doesn't declare "
                               f"extra.logit_field = {LOGIT_FIELD!r}")
    if extra.get("slot_logits_rule") == SLOT_LOGITS_RULE:
        value = row.get("slot_logits")
        if not isinstance(value, list) or len(value) != N_SLOTS or not all(_is_finite_number(v) for v in value):
            raise PredictionsError(f"{where}: index {row.get('index')}: slot_logits must be {N_SLOTS} finite numbers, "
                                   f"got {value!r}")
        slots = tuple(float(v) for v in value)
    elif strict and "slot_logits" in row:
        raise PredictionsError(f"{where}: index {row.get('index')}: slot_logits, but the header doesn't declare "
                               f"extra.slot_logits_rule = {SLOT_LOGITS_RULE!r}")
    return logit, slots


def _listed(indices: list) -> str:
    """Plain words: "count ([first few, ...])" for an error message."""
    shown = sorted(indices, key=str)[:SHOWN]
    return f"{len(indices)} ({shown}{', ...' if len(indices) > SHOWN else ''})"


def _parse_header(line: str, where: str) -> dict:
    try:
        header = json.loads(line)
    except json.JSONDecodeError as exc:
        raise PredictionsError(f"{where}: malformed header line: {exc}") from None
    if not isinstance(header, dict) or header.get("kind") != "header":
        raise PredictionsError(f'{where}: line 1 must be the header, {{"kind": "header", ...}}')
    missing = [f for f in HEADER_FIELDS if f not in header]
    if missing:
        raise PredictionsError(f"{where}: header is missing {', '.join(missing)}")
    if not isinstance(header["extra"], dict):
        raise PredictionsError(f"{where}: header extra must be an object")
    return header


def _lines(path: Path, raw: bytes | None = None) -> list[str]:
    """The file's lines, after refusing a BOM. CRLF endings and trailing blank lines are accepted.
    ``raw``: the file's bytes, already read (so a caller can hash and parse the very same bytes)."""
    try:
        raw = Path(path).read_bytes() if raw is None else raw
    except FileNotFoundError:
        raise PredictionsError(f"{path}: predictions file is missing") from None
    except OSError as exc:
        raise PredictionsError(f"{path}: unreadable: {exc}") from None
    if raw.startswith(b"\xef\xbb\xbf"):
        raise PredictionsError(f"{path}: starts with a BOM; write plain UTF-8")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PredictionsError(f"{path}: not UTF-8: {exc}") from None
    lines = [line.removesuffix("\r") for line in text.split("\n")]
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def read_predictions(path: Path, dataset: EvalDataset, split: str, raw: bytes | None = None) -> Predictions:
    """Plain words: read one split's predictions file and refuse it unless it is exactly right.

    It must have a header that names this split, this dataset's fingerprint and this split file's
    hash, then one finite score for every image of the split (once per seed, if seeded), and
    nothing for any image outside the split.
    """
    if split not in EVAL_SPLITS:
        raise PredictionsError(f"split {split!r} is not evaluated (allowed: {', '.join(EVAL_SPLITS)})")
    path = Path(path)
    lines = _lines(path, raw)
    if not lines:
        raise PredictionsError(f"{path}: empty file: no predictions")
    header = _parse_header(lines[0], f"{path}:1")
    if header["split"] != split:
        raise PredictionsError(f"{path}:1: header split {header['split']!r}, expected {split!r}")
    if header["dataset_manifest_sha256"] != dataset.fingerprint:
        raise PredictionsError(f"{path}:1: dataset fingerprint {header['dataset_manifest_sha256']} differs from the "
                               f"current dataset's {dataset.fingerprint}")
    if header["split_file_sha256"] != dataset.split_file_sha256:
        raise PredictionsError(f"{path}:1: split_file_sha256 {header['split_file_sha256']} differs from the current "
                               f"split file's {dataset.split_file_sha256}")
    if len(lines) == 1:
        raise PredictionsError(f"{path}: header only: no predictions")

    expected = {image.index for image in dataset.split(split)}
    scores: dict[int | None, dict[int, float]] = {}
    logits: dict[int | None, dict[int, float]] = {}
    slot_logits: dict[int | None, dict[int, tuple[float, ...]]] = {}
    bad_scores, duplicated, outside = [], [], []
    seeded: bool | None = None
    for line_no, line in enumerate(lines[1:], start=2):
        where = f"{path}:{line_no}"
        try:
            row = json.loads(line)  # NaN / Infinity parse here and are refused below
        except json.JSONDecodeError as exc:
            raise PredictionsError(f"{where}: malformed JSON: {exc}") from None
        if not isinstance(row, dict) or "index" not in row or "score" not in row:
            raise PredictionsError(f'{where}: expected {{"index": int, "score": float}}')
        if not _is_int(row["index"]):
            raise PredictionsError(f"{where}: index must be an integer, got {row['index']!r}")
        has_seed = "seed" in row
        if seeded is None:
            seeded = has_seed
        elif seeded != has_seed:
            raise PredictionsError(f"{where}: either every row has a seed or none does")
        seed = row.get("seed")
        if has_seed and not _is_int(seed):
            raise PredictionsError(f"{where}: seed must be an integer, got {seed!r}")
        index = row["index"]
        if not _is_finite_number(row["score"]):
            bad_scores.append(index)
            continue
        if index not in expected:
            outside.append(index)
            continue
        per_seed = scores.setdefault(seed, {})
        if index in per_seed:
            duplicated.append(index)
            continue
        per_seed[index] = float(row["score"])
        logit, slots = _step4_fields(row, header["extra"], where)
        if logit is not None:
            logits.setdefault(seed, {})[index] = logit
        if slots is not None:
            slot_logits.setdefault(seed, {})[index] = slots

    if bad_scores:
        raise PredictionsError(f"{path}: non-finite or non-numeric score for {_listed(bad_scores)} index(es)")
    if outside:
        raise PredictionsError(f"{path}: out-of-split index(es), not in {split}: {_listed(outside)}")
    if duplicated:
        raise PredictionsError(f"{path}: duplicated index(es): {_listed(duplicated)}")
    for seed in sorted(scores, key=lambda s: -1 if s is None else s):
        missing = sorted(expected - set(scores[seed]))
        if missing:
            label = "" if seed is None else f"seed {seed}: "
            raise PredictionsError(f"{path}: {label}{len(missing)} missing index(es) of {split}: {_listed(missing)}")
    return Predictions(header=header, scores=scores, logits=logits, slot_logits=slot_logits)


def harness_git_state(repo: Path = REPO) -> GitState:
    """Plain words: the commit, and whether the tree differs from it, for provenance.

    Untracked files under ``results/`` are a run's own outputs (predictions, results, locks) and
    don't make the tree dirty; any other untracked file or any modified tracked file does.
    """
    commit = _git(repo, "rev-parse", "HEAD").strip()
    changes = [line for line in _git(repo, "status", "--porcelain", "--untracked-files=all").splitlines()
               if not line.startswith("?? results/")]
    return GitState(commit=commit, dirty=bool(changes))


def make_header(model_id: str, split: str, dataset: EvalDataset, extra: dict, repo: Path = REPO) -> dict:
    """Plain words: the header line for a predictions file, stamped with the git commit and time."""
    git = harness_git_state(repo)
    return {"kind": "header", "model_id": model_id, "split": split,
            "dataset_manifest_sha256": dataset.fingerprint, "split_file_sha256": dataset.split_file_sha256,
            "git_commit": git.commit, "git_dirty": git.dirty,
            "created_at": dt.datetime.now(dt.UTC).isoformat(), "extra": extra}


def read_header(path: Path) -> dict:
    """Plain words: just the header of a predictions file (used by the freeze preflight)."""
    lines = _lines(path)
    if not lines:
        raise PredictionsError(f"{path}: empty file: no header")
    return _parse_header(lines[0], f"{path}:1")


def freeze_preflight(out_dir: Path, frozen: dict, dataset: EvalDataset, model_id: str) -> None:
    """Plain words: before any test image is scored, prove val was scored by this exact model.

    ``out_dir/predictions-val.jsonl`` is read exactly as the harness will read it: it must cover
    every val image of this dataset (same fingerprint and split-file hash), name ``model_id``,
    and carry ``extra.frozen`` equal to ``frozen`` (weights, rules, prompt hashes and fixed
    hyperparameters). Otherwise refuse. ``write_predictions`` repeats this same check.
    """
    path = Path(out_dir) / predictions_name("val")
    if not path.exists():
        raise PredictionsError(f"{path}: missing; val must be scored and published before any test split")
    header = read_predictions(path, dataset, "val").header
    if header["model_id"] != model_id:
        raise PredictionsError(f"{path}: model_id {header['model_id']!r} differs from this run's {model_id!r}")
    recorded = header["extra"].get("frozen")
    if recorded != frozen:
        raise PredictionsError(f"{path}: frozen configuration {recorded!r} differs from this run's {frozen!r}; "
                               f"the model changed after val was scored")
    rule = header["extra"].get("threshold_rule")
    if rule is not None:
        # Step 4 mode: the val-only publisher froze the record before Lock 2; here it is only verified.
        from .threshold_rule import check_rule, verify_folder

        check_rule(rule)
        verify_folder(Path(out_dir), dataset, model_id)
        return
    _freeze_threshold(Path(out_dir), dataset, model_id)


def threshold_record(val_path: Path, val: "Predictions", dataset: EvalDataset, model_id: str) -> dict:
    """What ``val_threshold.json`` holds: the thresholds from val, and which val file they come from."""
    return {"model_id": model_id, "dataset_fingerprint": dataset.fingerprint,
            "val_predictions_sha256": hashlib.sha256(Path(val_path).read_bytes()).hexdigest(),
            **thresholds(dataset, val.scores)}


def _freeze_threshold(out_dir: Path, dataset: EvalDataset, model_id: str) -> None:
    """Plain words: publish the val threshold before any test image is scored, or check the one there.

    The first preflight of a run publishes ``val_threshold.json`` (no clobber). A later one (a
    resumed run, or ``write_predictions``' second guard) must find the same record; otherwise
    refuse. The file is never replaced.
    """
    val_path = out_dir / predictions_name("val")
    record = threshold_record(val_path, read_predictions(val_path, dataset, "val"), dataset, model_id)
    path = out_dir / THRESHOLD_FILE
    if not (path.exists() or path.is_symlink()):
        try:
            publish_no_clobber(path, (json.dumps(record, indent=1, sort_keys=True) + "\n").encode("utf-8"))
            return
        except FileExistsError:
            pass  # another writer published it first: check theirs like any existing file
    _check_record(path, record)


def _check_record(path: Path, record: dict) -> None:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PredictionsError(f"{path}: unreadable: {exc}") from None
    if found != record:
        raise PredictionsError(f"{path}: the frozen val threshold record {found!r} differs from the one computed from "
                               f"val now {record!r}; val or the threshold changed after it was frozen")


def check_frozen_threshold(folder: Path, dataset: EvalDataset, val: "Predictions") -> bool:
    """Plain words: evaluate's check. True if ``val_threshold.json`` is there and matches val now;
    False if there is none (Step 3 outputs: thresholds were computed after test inference); refuse
    a file that disagrees."""
    path = Path(folder) / THRESHOLD_FILE
    if not (path.exists() or path.is_symlink()):
        return False
    record = threshold_record(Path(folder) / predictions_name("val"), val, dataset, val.header["model_id"])
    _check_record(path, record)
    return True


def write_predictions(path: Path, header: dict, rows: list[dict], dataset: EvalDataset) -> None:
    """Plain words: check the rows, then publish the file once, never overwriting anything.

    For a test split this runs ``freeze_preflight`` against the val file next to it, as a second
    guard. Every row must have an integer index and a finite score.
    """
    path = Path(path)
    if header.get("kind") != "header" or any(f not in header for f in HEADER_FIELDS):
        raise PredictionsError(f"{path}: incomplete header")
    if header["split"] != "val":
        if "frozen" not in header["extra"]:
            raise PredictionsError(f"{path}: a test split's header needs extra.frozen")
        val_path = path.parent / predictions_name("val")
        if val_path.exists():
            val_rule = read_header(val_path)["extra"].get("threshold_rule")
            if header["extra"].get("threshold_rule") != val_rule:
                from .threshold_rule import ThresholdRuleError

                raise ThresholdRuleError(f"{path}: extra.threshold_rule {header['extra'].get('threshold_rule')!r} "
                                         f"differs from the val file's {val_rule!r}")
        freeze_preflight(path.parent, header["extra"]["frozen"], dataset, header["model_id"])
    bad = [r.get("index") for r in rows if not _is_int(r.get("index")) or not _is_finite_number(r.get("score"))]
    if bad:
        raise PredictionsError(f"{path}: rows with a bad index or a non-finite score: {_listed(bad)}")
    if not rows:
        raise PredictionsError(f"{path}: no predictions")
    for row in rows:
        _step4_fields(row, header["extra"], str(path), strict=True)
    text = json.dumps(header, sort_keys=True) + "\n" + "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    try:
        publish_no_clobber(path, text.encode("utf-8"))
    except FileExistsError as exc:
        raise PredictionsError(str(exc)) from None
