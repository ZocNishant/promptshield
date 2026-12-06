"""A Step 4 model as the harness scores it: an arm, a seeded single file, or one model.

- **arm:** a folder of ``seed-N/`` folders, each one unseeded model with all three predictions
  files and its own ``val_threshold.json``, plus ``ensemble/val_threshold.json`` for the ensemble
  row (DECISIONS 2026-12-05, Step 4d, decision 2);
- **seeded single file:** one folder whose predictions carry a ``seed`` field (DistilBERT, Step 3);
  its record holds one point per seed and a headline from the seed-mean scores;
- **single:** one unseeded model (the oracle, the rules, the judges).

``load_model`` reads every predictions file and verifies every threshold record, so a ``Model``
always carries verified points.
"""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .dataset import EVAL_SPLITS, EvalDataset
from .predictions import Predictions, PredictionsError, predictions_name, read_predictions
from .threshold_rule import RULE, ThresholdRuleError, file_sha256, seed_folders, verify_arm, verify_folder
from .val_threshold import THRESHOLD_FILE

Scores = dict[int | None, dict[int, float]]  # seed (None if unseeded) -> index -> value
Source = Literal["native", "step3_posthoc"]
NATIVE, STEP3_POSTHOC = "native", "step3_posthoc"
_HEX64, _HEX40 = re.compile(r"[0-9a-f]{64}"), re.compile(r"[0-9a-f]{40}")
# Spec "Predictions": extra.frozen holds the weights SHA-256, the sampling plan SHA-256, the v1-aux
# fingerprint (aux arm), the config hash, seed and git commit, and the Lock 1 SHA-256. A single model
# (the oracle refit) has no sampling plan, seed or Lock 1 of its own: checkpoint and config identity.
SINGLE_RUN_KEYS = {"weights_sha256": _HEX64, "config_sha256": _HEX64, "git_commit": _HEX40}
SEED_RUN_KEYS = {**SINGLE_RUN_KEYS, "sampling_plan_sha256": _HEX64, "lock1_sha256": _HEX64}


@dataclass(frozen=True)
class Model:
    name: str
    folder: Path
    kind: Literal["arm", "seeded_file", "single"]
    seeds: tuple[int, ...]
    scores: dict[str, Scores]  # split -> seed -> index -> score
    logits: dict[str, Scores] = field(default_factory=dict)  # empty unless every file declares logits
    slot_logits: dict[str, dict[int | None, dict[int, tuple[float, ...]]]] = field(default_factory=dict)
    headline_point: dict = field(default_factory=dict)  # the ensemble's (arm, seeded file) or the model's
    seed_points: dict[int, dict] = field(default_factory=dict)
    record_sha256: dict[str, str] = field(default_factory=dict)
    predictions_sha256: dict[str, str] = field(default_factory=dict)  # "<seed folder>/<file>" or "<file>" -> sha
    source: str = NATIVE  # native Step 4, or a committed Step 3 input on the post-hoc compatibility path
    runs: dict[str, dict] = field(default_factory=dict)  # "seed-N" (arm) or "model" -> extra.frozen
    dataset_fingerprint: str = ""
    split_file_sha256: str = ""


def is_arm(folder: Path) -> bool:
    return any(child.name.startswith("seed-") for child in Path(folder).iterdir()) if Path(folder).is_dir() else False


def check_identity(folder: Path, preds: dict[str, Predictions], expected_seed: int | None = None) -> None:
    """Plain words: refuse a folder whose three files don't come from one run (Codex review of PR #35, P1).

    Every split's header must carry the same ``extra.frozen`` (weights, recipe, seed: the run) and
    the same seed set; ``load_predictions`` already checked the model id and dataset. In an arm, a
    ``seed-N`` folder's ``extra.frozen`` must also declare ``"seed": N``. The frozen Step 3 inputs
    meet the first two by construction (their freeze preflight compared ``frozen`` before every
    test file), and none is an arm.
    """
    frozen = {split: p.header["extra"].get("frozen") for split, p in preds.items()}
    if any(f != frozen["val"] for f in frozen.values()):
        raise PredictionsError(f"{folder}: the splits' extra.frozen differ, so they come from different runs: "
                               f"{frozen}")
    seed_sets = {split: sorted(p.scores, key=lambda s: -1 if s is None else s) for split, p in preds.items()}
    if any(v != seed_sets["val"] for v in seed_sets.values()):
        raise PredictionsError(f"{folder}: the splits hold different seeds: {seed_sets}")
    if expected_seed is not None:
        declared = frozen["val"].get("seed") if isinstance(frozen["val"], dict) else None
        if isinstance(declared, bool) or declared != expected_seed:
            raise PredictionsError(f"{folder}: extra.frozen declares seed {declared!r}, but the folder is seed "
                                   f"{expected_seed}")


def _read_folder(folder: Path, dataset: EvalDataset) -> tuple[dict[str, Predictions], dict[str, str]]:
    """Each split's file read once: the parsed predictions and the SHA-256 of exactly those bytes."""
    preds, hashes = {}, {}
    for split in EVAL_SPLITS:
        path = Path(folder) / predictions_name(split)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            raise PredictionsError(f"{path}: predictions file is missing") from None
        except OSError as exc:
            raise PredictionsError(f"{path}: unreadable: {exc}") from None
        preds[split] = read_predictions(path, dataset, split, raw=raw)
        hashes[predictions_name(split)] = hashlib.sha256(raw).hexdigest()
    ids = {split: p.header["model_id"] for split, p in preds.items()}
    if len(set(ids.values())) != 1:
        raise PredictionsError(f"{folder}: the predictions files name different models: {ids}")
    return preds, hashes


def check_source(folder: Path, preds: dict[str, Predictions], source: str) -> None:
    """Plain words: a native Step 4 file declares the rule in every split; the post-hoc compatibility
    path takes committed Step 3 inputs only (no threshold_rule anywhere)."""
    rules = {split: p.header["extra"].get("threshold_rule") for split, p in preds.items()}
    if source == NATIVE and any(r != RULE for r in rules.values()):
        raise PredictionsError(f"{folder}: extra.threshold_rule {rules} is not {RULE!r} in every split: not a "
                               f"native Step 4 model (committed Step 3 inputs load only on the post-hoc path)")
    if source == STEP3_POSTHOC and any(r is not None for r in rules.values()):
        raise PredictionsError(f"{folder}: declares extra.threshold_rule {rules}; the post-hoc compatibility path "
                               f"takes committed Step 3 inputs only")
    if source not in (NATIVE, STEP3_POSTHOC):
        raise PredictionsError(f"unknown model source {source!r}")


def check_run_identity(folder: Path, frozen, seed: int | None = None) -> None:
    """Plain words: refuse a native file whose extra.frozen lacks the run's identity: checkpoint and
    config (every model), plus sampling plan, Lock 1 and an integer seed equal to the folder's (a seed
    folder). Absent or null values are refused."""
    if not isinstance(frozen, dict):
        raise PredictionsError(f"{folder}: extra.frozen must be the run's identity object, got {frozen!r}")
    if seed is not None:
        declared = frozen.get("seed")
        if type(declared) is not int or declared != seed:
            raise PredictionsError(f"{folder}: extra.frozen.seed must be the integer {seed} (the folder's seed), "
                                   f"got {declared!r}")
    for key, pattern in (SEED_RUN_KEYS if seed is not None else SINGLE_RUN_KEYS).items():
        value = frozen.get(key)
        if not isinstance(value, str) or not pattern.fullmatch(value):
            raise PredictionsError(f"{folder}: extra.frozen.{key} must be a lowercase hex digest, got {value!r}")


def _merge(per_seed: dict[int, dict[str, Predictions]], attr: str) -> dict[str, dict]:
    """One dict per split, keyed by seed, from per-seed unseeded predictions; empty if any lacks it."""
    out: dict[str, dict] = {}
    for split in EVAL_SPLITS:
        values = {seed: getattr(p[split], attr).get(None) for seed, p in per_seed.items()}
        if any(v is None for v in values.values()):
            return {}
        out[split] = values
    return out


def _load_arm(folder: Path, dataset: EvalDataset, threshold_dir: Path | None, source: str) -> Model:
    if source != NATIVE:
        raise PredictionsError(f"{folder}: an arm is a native Step 4 model; the post-hoc path takes Step 3 folders")
    per_seed: dict[int, dict[str, Predictions]] = {}
    hashes, runs = {}, {}
    for seed, seed_folder in seed_folders(folder).items():
        preds, file_hashes = _read_folder(seed_folder, dataset)
        check_source(seed_folder, preds, source)
        for split, p in preds.items():
            if set(p.scores) != {None}:
                raise ThresholdRuleError(f"{seed_folder}: a seed folder must hold one unseeded model; "
                                         f"{split} has seeds {sorted(p.scores)}")
        check_identity(seed_folder, preds, expected_seed=seed)
        check_run_identity(seed_folder, preds["val"].header["extra"].get("frozen"), seed)
        hashes |= {f"{seed_folder.name}/{name}": h for name, h in file_hashes.items()}
        runs[seed_folder.name] = preds["val"].header["extra"]["frozen"]
        per_seed[seed] = preds
    ids = {seed: p["val"].header["model_id"] for seed, p in per_seed.items()}
    if len(set(ids.values())) != 1:
        raise ThresholdRuleError(f"{folder}: seed folders name different models: {ids}")
    records = verify_arm(folder, dataset, threshold_dir)
    root = Path(threshold_dir) if threshold_dir else Path(folder)
    return Model(
        name=next(iter(ids.values())), folder=Path(folder), kind="arm", seeds=tuple(per_seed),
        scores={split: {seed: p[split].scores[None] for seed, p in per_seed.items()} for split in EVAL_SPLITS},
        logits=_merge(per_seed, "logits"), slot_logits=_merge(per_seed, "slot_logits"),
        headline_point=records["ensemble"]["headline"],
        seed_points={seed: records[f"seed-{seed}"]["headline"] for seed in per_seed},
        record_sha256={name: file_sha256(root / name / THRESHOLD_FILE) for name in records},
        predictions_sha256=hashes, source=source, runs=runs, dataset_fingerprint=dataset.fingerprint,
        split_file_sha256=dataset.split_file_sha256)


def _load_folder(folder: Path, dataset: EvalDataset, threshold_dir: Path | None, source: str) -> Model:
    preds, file_hashes = _read_folder(folder, dataset)
    check_source(Path(folder), preds, source)
    check_identity(Path(folder), preds)
    if source == NATIVE:
        if set(preds["val"].scores) != {None}:
            raise PredictionsError(f"{folder}: a native Step 4 model with seeds must be an arm of seed-N folders "
                                   f"(the seeded single file is Step 3's DistilBERT form, post-hoc path only)")
        check_run_identity(Path(folder), preds["val"].header["extra"].get("frozen"))
    record_path = (Path(threshold_dir) if threshold_dir else Path(folder)) / THRESHOLD_FILE
    record = verify_folder(folder, dataset, record_path=record_path)
    seeds = tuple(sorted(s for s in preds["val"].scores if s is not None))

    def every(attr: str) -> dict:
        found = {split: getattr(p, attr) for split, p in preds.items()}
        return found if all(found.values()) else {}

    return Model(
        name=preds["val"].header["model_id"], folder=Path(folder), kind="seeded_file" if seeds else "single",
        seeds=seeds, scores={split: p.scores for split, p in preds.items()}, logits=every("logits"),
        slot_logits=every("slot_logits"), headline_point=record["headline"],
        seed_points={int(s): point for s, point in record["seeds"].items()},
        record_sha256={"record": file_sha256(record_path)}, predictions_sha256=file_hashes, source=source,
        runs={"model": preds["val"].header["extra"].get("frozen")}, dataset_fingerprint=dataset.fingerprint,
        split_file_sha256=dataset.split_file_sha256)


def load_model(folder: Path, dataset: EvalDataset, threshold_dir: Path | None = None, *,
               source: str = NATIVE) -> Model:
    """Plain words: read a model folder (arm, seeded file or single) and verify its threshold
    records. ``threshold_dir`` (default: the folder) holds the records in the same layout.

    ``source``: "native" (a Step 4 model: the rule declared in every split and a role-appropriate run
    identity in extra.frozen) or "step3_posthoc" (the explicit compatibility path for committed Step 3
    inputs, scored under the rule post hoc)."""
    if is_arm(folder):
        return _load_arm(Path(folder), dataset, threshold_dir, source)
    return _load_folder(Path(folder), dataset, threshold_dir, source)
