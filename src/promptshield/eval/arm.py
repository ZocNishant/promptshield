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

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .dataset import EVAL_SPLITS, EvalDataset
from .evaluate import load_predictions
from .predictions import Predictions, PredictionsError
from .threshold_rule import ThresholdRuleError, file_sha256, seed_folders, verify_arm, verify_folder
from .val_threshold import THRESHOLD_FILE

Scores = dict[int | None, dict[int, float]]  # seed (None if unseeded) -> index -> value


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


def _merge(per_seed: dict[int, dict[str, Predictions]], attr: str) -> dict[str, dict]:
    """One dict per split, keyed by seed, from per-seed unseeded predictions; empty if any lacks it."""
    out: dict[str, dict] = {}
    for split in EVAL_SPLITS:
        values = {seed: getattr(p[split], attr).get(None) for seed, p in per_seed.items()}
        if any(v is None for v in values.values()):
            return {}
        out[split] = values
    return out


def _load_arm(folder: Path, dataset: EvalDataset, threshold_dir: Path | None) -> Model:
    per_seed: dict[int, dict[str, Predictions]] = {}
    hashes = {}
    for seed, seed_folder in seed_folders(folder).items():
        preds = load_predictions(dataset, seed_folder)
        check_identity(seed_folder, preds, expected_seed=seed)
        for split, p in preds.items():
            if set(p.scores) != {None}:
                raise ThresholdRuleError(f"{seed_folder}: a seed folder must hold one unseeded model; "
                                         f"{split} has seeds {sorted(p.scores)}")
            name = f"predictions-{split}.jsonl"
            hashes[f"{seed_folder.name}/{name}"] = file_sha256(seed_folder / name)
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
        predictions_sha256=hashes)


def _load_folder(folder: Path, dataset: EvalDataset, threshold_dir: Path | None) -> Model:
    preds = load_predictions(dataset, folder)
    check_identity(Path(folder), preds)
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
        record_sha256={"record": file_sha256(record_path)},
        predictions_sha256={f"predictions-{s}.jsonl": file_sha256(Path(folder) / f"predictions-{s}.jsonl")
                            for s in EVAL_SPLITS})


def load_model(folder: Path, dataset: EvalDataset, threshold_dir: Path | None = None) -> Model:
    """Plain words: read a model folder (arm, seeded file or single) and verify its threshold
    records. ``threshold_dir`` (default: the folder) holds the records in the same layout."""
    if is_arm(folder):
        return _load_arm(Path(folder), dataset, threshold_dir)
    return _load_folder(Path(folder), dataset, threshold_dir)
