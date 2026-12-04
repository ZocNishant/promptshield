"""The order every non-judge baseline scores in: val, then the freeze preflight, then test.

No test image is ever scored unless ``predictions-val.jsonl`` exists in the output folder with
the same frozen configuration (spec "Test-set discipline").
"""

from collections.abc import Callable
from pathlib import Path

from promptshield.eval.dataset import EvalDataset
from promptshield.eval.predictions import (
    PredictionsError,
    freeze_preflight,
    make_header,
    predictions_name,
    read_header,
    write_predictions,
)
from promptshield.eval.publish import exclusive_lock

TEST_SPLITS = ("test_id", "test_ood")


def _exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _val_matches(path: Path, frozen: dict) -> bool:
    """Plain words: True if val was already published by the same frozen model (a resumed run);
    False if there is no val file; refuse if it came from a different configuration."""
    if not _exists(path):
        return False
    recorded = read_header(path)["extra"].get("frozen")
    if recorded != frozen:
        raise PredictionsError(f"{path}: exists with frozen configuration {recorded!r}, not this run's {frozen!r}")
    return True


def _publish(dataset: EvalDataset, out: Path, model_id: str, split: str, frozen: dict, extra: dict,
             rows: list[dict]) -> None:
    expected = sorted(i.index for i in dataset.split(split))
    by_seed: dict = {}
    for r in rows:  # a multi-seed model returns every image once per seed
        by_seed.setdefault(r.get("seed"), []).append(r["index"])
    for seed, got in by_seed.items():
        if sorted(got) != expected:
            which = "" if seed is None else f" for seed {seed}"
            raise RuntimeError(f"{model_id}: score_split({split!r}) returned {len(got)} rows{which} for "
                               f"{len(expected)} images")
    if not by_seed:
        raise RuntimeError(f"{model_id}: score_split({split!r}) returned no rows for {len(expected)} images")
    header = make_header(model_id, split, dataset, {**extra, "frozen": frozen})
    write_predictions(out / predictions_name(split), header, rows, dataset)


def score_splits(dataset: EvalDataset, out: Path, model_id: str, frozen: dict, extra: dict,
                 score_split: Callable[[str], list[dict]]) -> None:
    """Plain words: score val and publish it; prove val matches this frozen model; only then
    score test_id and test_ood. Holds ``out/.lock`` throughout.

    A val file from the same frozen model is kept and not scored again (a resumed run); one from
    another configuration is refused. An existing test predictions file or results.json is always
    refused before anything is scored: outputs are never overwritten.
    """
    out = Path(out)
    with exclusive_lock(out):
        existing = [out / predictions_name(s) for s in TEST_SPLITS] + [out / "results.json"]
        found = [p for p in existing if _exists(p)]
        if found:
            raise PredictionsError(f"{found[0]} already exists; outputs are never overwritten (delete {out} to "
                                   f"re-run)")
        if not _val_matches(out / predictions_name("val"), frozen):
            _publish(dataset, out, model_id, "val", frozen, extra, score_split("val"))
        freeze_preflight(out, frozen, dataset, model_id)
        for split in TEST_SPLITS:
            _publish(dataset, out, model_id, split, frozen, extra, score_split(split))
