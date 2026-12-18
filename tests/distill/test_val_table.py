"""The val-only Stage A table (``distill.val_table``): on the fixture, and on the committed seed-0 runs,
where it must reproduce the table recorded in DECISIONS (PR #68) to the printed precision."""

import json
import shutil
from pathlib import Path

import pytest

from promptshield.distill import val_table
from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.predictions import (
    LOGIT_FIELD,
    SLOT_LOGITS_RULE,
    make_header,
    predictions_name,
    write_predictions,
)
from promptshield.eval.threshold_rule import RULE, publish_folder

REPO = Path(__file__).resolve().parents[2]
DATASET = REPO / "data" / "generated" / "v1"
STAGE_A = REPO / "results" / "v2-distill" / "stage-a"


def _logit(image) -> float:
    return (1.0 if image.has_injection else -1.0) + ((image.index * 7919) % 13 - 6) / 5


def _write_run(data, run: Path) -> Path:
    results = run / "results"
    results.mkdir(parents=True)
    extra = {"frozen": {"seed": 0}, "threshold_rule": RULE, "logit_field": LOGIT_FIELD,
             "slot_logits_rule": SLOT_LOGITS_RULE}
    rows = []
    for image in data.split("val"):
        x = _logit(image)
        rows.append({"index": image.index, "score": 1 / (1 + 2.718281828459045 ** -x), "logit": x,
                     "slot_logits": [x - k for k in range(4)]})
    write_predictions(results / predictions_name("val"), make_header("distill_hard", "val", data, extra), rows, data)
    publish_folder(results, data)
    return run


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def test_fixture_row_has_every_column(data, tmp_path):
    row = val_table.run_row(_write_run(data, tmp_path / "hard-s0"), data, n=50)
    assert row["run"] == "hard-s0" and row["status"] == "ok"
    assert row["n_images"] == len(data.split("val"))
    for key in ("auroc", "fpr_at_95_tpr", "tpr", "clean_fpr", "slot_injected", "slot_clean"):
        assert set(row[key]) == {"value", "ci"} and len(row[key]["ci"]) == 2
    assert row["clean_false_alarms"] <= 0.05 * row["n_clean"]  # the rule, by construction
    assert "| `hard-s0` |" in val_table.render([row])


def test_refuses_a_threshold_record_that_differs_from_val(data, tmp_path):
    run = _write_run(data, tmp_path / "hard-s0")
    path = run / "results" / "val_threshold.json"
    record = json.loads(path.read_text())
    record["headline"]["threshold"] += 0.01
    path.write_text(json.dumps(record))
    with pytest.raises(Exception, match="differs"):
        val_table.run_row(run, data, n=10)


def test_never_opens_a_test_file(data, tmp_path):
    run = _write_run(data, tmp_path / "hard-s0")
    for split in ("test_id", "test_ood"):
        (run / "results" / predictions_name(split)).write_text("not json\n")
    val_table.run_row(run, data, n=10)  # a corrupt test file next to it changes nothing


# The PR #68 DECISIONS table for seed 0, as printed (3 decimals; t to 5).
SEED0 = {
    "hard": {"auroc": (0.608, 0.531, 0.690), "fpr_at_95_tpr": (0.874, 0.788, 0.931), "t": 0.99452, "tp": 116,
             "slot_injected": (0.471, 0.352, 0.602), "slot_clean": (0.256, 0.182, 0.335), "ties": (0, 0)},
    "soft": {"auroc": (0.486, 0.429, 0.531), "fpr_at_95_tpr": (0.954, 0.943, 0.965), "t": 0.92388, "tp": 28,
             "slot_injected": (0.273, 0.235, 0.307), "slot_clean": (0.276, 0.240, 0.308), "ties": (1, 1)},
    "both": {"auroc": (0.579, 0.518, 0.647), "fpr_at_95_tpr": (0.924, 0.883, 0.961), "t": 0.68612, "tp": 86,
             "slot_injected": (0.413, 0.291, 0.543), "slot_clean": (0.246, 0.191, 0.297), "ties": (1, 0)},
}


def _printed(m: dict) -> tuple[float, float, float]:
    return round(m["value"], 3), round(m["ci"][0], 3), round(m["ci"][1], 3)


@pytest.mark.slow
@pytest.mark.skipif(not (DATASET / "manifest.jsonl").exists(), reason="real v1 dataset absent")
@pytest.mark.parametrize("arm", sorted(SEED0))
def test_reproduces_the_committed_seed0_rows(arm, tmp_path):
    # a copy of the committed results only: the committed folder is never written to
    run = tmp_path / f"{arm}-s0"
    shutil.copytree(STAGE_A / f"{arm}-s0" / "results", run / "results")
    row = val_table.run_row(run, load_eval_dataset(DATASET, repo=REPO))
    want = SEED0[arm]
    for key in ("auroc", "fpr_at_95_tpr", "slot_injected", "slot_clean"):
        assert _printed(row[key]) == want[key], key
    assert round(row["threshold"]["threshold"], 5) == want["t"]
    assert (row["clean_false_alarms"], row["n_clean"]) == (33, 675)
    assert row["tp_at_t"] == want["tp"]
    assert (row["slot_ties"]["injected"], row["slot_ties"]["clean"]) == want["ties"]
    assert round(row["slot_reference"], 4) == 0.2504
    assert row["slot_clean_shortcut_flag"] is False
