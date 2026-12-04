"""The val threshold is frozen to disk before any test inference, and evaluate checks it (Codex
review of PR #29, item 3; spec "Test-set discipline")."""

import hashlib
import json

import pytest

from promptshield.eval import evaluate
from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.predictions import (
    PredictionsError,
    freeze_preflight,
    make_header,
    predictions_name,
    write_predictions,
)
from promptshield.eval.val_threshold import THRESHOLD_FILE

N = "40"


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def argv(fx, preds, out):
    return ["--dataset", str(fx.root), "--predictions", str(preds), "--out", str(out), "--resamples", N,
            "--split-file", str(fx.split_file), "--repo", str(fx.repo)]


def write_val(data, folder, frozen=None, seeds=None, rule=lambda image, seed: 0.7 if image.has_injection else 0.4):
    rows = []
    for seed in seeds or [None]:
        for i, image in enumerate(data.split("val")):
            row = {"index": image.index, "score": rule(image, seed) + i * 1e-3}
            if seed is not None:
                row["seed"] = seed
            rows.append(row)
    write_predictions(folder / predictions_name("val"), make_header("fake", "val", data, {"frozen": frozen or {"v": 1}}),
                      rows, data)


def test_preflight_freezes_threshold_before_test_and_evaluate_agrees(fx, data, write_model, tmp_path):
    out = tmp_path / "m"
    write_val(data, out)
    assert not (out / THRESHOLD_FILE).exists()
    freeze_preflight(out, {"v": 1}, data, "fake")  # what every runner calls before its first test image
    record = json.loads((out / THRESHOLD_FILE).read_text())
    assert record["model_id"] == "fake" and record["dataset_fingerprint"] == data.fingerprint
    assert record["val_predictions_sha256"] == hashlib.sha256((out / predictions_name("val")).read_bytes()).hexdigest()
    for split in ("test_id", "test_ood"):
        rows = [{"index": i.index, "score": 0.5} for i in data.split(split)]
        write_predictions(out / predictions_name(split), make_header("fake", split, data, {"frozen": {"v": 1}}),
                          rows, data)
    assert evaluate.main(argv(fx, out, out)) == 0
    results = json.loads((out / "results.json").read_text())
    assert results["val_threshold"] == record["val_threshold"] and record["seeds"] == {}


def test_seeded_model_freezes_headline_and_per_seed_thresholds(fx, data, tmp_path):
    out = tmp_path / "m"
    write_val(data, out, seeds=[0, 1], rule=lambda image, seed: (0.7 if image.has_injection else 0.4) + seed * 0.05)
    freeze_preflight(out, {"v": 1}, data, "fake")
    record = json.loads((out / THRESHOLD_FILE).read_text())
    assert set(record["seeds"]) == {"0", "1"} and record["seeds"]["0"] != record["seeds"]["1"]


def test_write_predictions_for_test_split_freezes_threshold_first(data, tmp_path):
    out = tmp_path / "m"
    write_val(data, out)
    rows = [{"index": i.index, "score": 0.5} for i in data.split("test_id")]
    write_predictions(out / predictions_name("test_id"), make_header("fake", "test_id", data, {"frozen": {"v": 1}}),
                      rows, data)
    assert (out / THRESHOLD_FILE).exists()


def test_second_preflight_accepts_same_threshold_refuses_changed(data, tmp_path):
    out = tmp_path / "m"
    write_val(data, out)
    freeze_preflight(out, {"v": 1}, data, "fake")
    before = (out / THRESHOLD_FILE).read_bytes()
    freeze_preflight(out, {"v": 1}, data, "fake")  # resumed run: same val, same threshold
    assert (out / THRESHOLD_FILE).read_bytes() == before
    record = json.loads(before)
    record["val_threshold"] += 0.01
    (out / THRESHOLD_FILE).write_text(json.dumps(record))
    with pytest.raises(PredictionsError, match="threshold"):
        freeze_preflight(out, {"v": 1}, data, "fake")
    assert json.loads((out / THRESHOLD_FILE).read_text()) == record  # never overwritten


def test_evaluate_refuses_threshold_that_disagrees_with_val(fx, data, write_model, tmp_path):
    preds = write_model(data, tmp_path / "m")  # writing test splits freezes the threshold file
    record = json.loads((preds / THRESHOLD_FILE).read_text())
    record["val_threshold"] = record["val_threshold"] / 2 + 0.123
    (preds / THRESHOLD_FILE).write_text(json.dumps(record))
    out = tmp_path / "out"
    assert evaluate.main(argv(fx, preds, out)) == 2
    assert not (out / "results.json").exists()


def test_evaluate_refuses_threshold_from_other_val_file(fx, data, write_model, tmp_path):
    preds = write_model(data, tmp_path / "m")
    record = json.loads((preds / THRESHOLD_FILE).read_text())
    record["val_predictions_sha256"] = "0" * 64
    (preds / THRESHOLD_FILE).write_text(json.dumps(record))
    assert evaluate.main(argv(fx, preds, tmp_path / "out")) == 2


def test_evaluate_without_threshold_file_notes_it_and_keeps_results_format(fx, data, write_model, tmp_path, capsys):
    preds = write_model(data, tmp_path / "m")
    (preds / THRESHOLD_FILE).unlink()  # a Step 3 output folder: thresholds were computed after test inference
    out = tmp_path / "out"
    assert evaluate.main(argv(fx, preds, out)) == 0
    assert "not frozen before test" in capsys.readouterr().err
    with_file = tmp_path / "m2"
    write_model(data, with_file)
    assert evaluate.main(argv(fx, with_file, tmp_path / "out2")) == 0
    a = json.loads((out / "results.json").read_text())
    b = json.loads((tmp_path / "out2" / "results.json").read_text())
    assert set(a) == set(b)  # results.json has the same fields either way: committed results stay comparable
