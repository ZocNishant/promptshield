"""The Step 4 threshold rule ``val_clean_fpr<=0.05``: the rule itself, the val-only publisher and the
verifier (spec "Threshold rule"; T5, T9)."""

import hashlib
import json
import os

import numpy as np
import pytest

from promptshield.eval import threshold
from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.predictions import (
    freeze_preflight,
    make_header,
    predictions_name,
    write_predictions,
)
from promptshield.eval.threshold_rule import (
    RULE,
    ThresholdRuleError,
    compute_record,
    ensemble_val_sha256,
    predict,
    publish_arm,
    publish_folder,
    publish_record,
    rule_point,
    verify_folder,
    verify_record,
)
from promptshield.eval.val_threshold import THRESHOLD_FILE


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def labels(n_pos, n_neg):
    return np.r_[np.ones(n_pos, bool), np.zeros(n_neg, bool)]


# ---- the rule ---------------------------------------------------------------------------------

def test_rule_smallest_score_with_fpr_at_most_5pct():
    clean = np.arange(100) / 100  # 0.00 .. 0.99
    scores = np.r_[np.full(10, 2.0), clean]
    point = rule_point(scores, labels(10, 100))
    assert point == {"mode": "value", "threshold": 0.95, "achieved_val_clean_fpr": 0.05}


def test_rule_ties_move_together():
    clean = np.r_[np.full(3, 0.9), np.full(3, 0.8), np.linspace(0.0, 0.5, 94)]
    point = rule_point(np.r_[np.full(5, 0.95), clean], labels(5, 100))
    assert point == {"mode": "value", "threshold": 0.9, "achieved_val_clean_fpr": 0.03}


def test_rule_ties_at_top_give_predict_none():
    # 6 of 100 clean images share the top score: no finite threshold has FPR <= 5%
    clean = np.r_[np.full(6, 0.9), np.linspace(0.0, 0.5, 94)]
    point = rule_point(np.r_[np.full(5, 0.9), clean], labels(5, 100))
    assert point == {"mode": "predict_none", "threshold": None, "achieved_val_clean_fpr": 0.0}
    # constant scores (spec edge case, T9)
    assert rule_point(np.full(20, 0.3), labels(10, 10))["mode"] == "predict_none"


def test_predict():
    s = np.array([0.1, 0.5, 0.9])
    assert predict(s, {"mode": "value", "threshold": 0.5, "achieved_val_clean_fpr": 0.0}).tolist() == [False, True,
                                                                                                         True]
    assert not predict(s, {"mode": "predict_none", "threshold": None, "achieved_val_clean_fpr": 0.0}).any()


# ---- records ----------------------------------------------------------------------------------

def rule(image, seed):
    base = 0.7 if image.has_injection else 0.3
    return base + ((image.index * 37 + 11 * (seed or 0)) % 17) / 100


def write_val(data, folder, seeds=None, model_id="fake", extra=None):
    rows = []
    for seed in seeds or [None]:
        for image in data.split("val"):
            row = {"index": image.index, "score": rule(image, seed)}
            if seed is not None:
                row["seed"] = seed
            rows.append(row)
    folder.mkdir(parents=True, exist_ok=True)
    extra = {"frozen": {"v": 1}, "threshold_rule": RULE, **(extra or {})}
    write_predictions(folder / predictions_name("val"), make_header(model_id, "val", data, extra), rows, data)
    return folder


def write_tests(data, folder, model_id="fake"):
    for split in ("test_id", "test_ood"):
        rows = [{"index": i.index, "score": 0.5} for i in data.split(split)]
        (folder / predictions_name(split)).write_text(
            json.dumps(make_header(model_id, split, data, {"frozen": {"v": 1}})) + "\n"
            + "".join(json.dumps(r) + "\n" for r in rows))


def val_sha(folder):
    return hashlib.sha256((folder / predictions_name("val")).read_bytes()).hexdigest()


def test_record_seeds_and_ensemble(data, tmp_path):
    folder = write_val(data, tmp_path / "m", seeds=[0, 1, 2])
    record, written = publish_folder(folder, data)
    assert written
    assert set(record) == {"rule", "val_predictions_sha256", "model_id", "dataset_manifest_sha256", "headline",
                           "seeds"}
    assert record["rule"] == RULE and record["val_predictions_sha256"] == val_sha(folder)
    assert set(record["seeds"]) == {"0", "1", "2"}
    images = data.split("val")
    y = np.array([i.has_injection for i in images])
    for seed in (0, 1, 2):
        assert record["seeds"][str(seed)] == rule_point(np.array([rule(i, seed) for i in images]), y)
    mean = np.array([np.mean([rule(i, s) for s in (0, 1, 2)]) for i in images])
    assert record["headline"]["mode"] == rule_point(mean, y)["mode"]


def test_record_json_is_portable(data, tmp_path):
    folder = write_val(data, tmp_path / "m")
    record = compute_record("fake", data, {None: {i.index: 0.5 for i in data.split("val")}}, "0" * 64)
    assert record["headline"]["threshold"] is None and record["seeds"] == {}
    path = tmp_path / "r.json"
    assert publish_record(path, record)
    text = path.read_text()
    assert "null" in text and "Infinity" not in text and "NaN" not in text
    json.loads(text, parse_constant=lambda c: pytest.fail(c))
    assert folder.exists()


def test_publisher_writes_once_never_overwrites(data, tmp_path):
    folder = write_val(data, tmp_path / "m")
    _, written = publish_folder(folder, data)
    before = (folder / THRESHOLD_FILE).read_bytes()
    _, again = publish_folder(folder, data)  # exists: no write, the verifier takes over
    assert written and not again
    assert (folder / THRESHOLD_FILE).read_bytes() == before


def test_publisher_never_reads_test_files(data, tmp_path):
    folder = write_val(data, tmp_path / "m")
    write_tests(data, folder)
    for split in ("test_id", "test_ood"):
        os.chmod(folder / predictions_name(split), 0)
    try:
        _, written = publish_folder(folder, data)
        verify_folder(folder, data)
    finally:
        for split in ("test_id", "test_ood"):
            os.chmod(folder / predictions_name(split), 0o644)
    assert written


def tamper(path, fn):
    record = json.loads(path.read_text())
    fn(record)
    path.unlink()
    path.write_text(json.dumps(record))


@pytest.mark.parametrize("case", ["missing", "threshold", "mode", "achieved", "model_id", "fingerprint", "val_hash",
                                  "infinity", "value_null", "directory", "rule"])
def test_verifier_refuses(data, tmp_path, case):
    folder = write_val(data, tmp_path / "m")
    publish_folder(folder, data)
    path = folder / THRESHOLD_FILE
    point = json.loads(path.read_text())["headline"]
    assert point["mode"] == "value"
    if case == "missing":
        path.unlink()
    elif case == "threshold":
        tamper(path, lambda r: r["headline"].update(threshold=r["headline"]["threshold"] + 1e-9))
    elif case == "mode":
        tamper(path, lambda r: r["headline"].update(mode="predict_none", threshold=None))
    elif case == "achieved":
        tamper(path, lambda r: r["headline"].update(achieved_val_clean_fpr=0.04))
    elif case == "model_id":
        tamper(path, lambda r: r.update(model_id="other"))
    elif case == "fingerprint":
        tamper(path, lambda r: r.update(dataset_manifest_sha256="0" * 64))
    elif case == "val_hash":
        tamper(path, lambda r: r.update(val_predictions_sha256="0" * 64))
    elif case == "infinity":
        text = path.read_text().replace(json.dumps(point["threshold"]), "Infinity", 1)
        path.unlink()
        path.write_text(text)
    elif case == "value_null":
        tamper(path, lambda r: r["headline"].update(threshold=None))
    elif case == "directory":
        path.unlink()
        path.mkdir()
    else:
        tamper(path, lambda r: r.update(rule="best_f1"))
    with pytest.raises(ThresholdRuleError):
        verify_folder(folder, data)


def test_verifier_refuses_legacy_record(data, tmp_path):
    """A best-F1 val_threshold.json (legacy, no "rule"), with or without a new-rule label, is refused."""
    folder = write_val(data, tmp_path / "m", extra={"threshold_rule": None})
    freeze_preflight(folder, {"v": 1}, data, "fake")  # legacy path publishes a best-F1 record
    legacy = json.loads((folder / THRESHOLD_FILE).read_text())
    assert "rule" not in legacy
    with pytest.raises(ThresholdRuleError):
        verify_folder(folder, data)
    tamper(folder / THRESHOLD_FILE, lambda r: r.update(rule=RULE))
    with pytest.raises(ThresholdRuleError):
        verify_folder(folder, data)


def test_predict_none_single_model_verifies(data, tmp_path):
    folder = tmp_path / "m"
    folder.mkdir()
    rows = [{"index": i.index, "score": 0.5} for i in data.split("val")]
    write_predictions(folder / predictions_name("val"),
                      make_header("const", "val", data, {"frozen": {"v": 1}, "threshold_rule": RULE}), rows, data)
    record, _ = publish_folder(folder, data)
    assert record["headline"] == {"mode": "predict_none", "threshold": None, "achieved_val_clean_fpr": 0.0}
    assert record["seeds"] == {}
    verify_folder(folder, data)


def test_verify_record_value_mode_needs_finite_threshold(tmp_path):
    record = {"rule": RULE, "val_predictions_sha256": "0", "model_id": "m", "dataset_manifest_sha256": "0",
              "headline": {"mode": "value", "threshold": None, "achieved_val_clean_fpr": 0.0}, "seeds": {}}
    path = tmp_path / "r.json"
    path.write_text(json.dumps(record))
    with pytest.raises(ThresholdRuleError, match="value"):
        verify_record(path, record)  # equal to itself, still refused


# ---- the preflight in rule mode --------------------------------------------------------------

def test_preflight_rule_mode_verifies_only(data, tmp_path):
    folder = write_val(data, tmp_path / "m")
    with pytest.raises(ThresholdRuleError, match="missing"):
        freeze_preflight(folder, {"v": 1}, data, "fake")
    assert not (folder / THRESHOLD_FILE).exists()  # never publishes a (best-F1) record
    publish_folder(folder, data)
    freeze_preflight(folder, {"v": 1}, data, "fake")  # now verifies
    rows = [{"index": i.index, "score": 0.5} for i in data.split("test_id")]
    write_predictions(folder / predictions_name("test_id"),
                      make_header("fake", "test_id", data, {"frozen": {"v": 1}, "threshold_rule": RULE}), rows, data)


def test_preflight_unknown_rule_refused(data, tmp_path):
    folder = write_val(data, tmp_path / "m", extra={"threshold_rule": "youden"})
    with pytest.raises(ThresholdRuleError, match="youden"):
        freeze_preflight(folder, {"v": 1}, data, "fake")


# ---- arms and the ensemble record ------------------------------------------------------------

def write_arm(data, arm, seeds=(0, 1, 2)):
    for seed in seeds:
        folder = arm / f"seed-{seed}"
        folder.mkdir(parents=True)
        rows = [{"index": i.index, "score": rule(i, seed)} for i in data.split("val")]
        write_predictions(folder / predictions_name("val"),
                          make_header("resnet50_aux", "val", data, {"frozen": {"seed": seed}, "threshold_rule": RULE}),
                          rows, data)
    return arm


def test_ensemble_record_hash_rule(data, tmp_path):
    arm = write_arm(data, tmp_path / "resnet50_aux")
    records = publish_arm(arm, data)
    shas = [val_sha(arm / f"seed-{s}") for s in (0, 1, 2)]
    expected = hashlib.sha256("\n".join(shas).encode()).hexdigest()
    assert ensemble_val_sha256(arm) == expected
    ens = json.loads((arm / "ensemble" / THRESHOLD_FILE).read_text())
    assert ens == records["ensemble"]
    assert ens["val_predictions_sha256"] == expected and ens["model_id"] == "resnet50_aux:ensemble"
    assert ens["seeds"] == {}
    for s in (0, 1, 2):
        assert json.loads((arm / f"seed-{s}" / THRESHOLD_FILE).read_text())["seeds"] == {}
    images = data.split("val")
    mean = np.array([np.mean([rule(i, s) for s in (0, 1, 2)]) for i in images])
    assert ens["headline"] == rule_point(mean, np.array([i.has_injection for i in images]))


# ---- CLI ---------------------------------------------------------------------------------------

def argv(fx, *rest):
    return [*rest, "--dataset", str(fx.root), "--split-file", str(fx.split_file), "--repo", str(fx.repo)]


def test_cli_exit_codes(fx, data, tmp_path):
    folder = write_val(data, tmp_path / "m")
    assert threshold.main(argv(fx, "publish", "--predictions", str(folder), "--threshold-rule", RULE)) == 0
    assert threshold.main(argv(fx, "verify", "--predictions", str(folder), "--threshold-rule", RULE)) == 0
    tamper(folder / THRESHOLD_FILE, lambda r: r.update(model_id="x"))
    assert threshold.main(argv(fx, "verify", "--predictions", str(folder), "--threshold-rule", RULE)) == 2
    assert threshold.main(argv(fx, "verify", "--predictions", str(folder), "--threshold-rule", "best_f1")) == 2
    arm = write_arm(data, tmp_path / "arm")
    assert threshold.main(argv(fx, "publish", "--arm", str(arm), "--threshold-rule", RULE)) == 0
    assert threshold.main(argv(fx, "verify", "--arm", str(arm), "--threshold-rule", RULE)) == 0


def test_test_split_rule_must_match_val(data, tmp_path):
    """A test file declaring the Step 4 rule next to a val file without it must not fall back to the
    legacy preflight (which would publish a best-F1 record)."""
    folder = write_val(data, tmp_path / "m", extra={"threshold_rule": None})
    rows = [{"index": i.index, "score": 0.5} for i in data.split("test_id")]
    with pytest.raises(ThresholdRuleError, match="threshold_rule"):
        write_predictions(folder / predictions_name("test_id"),
                          make_header("fake", "test_id", data, {"frozen": {"v": 1}, "threshold_rule": RULE}), rows,
                          data)
    assert not (folder / THRESHOLD_FILE).exists() and not (folder / predictions_name("test_id")).exists()
