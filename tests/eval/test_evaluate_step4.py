"""``evaluate --threshold-rule val_clean_fpr<=0.05`` (plan Task 9), and the legacy path unchanged."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from promptshield.eval import evaluate
from promptshield.eval.arm import load_model
from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.metrics import auroc
from promptshield.eval.step4_results import POST_HOC_NOTE, compute_step4_results
from promptshield.eval.threshold_rule import RULE
from promptshield.eval.val_threshold import THRESHOLD_FILE

sys.path.insert(0, str(Path(__file__).parent))
from step4_helpers import logit_rule, write_arm, write_folder

N = 40


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def argv(fx, preds, out, *extra):
    return ["--dataset", str(fx.root), "--predictions", str(preds), "--out", str(out), "--resamples", str(N),
            "--split-file", str(fx.split_file), "--repo", str(fx.repo), *extra]


def test_step4_mode_on_arm(fx, data, tmp_path):
    arm = write_arm(data, tmp_path / "resnet50_aux", model_id="resnet50_aux")
    oracle = write_folder(data, tmp_path / "oracle", model_id="oracle", slots=None)
    out = tmp_path / "out"
    assert evaluate.main(argv(fx, arm, out, "--threshold-rule", RULE, "--oracle", str(oracle))) == 0
    r = json.loads((out / "results.json").read_text())
    assert r["threshold_rule"] == RULE and r["post_hoc_note"] is None and r["kind"] == "arm"
    assert r["seeds_used"] == [0, 1, 2] and r["oracle"] == "oracle"
    assert set(r["records_sha256"]) == {"seed-0", "seed-1", "seed-2", "ensemble"}
    split = r["splits"]["test_ood"]
    assert {"per_seed_mean", "ensemble", "clean_false_alarms", "breakdowns", "slot_selection",
            "surface_tracking"} <= set(split)
    images = data.split("test_ood")
    y = np.array([i.has_injection for i in images])
    per_seed = [auroc(np.array([logit_rule(i, s) for i in images]), y) for s in (0, 1, 2)]
    assert split["per_seed_mean"]["metrics"]["auroc"]["value"] == pytest.approx(np.mean(per_seed))
    assert split["per_seed_mean"]["metrics"]["auroc"]["min_max"] == pytest.approx([min(per_seed), max(per_seed)])
    assert set(r["half_width"]) >= {"val", "test_id", "test_ood", "v1_1_triggered"}
    assert r["half_width"]["v1_1_triggered"] == "unavailable" and r["half_width"]["role"] == "descriptive"
    assert "slot_baselines" in r and "majority_container" in r["slot_baselines"]["val"]
    md = (out / "results.md").read_text()
    assert "v1.1 decision: unavailable" in md
    assert "val_clean_fpr<=0.05" in md and "F1" in md


def test_step4_mode_seeded_single_file(fx, data, write_model, tmp_path):
    """DistilBERT form (Step 3, post-hoc path): one file with seeds, reported both ways."""
    from promptshield.eval.threshold_rule import publish_folder
    from promptshield.eval.val_threshold import THRESHOLD_FILE
    folder = write_model(data, tmp_path / "distilbert", seeds=[0, 1, 2], model_id="distilbert")
    rows = tmp_path / "rows"
    rows.mkdir()
    publish_folder(folder, data, record_path=rows / THRESHOLD_FILE)
    model = load_model(folder, data, rows, source="step3_posthoc")
    r = compute_step4_results(data, model, N, oracle=None)
    assert r["post_hoc_note"] == POST_HOC_NOTE
    split = r["splits"]["test_ood"]
    images = data.split("test_ood")
    y = np.array([i.has_injection for i in images])
    mean_scores = np.array([np.mean([model.scores["test_ood"][s][i.index] for s in (0, 1, 2)]) for i in images])
    assert split["ensemble"]["metrics"]["auroc"]["value"] == pytest.approx(auroc(mean_scores, y))
    assert "slot_selection" not in split and "surface_tracking" not in split


def test_single_model_has_no_ensemble(data, tmp_path):
    model = load_model(write_folder(data, tmp_path / "oracle", slots=None), data)
    r = compute_step4_results(data, model, N, oracle=None)
    assert "ensemble" not in r["splits"]["val"] and "half_width" not in r


def test_predict_none_metrics(data, tmp_path):
    """Review Focus 4: a predict_none point predicts nothing injected."""
    folder = write_folder(data, tmp_path / "const", rule=lambda image, seed: 0.0, slots=None)
    model = load_model(folder, data)
    assert model.headline_point["mode"] == "predict_none"
    m = compute_step4_results(data, model, N, oracle=None)["splits"]["test_ood"]["per_seed_mean"]
    for name in ("tpr", "clean_fpr", "precision", "f1"):
        assert m["metrics"][name]["value"] == 0.0


def test_step4_refuses_unverified_record(fx, data, tmp_path):
    folder = write_folder(data, tmp_path / "m", slots=None)
    path = folder / THRESHOLD_FILE
    record = json.loads(path.read_text())
    record["headline"]["achieved_val_clean_fpr"] = 0.5
    path.unlink()
    path.write_text(json.dumps(record))
    out = tmp_path / "out"
    assert evaluate.main(argv(fx, folder, out, "--threshold-rule", RULE)) == 2
    assert not (out / "results.json").exists()


def test_unknown_rule_and_flag_misuse_exit_2(fx, data, tmp_path):
    folder = write_folder(data, tmp_path / "m", slots=None)
    assert evaluate.main(argv(fx, folder, tmp_path / "o1", "--threshold-rule", "youden")) == 2
    assert evaluate.main(argv(fx, folder, tmp_path / "o2", "--post-hoc")) == 2  # Step 4 flags need the rule


def test_threshold_dir_and_post_hoc_cli(fx, data, write_model, tmp_path):
    from promptshield.eval.threshold_rule import publish_folder
    folder = write_model(data, tmp_path / "m", model_id="m")  # a committed-Step 3-style folder
    records = tmp_path / "rows" / "m"
    records.mkdir(parents=True)
    publish_folder(folder, data, record_path=records / THRESHOLD_FILE)
    assert evaluate.main(argv(fx, folder, records, "--threshold-rule", RULE, "--threshold-dir", str(records),
                              "--post-hoc")) == 0
    r = json.loads((records / "results.json").read_text())
    assert r["post_hoc_note"] == POST_HOC_NOTE and "threshold rule chosen post hoc" in (records / "results.md").read_text()


def test_legacy_mode_byte_identical():
    """compute_results (no --threshold-rule) equals the snapshot taken from main's code before 4d."""
    import importlib.util
    fixtures = Path(__file__).parent / "fixtures"
    spec = importlib.util.spec_from_file_location("legacy_snap", fixtures / "legacy_snap.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.run(str(Path(__file__).parents[2])) == json.loads((fixtures / "legacy_results.json").read_text())


def test_post_hoc_refuses_native_files(fx, data, tmp_path):
    """The post-hoc path is for committed Step 3 inputs only (Codex re-check of PR #35)."""
    folder = write_folder(data, tmp_path / "m", slots=None)
    out = tmp_path / "out"
    assert evaluate.main(argv(fx, folder, out, "--threshold-rule", RULE, "--post-hoc")) == 2
    assert not (out / "results.json").exists()
