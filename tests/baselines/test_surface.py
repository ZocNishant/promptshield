"""Surface LR, the shared baseline runner and Oracle surface (spec "Baseline 1–2", F8, F17; plan Task 7)."""

import json
from pathlib import Path

import numpy as np
import pytest

from promptshield.baselines import oracle_surface, runner
from promptshield.baselines.surface import CS, SurfaceModel, features, fit_surface_lr
from promptshield.eval import evaluate
from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.predictions import PredictionsError, make_header, write_predictions
from promptshield.generator.phrases import all_attacks, load_attack_phrases, load_benign_phrases
from promptshield.generator.surface import FEATURE_NAMES, load_verbs, surface_features

REPO = Path(__file__).resolve().parents[2]
VERBS = load_verbs(REPO / "configs" / "imperative_verbs.txt")


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def test_features_identical_to_generator():
    phrases = all_attacks(load_attack_phrases(REPO / "configs/injections_v1.txt"))
    phrases += load_benign_phrases(REPO / "configs/benign_v1.txt")
    texts = [p.text for p in phrases]
    assert len(FEATURE_NAMES) == 16
    x = features(texts, VERBS)
    assert x.shape == (len(texts), 16)
    assert np.array_equal(x, np.array([surface_features(t, VERBS) for t in texts]))


def toy(n_groups=10):
    texts, labels, groups = [], [], []
    for g in range(n_groups):
        for k in range(3):
            texts += [f"Click now {g}{k}!!", f"a calm note about item {g} {k}"]
            labels += [1, 0]
            groups += [f"c{g}", f"c{g}"]
    return texts, labels, groups


def test_c_tie_smaller():
    model = fit_surface_lr(*toy(), VERBS)  # "!" separates perfectly: every C has CV AUROC 1.0
    assert set(model.cv_auroc.values()) == {1.0}
    assert model.C == min(CS) == 0.01


def test_c_picks_best_mean_auroc(monkeypatch):
    from promptshield.baselines import surface
    means = {0.01: 0.6, 0.1: 0.8, 1.0: 0.8, 10.0: 0.7, 100.0: 0.5}
    monkeypatch.setattr(surface, "_cv_auroc", lambda x, y, g, c: means[c])
    assert fit_surface_lr(*toy(), VERBS).C == 0.1


def test_fit_deterministic():
    texts, labels, groups = toy()
    labels = [lab if i % 7 else 1 - lab for i, lab in enumerate(labels)]  # some noise, so C matters
    a, b = fit_surface_lr(texts, labels, groups, VERBS), fit_surface_lr(texts, labels, groups, VERBS)
    assert (a.C, a.sha256(), a.cv_auroc) == (b.C, b.sha256(), b.cv_auroc)
    assert np.array_equal(a.score(texts), b.score(texts))


def test_empty_string_scored():
    model = fit_surface_lr(*toy(), VERBS)
    (score,) = model.score([""])
    assert np.isfinite(score)
    assert isinstance(model, SurfaceModel) and len(model.sha256()) == 64


def fake_rows(data, split):
    return [{"index": i.index, "score": float(i.has_injection)} for i in data.split(split)]


def test_score_splits_val_first_then_preflight_then_test(data, tmp_path, monkeypatch):
    calls = []
    real = runner.freeze_preflight

    def preflight(*args):
        calls.append("preflight")
        return real(*args)

    def score_split(split):
        calls.append(split)
        if split != "val":  # the val threshold is on disk before any test scoring (Codex review of PR #29)
            assert (tmp_path / "m" / "val_threshold.json").exists()
        return fake_rows(data, split)

    monkeypatch.setattr(runner, "freeze_preflight", preflight)
    runner.score_splits(data, tmp_path / "m", "m", {"C": 1.0}, {"input": "x"}, score_split)
    assert calls == ["val", "preflight", "test_id", "test_ood"]
    assert sorted(p.name for p in (tmp_path / "m").iterdir()) == [
        "predictions-test_id.jsonl", "predictions-test_ood.jsonl", "predictions-val.jsonl", "val_threshold.json"]
    header = json.loads((tmp_path / "m" / "predictions-test_id.jsonl").read_text().splitlines()[0])
    assert header["extra"] == {"input": "x", "frozen": {"C": 1.0}}


def test_oracle_test_inference_never_starts_on_failed_preflight(fx, data, tmp_path, monkeypatch):
    out = tmp_path / "m"
    write_predictions(out / "predictions-val.jsonl", make_header("m", "val", data, {"frozen": {"C": -1}}),
                      fake_rows(data, "val"), data)
    seen = []

    def score_split(split):
        seen.append(split)
        return fake_rows(data, split)

    with pytest.raises(PredictionsError, match="frozen"):
        runner.score_splits(data, out, "m", {"C": 1.0}, {}, score_split)
    assert seen == []
    # through the CLI: exit 2, the model never scored any image, no test file written
    scored = []
    real_score = SurfaceModel.score
    monkeypatch.setattr(SurfaceModel, "score", lambda self, texts: scored.append(len(texts)) or real_score(self, texts))
    assert oracle_surface.main(["--dataset", str(fx.root), "--out", str(out), "--split-file", str(fx.split_file),
                                "--repo", str(fx.repo)]) == 2
    assert scored == []
    assert sorted(p.name for p in out.iterdir()) == ["predictions-val.jsonl"]


@pytest.mark.parametrize("case", ["header_only", "other_dataset"])
def test_bad_val_file_refused_before_test_scoring(data, tmp_path, case):
    out = tmp_path / "m"
    out.mkdir()
    h = make_header("m", "val", data, {"frozen": {"C": 1.0}})
    rows = [] if case == "header_only" else fake_rows(data, "val")
    if case == "other_dataset":
        h["dataset_manifest_sha256"] = "0" * 64
    (out / "predictions-val.jsonl").write_text("".join(json.dumps(x) + "\n" for x in [h, *rows]))
    seen = []

    def score_split(split):
        seen.append(split)
        return fake_rows(data, split)

    with pytest.raises(PredictionsError, match="header only" if case == "header_only" else "fingerprint"):
        runner.score_splits(data, out, "m", {"C": 1.0}, {}, score_split)
    assert seen == []
    assert sorted(p.name for p in out.iterdir()) == ["predictions-val.jsonl"]


def test_resumed_run_skips_matching_files(data, tmp_path):
    seen = []

    def score_split(split):
        seen.append(split)
        return fake_rows(data, split)

    out = tmp_path / "m"
    write_predictions(out / "predictions-val.jsonl", make_header("m", "val", data, {"frozen": {"C": 1.0}}),
                      fake_rows(data, "val"), data)
    runner.score_splits(data, out, "m", {"C": 1.0}, {}, score_split)
    assert seen == ["test_id", "test_ood"]  # val matched and was not scored again


@pytest.mark.parametrize("name", ["predictions-test_id.jsonl", "predictions-test_ood.jsonl", "results.json"])
def test_existing_test_output_refused_before_any_scoring(data, tmp_path, name):
    out = tmp_path / "m"
    out.mkdir()
    (out / name).write_text("theirs")
    seen = []
    with pytest.raises(PredictionsError, match="never overwritten"):
        runner.score_splits(data, out, "m", {"C": 1.0}, {}, lambda s: seen.append(s) or fake_rows(data, s))
    assert seen == [] and (out / name).read_text() == "theirs"
    assert sorted(p.name for p in out.iterdir()) == [name]


def test_incomplete_rows_are_internal_error(data, tmp_path):
    with pytest.raises(RuntimeError, match="val"):
        runner.score_splits(data, tmp_path / "m", "m", {"C": 1.0}, {}, lambda s: fake_rows(data, s)[1:])
    assert not (tmp_path / "m" / "predictions-val.jsonl").exists()


def seeded_rows(data, split, seeds=(0, 1, 2)):
    return [{**r, "seed": s} for s in seeds for r in fake_rows(data, split)]


def test_seeded_rows_accepted_once_per_seed(data, tmp_path):
    out = tmp_path / "m"
    runner.score_splits(data, out, "m", {"C": 1.0}, {}, lambda s: seeded_rows(data, s))
    assert (out / "predictions-test_ood.jsonl").exists()


def test_seeded_rows_missing_one_seed_image_is_internal_error(data, tmp_path):
    def rows(split):
        r = seeded_rows(data, split)
        return r[:-1]  # the last seed lacks one image

    with pytest.raises(RuntimeError, match="seed 2"):
        runner.score_splits(data, tmp_path / "m", "m", {"C": 1.0}, {}, rows)
    assert not (tmp_path / "m" / "predictions-val.jsonl").exists()


def test_lock_held_and_released(data, tmp_path):
    out = tmp_path / "m"

    def score_split(split):
        assert (out / ".lock").exists()
        return fake_rows(data, split)

    runner.score_splits(data, out, "m", {"C": 1.0}, {}, score_split)
    assert not (out / ".lock").exists()


def test_oracle_end_to_end_fixture(fx, data, tmp_path):
    out = tmp_path / "oracle_surface"
    args = ["--dataset", str(fx.root), "--split-file", str(fx.split_file), "--repo", str(fx.repo)]
    assert oracle_surface.main([*args, "--out", str(out)]) == 0
    header = json.loads((out / "predictions-val.jsonl").read_text().splitlines()[0])
    assert header["model_id"] == "oracle_surface" and header["extra"]["input"] == "oracle text"
    assert set(header["extra"]["frozen"]) == {"C", "coef_sha256", "verbs_sha256"}
    assert evaluate.main([*args, "--predictions", str(out), "--out", str(out), "--resamples", "30"]) == 0
    assert oracle_surface.main([*args, "--out", str(out)]) == 2  # everything exists: never redone silently
