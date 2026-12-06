"""Loading a Step 4 model: an arm of seed folders, a seeded single file, or one model (plan Task 3)."""

import json
import sys
from pathlib import Path

import pytest

from promptshield.eval.arm import load_model
from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.predictions import PredictionsError
from promptshield.eval.threshold_rule import ThresholdRuleError
from promptshield.eval.val_threshold import THRESHOLD_FILE

sys.path.insert(0, str(Path(__file__).parent))
from step4_helpers import logit_rule, write_arm, write_folder


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def test_arm_loads_seed_folders(data, tmp_path):
    arm = write_arm(data, tmp_path / "resnet50_aux", model_id="resnet50_aux")
    model = load_model(arm, data)
    assert model.kind == "arm" and model.name == "resnet50_aux" and model.seeds == (0, 1, 2)
    image = data.split("test_ood")[0]
    assert model.logits["test_ood"][1][image.index] == logit_rule(image, 1)
    assert set(model.seed_points) == {0, 1, 2}
    ens = json.loads((arm / "ensemble" / THRESHOLD_FILE).read_text())
    assert model.headline_point == ens["headline"]
    assert set(model.record_sha256) == {"seed-0", "seed-1", "seed-2", "ensemble"}


def legacy(data, write_model, folder, seeds=None, model_id="fake", rule=None):
    """A committed-Step 3-style folder (no threshold_rule; its own best-F1 record) and a rows folder
    holding the Step 4 record published from its val file, as results/step-4/step3-rows does."""
    from promptshield.eval.threshold_rule import publish_folder
    kw = {"rule": rule} if rule else {}
    write_model(data, folder, seeds=seeds, model_id=model_id, **kw)
    rows = folder.parent / f"{folder.name}-rows"
    rows.mkdir()
    publish_folder(folder, data, record_path=rows / THRESHOLD_FILE)
    return folder, rows


def test_single_seeded_file_is_model(data, write_model, tmp_path):
    folder, rows = legacy(data, write_model, tmp_path / "distilbert", seeds=[0, 1, 2])
    model = load_model(folder, data, rows, source="step3_posthoc")
    assert model.kind == "seeded_file" and model.seeds == (0, 1, 2) and set(model.seed_points) == {0, 1, 2}
    assert model.source == "step3_posthoc"


def test_single_model(data, tmp_path):
    model = load_model(write_folder(data, tmp_path / "oracle"), data)
    assert model.kind == "single" and model.seeds == () and model.seed_points == {}
    assert set(model.scores["val"]) == {None}


def test_threshold_dir_mirrors_layout(data, tmp_path):
    folder = write_folder(data, tmp_path / "m")
    records = tmp_path / "records"
    records.mkdir()
    (folder / THRESHOLD_FILE).rename(records / THRESHOLD_FILE)  # the record kept elsewhere (Step 3 rows)
    assert load_model(folder, data, threshold_dir=records).headline_point["mode"] in ("value", "predict_none")
    with pytest.raises(ThresholdRuleError, match="missing"):
        load_model(folder, data)


@pytest.mark.parametrize("case", ["bad_seed_name", "empty", "seeded_seed_folder", "no_ensemble"])
def test_arm_refusals(data, tmp_path, case):
    arm = tmp_path / "arm"
    if case == "bad_seed_name":
        write_arm(data, arm)
        (arm / "seed-x").mkdir()
    elif case == "empty":
        arm.mkdir()
        (arm / "seed-0").mkdir()
        (arm / "seed-0").rmdir()
        (arm / "notes").mkdir()
    elif case == "seeded_seed_folder":
        write_folder(data, arm / "seed-0", seeds=(0, 1))
    else:
        write_arm(data, arm)
        (arm / "ensemble" / THRESHOLD_FILE).unlink()
    with pytest.raises(PredictionsError):
        load_model(arm, data)


def test_arm_records_verified(data, tmp_path):
    arm = write_arm(data, tmp_path / "arm")
    path = arm / "seed-1" / THRESHOLD_FILE
    record = json.loads(path.read_text())
    record["model_id"] = "other"
    path.unlink()
    path.write_text(json.dumps(record))
    with pytest.raises(ThresholdRuleError):
        load_model(arm, data)


# ---- Codex review of PR #35, P1: one run per seed, the same run in every split --------------------

def _swap_in(src_folder, dst_folder, split):
    from promptshield.eval.predictions import predictions_name
    dst = dst_folder / predictions_name(split)
    dst.unlink()
    dst.write_bytes((src_folder / predictions_name(split)).read_bytes())


def test_swapped_test_file_from_another_seed_refused(data, tmp_path):
    arm = write_arm(data, tmp_path / "arm")
    _swap_in(arm / "seed-2", arm / "seed-1", "test_ood")  # same model id and dataset, another run
    with pytest.raises(PredictionsError, match="frozen"):
        load_model(arm, data)


def test_seed_folder_must_declare_its_seed(data, tmp_path):
    arm = write_arm(data, tmp_path / "arm", seeds=(0, 1))
    (arm / "seed-1").rename(arm / "seed-5")  # seed 1's run filed under seed 5
    with pytest.raises(PredictionsError, match="seed"):
        load_model(arm, data)


def test_swapped_file_in_single_folder_refused(data, tmp_path):
    a = write_folder(data, tmp_path / "a", model_id="m")
    b = write_folder(data, tmp_path / "b", model_id="m", rule=lambda image, seed: -logit_rule(image, seed))
    from promptshield.eval.predictions import make_header, predictions_name
    path = b / predictions_name("test_id")
    lines = path.read_text().splitlines()
    head = json.loads(lines[0])
    head["extra"]["frozen"] = {"model": "other-run"}
    path.unlink()
    path.write_text("\n".join([json.dumps(head), *lines[1:]]) + "\n")
    _swap_in(b, a, "test_id")
    with pytest.raises(PredictionsError, match="frozen"):
        load_model(a, data)
    assert make_header  # imported for symmetry with the writers


@pytest.mark.parametrize("case", ["extra_test_seed", "missing_test_seed"])
def test_seeded_file_seed_sets_must_match(data, write_model, tmp_path, case):
    folder, rows = legacy(data, write_model, tmp_path / "d", seeds=[0, 1, 2])
    other, _ = legacy(data, write_model, tmp_path / "e", seeds=[0, 1, 2, 3] if case == "extra_test_seed" else [0, 1])
    _swap_in(other, folder, "test_ood")
    with pytest.raises(PredictionsError, match="seeds"):
        load_model(folder, data, rows, source="step3_posthoc")


# ---- Codex re-check of PR #35, P1: native files carry a role-appropriate run identity ----------------

def _rewrite_frozen(folder, frozen_fn):
    from promptshield.eval.predictions import predictions_name
    for split in ("val", "test_id", "test_ood"):
        path = folder / predictions_name(split)
        lines = path.read_text().splitlines()
        head = json.loads(lines[0])
        head["extra"]["frozen"] = frozen_fn(head["extra"]["frozen"])
        path.unlink()
        path.write_text("\n".join([json.dumps(head), *lines[1:]]) + "\n")


@pytest.mark.parametrize("case", ["null", "absent_key", "null_key", "not_hex"])
def test_native_single_needs_checkpoint_identity(data, tmp_path, case):
    folder = write_folder(data, tmp_path / "m", model_id="m")

    def edit(frozen):
        if case == "null":
            return None
        frozen = dict(frozen)
        if case == "absent_key":
            del frozen["weights_sha256"]
        elif case == "null_key":
            frozen["config_sha256"] = None
        else:
            frozen["weights_sha256"] = "abc"
        return frozen
    _rewrite_frozen(folder, edit)
    with pytest.raises(PredictionsError, match="extra.frozen"):
        load_model(folder, data)


@pytest.mark.parametrize("seed", [None, "1", True, 1.0])
def test_seed_folder_needs_integer_seed(data, tmp_path, seed):
    arm = write_arm(data, tmp_path / "arm", seeds=(0, 1))

    def edit(frozen):
        frozen = dict(frozen)
        if seed is None:
            del frozen["seed"]
        else:
            frozen["seed"] = seed
        return frozen
    _rewrite_frozen(arm / "seed-1", edit)
    with pytest.raises(PredictionsError, match="seed"):
        load_model(arm, data)


def test_seed_folder_needs_lock1_and_plan(data, tmp_path):
    arm = write_arm(data, tmp_path / "arm", seeds=(0, 1))
    _rewrite_frozen(arm / "seed-0", lambda f: {k: v for k, v in f.items() if k != "lock1_sha256"})
    with pytest.raises(PredictionsError, match="lock1_sha256"):
        load_model(arm, data)


def test_native_seeded_single_file_refused(data, tmp_path):
    folder = write_folder(data, tmp_path / "d", seeds=(0, 1, 2), slots=None)
    with pytest.raises(PredictionsError, match="arm"):
        load_model(folder, data)


def test_legacy_inputs_only_through_compatibility_path(data, write_model, tmp_path):
    folder, rows = legacy(data, write_model, tmp_path / "step3", model_id="m")
    with pytest.raises(PredictionsError, match="threshold_rule"):
        load_model(folder, data, rows)  # a Step 3 file is not a native Step 4 model
    assert load_model(folder, data, rows, source="step3_posthoc").source == "step3_posthoc"
    native = write_folder(data, tmp_path / "native", model_id="n")
    with pytest.raises(PredictionsError, match="Step 3"):
        load_model(native, data, source="step3_posthoc")  # the compatibility path is for Step 3 inputs only


def test_predictions_sha256_is_of_bytes_parsed(data, tmp_path):
    import hashlib
    folder = write_folder(data, tmp_path / "m", model_id="m")
    model = load_model(folder, data)
    for name, digest in model.predictions_sha256.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
    assert model.dataset_fingerprint == data.fingerprint and model.runs["model"]["weights_sha256"]
