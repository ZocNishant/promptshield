"""Incremental value over surface (spec "Incremental value over surface"; T14)."""

import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from promptshield.eval import incremental as iv
from promptshield.eval.bootstrap import resample_indices_by
from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.incremental import cross_fit_gain, fold_of, full_coefficient, incremental_value
from promptshield.eval.metrics import auroc
from promptshield.eval.predictions import PredictionsError, predictions_name

sys.path.insert(0, str(Path(__file__).parent))
from step4_helpers import logit_rule, make_images, write_arm, write_folder

N = 60
pytestmark = pytest.mark.filterwarnings("ignore:'penalty' was deprecated:FutureWarning")  # reference fits


def lr():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, fit_intercept=True)


def zfit(train, test):
    centre, scale = train.mean(), train.std()
    if scale == 0:
        scale, centre = 1.0, train[0]
    return (train - centre) / scale, (test - centre) / scale


def reference_gain(o, m, y, folds):
    """A separate, straightforward implementation: an explicit loop over folds, frozen settings."""
    oof_o, oof_om = np.zeros(y.size), np.zeros(y.size)
    for k in sorted(set(folds.tolist())):
        tr, te = folds != k, folds == k
        zo_tr, zo_te = zfit(o[tr], o[te])
        zm_tr, zm_te = zfit(m[tr], m[te])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            a = lr().fit(zo_tr[:, None], y[tr])
            b = lr().fit(np.c_[zo_tr, zm_tr], y[tr])
        oof_o[te] = a.decision_function(zo_te[:, None])
        oof_om[te] = b.decision_function(np.c_[zo_te, zm_te])
    return auroc(oof_om, y) - auroc(oof_o, y)


def reference_coef(o, m, y):
    zo, _ = zfit(o, o)
    zm, _ = zfit(m, m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return lr().fit(np.c_[zo, zm], y).coef_[0][1]


def arrays(images, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([i.has_injection for i in images])
    o = rng.normal(size=y.size) + 0.3 * y
    m = rng.normal(size=y.size) + 1.0 * y
    folds = np.array([fold_of("test_ood", i.attack_cluster_id) for i in images])
    return o, m, y, folds


def test_fold_rule_frozen_hash():
    expected = int(hashlib.sha256(b"promptshield-iv-fold:test_ood:injections_v1:c3").hexdigest(), 16) % 5
    assert fold_of("test_ood", "injections_v1:c3") == expected
    images = make_images(10, 2)
    by_pair = {}
    for i in images:
        by_pair.setdefault(i.pair_id, set()).add(fold_of("test_ood", i.attack_cluster_id))
    assert all(len(f) == 1 for f in by_pair.values())  # twins share a fold


def test_repeated_cluster_one_fold():
    images = make_images(10, 2)
    idx = np.concatenate([np.flatnonzero([i.attack_cluster_id == "c3" for i in images])] * 3)
    folds = {fold_of("test_ood", images[p].attack_cluster_id) for p in idx}
    assert len(idx) == 12 and len(folds) == 1


def test_matches_reference_implementation():
    images = make_images(12, 3)
    o, m, y, folds = arrays(images)
    gain, reason = cross_fit_gain(o, m, y, folds)
    assert reason is None and gain == pytest.approx(reference_gain(o, m, y, folds), abs=1e-9)
    assert full_coefficient(o, m, y) == pytest.approx(reference_coef(o, m, y), abs=1e-9)
    for idx in resample_indices_by(images, lambda i: i.attack_cluster_id, "x", 5):  # repeated clusters
        g, r = cross_fit_gain(o[idx], m[idx], y[idx], folds[idx])
        if r is None:
            assert g == pytest.approx(reference_gain(o[idx], m[idx], y[idx], folds[idx]), abs=1e-9)
        assert full_coefficient(o[idx], m[idx], y[idx]) == pytest.approx(reference_coef(o[idx], m[idx], y[idx]),
                                                                         abs=1e-9)


def test_scaling_on_training_folds_only():
    images = make_images(12, 3)
    o, m, y, folds = arrays(images, seed=4)
    m = m * 50 + np.where(folds == 0, 400.0, 0.0)  # fold 0 shifted: full-split scaling differs
    gain, _ = cross_fit_gain(o, m, y, folds)

    def full_scaled(o, m, y, folds):
        zo, _ = zfit(o, o)
        zm, _ = zfit(m, m)
        oof_o, oof_om = np.zeros(y.size), np.zeros(y.size)
        for k in sorted(set(folds.tolist())):
            tr, te = folds != k, folds == k
            oof_o[te] = lr().fit(zo[tr][:, None], y[tr]).decision_function(zo[te][:, None])
            oof_om[te] = lr().fit(np.c_[zo, zm][tr], y[tr]).decision_function(np.c_[zo, zm][te])
        return auroc(oof_om, y) - auroc(oof_o, y)

    assert gain == pytest.approx(reference_gain(o, m, y, folds), abs=1e-9)
    assert abs(gain - full_scaled(o, m, y, folds)) > 1e-6


def test_both_models_same_folds(monkeypatch):
    images = make_images(12, 2)
    o, m, y, folds = arrays(images)
    seen = []
    real = iv._fit_score

    def spy(x_train, y_train, x_test):
        seen.append((x_train[:, 0].copy(), y_train.copy(), x_test[:, 0].copy()))
        return real(x_train, y_train, x_test)

    monkeypatch.setattr(iv, "_fit_score", spy)
    cross_fit_gain(o, m, y, folds)
    assert len(seen) % 2 == 0
    for (o_tr, y_tr, o_te), (om_tr, ym_tr, om_te) in zip(seen[::2], seen[1::2]):
        assert np.array_equal(o_tr, om_tr) and np.array_equal(y_tr, ym_tr) and np.array_equal(o_te, om_te)


def test_constant_input_and_empty_fold():
    images = make_images(12, 2)
    o, m, y, folds = arrays(images)
    const = np.full(y.size, 3.0)
    gain, reason = cross_fit_gain(o, const, y, folds)
    assert reason is None and gain == pytest.approx(reference_gain(o, const, y, folds), abs=1e-9)
    keep = folds != folds[0]  # drop one fold entirely: skipped
    g2, r2 = cross_fit_gain(o[keep], m[keep], y[keep], folds[keep])
    assert r2 is None and g2 == pytest.approx(reference_gain(o[keep], m[keep], y[keep], folds[keep]), abs=1e-9)
    one = folds == folds[0]
    assert cross_fit_gain(o[one], m[one], y[one], folds[one])[0] is None  # < 2 non-empty folds


def test_training_set_missing_a_class():
    images = make_images(12, 2)
    o, m, y, folds = arrays(images)
    y2 = y.copy()
    y2[folds != folds[0]] = False  # every training set without fold folds[0] lacks injected images
    gain, reason = cross_fit_gain(o, m, y2, folds)
    assert gain is None and "class" in reason


# ---- the file-level analysis ---------------------------------------------------------------------

@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def ok(path, **identity):
    return None


@pytest.fixture
def files(data, tmp_path):
    arm = write_arm(data, tmp_path / "arm", seeds=(0, 1))
    oracle = write_folder(data, tmp_path / "oracle", slots=None)
    return {s: arm / f"seed-{s}" / predictions_name("test_ood") for s in (0, 1)}, oracle / predictions_name("test_ood")


def test_refuses_without_binding(data, files):
    model_files, oracle_file = files
    with pytest.raises(TypeError):
        incremental_value(model_files, oracle_file, data, "test_ood", N, arm="arm")  # no permissive default
    read = []

    def refuse(path, **identity):
        read.append(path)
        raise PredictionsError(f"{path}: not bound to Lock 2")

    with pytest.raises(PredictionsError, match="Lock 2"):
        incremental_value(model_files, oracle_file, data, "test_ood", N, arm="arm", binding=refuse)
    assert len(read) == 1


def test_unbound_file_refused(data, files):
    model_files, oracle_file = files

    def lock2(path, **identity):
        if path == oracle_file:
            raise PredictionsError(f"{path}: header lock2_sha256 differs from Lock 2")

    with pytest.raises(PredictionsError, match="lock2"):
        incremental_value(model_files, oracle_file, data, "test_ood", N, arm="arm", binding=lock2)


def test_file_level_matches_reference(data, files):
    model_files, oracle_file = files
    out = incremental_value(model_files, oracle_file, data, "test_ood", N, arm="arm", binding=ok)
    images = data.split("test_ood")
    y = np.array([i.has_injection for i in images])
    folds = np.array([fold_of("test_ood", i.attack_cluster_id) for i in images])
    from promptshield.eval.predictions import read_predictions
    o = np.array([read_predictions(oracle_file, data, "test_ood").scores[None][i.index] for i in images])
    ms = [read_predictions(p, data, "test_ood").logits[None] for p in model_files.values()]
    gains = [reference_gain(o, np.array([m[i.index] for i in images]), y, folds) for m in ms]
    assert out["gain"]["value"] == pytest.approx(np.mean(gains), abs=1e-9)
    assert set(out["files_sha256"]) == {str(p) for p in [*model_files.values(), oracle_file]}
    assert out["status"] == "ok" and out["gain"]["ci"] is not None and out["coefficient"]["ci"] is not None


def test_saturated_scores_use_logit(data, files, tmp_path):
    """A score of exactly 1.0 carries no order; the finite logit does, and the analysis reads it."""
    model_files, oracle_file = files
    from promptshield.eval.predictions import read_predictions
    p = read_predictions(model_files[0], data, "test_ood")
    assert p.logits  # the analysis input is the declared logit, never the score
    out = incremental_value({0: model_files[0]}, oracle_file, data, "test_ood", N, arm="arm", binding=ok)
    images = data.split("test_ood")
    m = np.array([p.logits[None][i.index] for i in images])
    o = np.array([read_predictions(oracle_file, data, "test_ood").scores[None][i.index] for i in images])
    y = np.array([i.has_injection for i in images])
    folds = np.array([fold_of("test_ood", i.attack_cluster_id) for i in images])
    assert out["gain"]["value"] == pytest.approx(reference_gain(o, m, y, folds), abs=1e-9)


def test_model_file_without_logits_refused(data, tmp_path, files):
    _, oracle_file = files
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    from promptshield.eval.predictions import make_header, write_predictions
    rows = [{"index": i.index, "score": 0.5} for i in data.split("val")]
    write_predictions(legacy / predictions_name("val"), make_header("l", "val", data, {"frozen": {}}), rows, data)
    with pytest.raises(PredictionsError, match="logit"):
        incremental_value({0: legacy / predictions_name("val")}, oracle_file, data, "val", N, arm="arm", binding=ok)


def test_unavailable_rules(data, files, monkeypatch):
    model_files, oracle_file = files
    calls = {"n": 0}

    def flaky(every):
        """A stand-in gain: always available except every ``every``-th call (call 1 is the full split)."""
        def fn(*a):
            calls["n"] += 1
            return (None, "forced") if calls["n"] > 1 and calls["n"] % every == 0 else (0.05, None)
        return fn

    monkeypatch.setattr(iv, "cross_fit_gain", flaky(10_000))
    n = 300
    few = incremental_value({0: model_files[0]}, oracle_file, data, "test_ood", n, arm="arm", binding=ok)
    assert few["status"] == "ok" and few["excluded_draws"] == 0
    calls["n"] = 0
    monkeypatch.setattr(iv, "cross_fit_gain", flaky(150))  # 2 of 300 draws: ≤ 1%, excluded and counted
    some = incremental_value({0: model_files[0]}, oracle_file, data, "test_ood", n, arm="arm", binding=ok)
    assert some["status"] == "ok" and some["excluded_draws"] == 2
    calls["n"] = 0
    monkeypatch.setattr(iv, "cross_fit_gain", flaky(20))  # 5%: unavailable
    many = incremental_value({0: model_files[0]}, oracle_file, data, "test_ood", n, arm="arm", binding=ok)
    assert many["status"] == "unavailable" and many["gain"]["ci"] is None
    calls["n"] = 0
    monkeypatch.setattr(iv, "cross_fit_gain", lambda *a: (None, "degenerate"))
    degenerate = incremental_value({0: model_files[0]}, oracle_file, data, "test_ood", n, arm="arm", binding=ok)
    assert degenerate["status"] == "unavailable" and degenerate["gain"]["value"] is None
    assert degenerate["gain"]["ci"] is None and "degenerate" in degenerate["reason"]


# ---- Codex review of PR #35, P2: bind role, identity and the exact bytes analysed --------------------

def lock(approved):
    """A stub lock: approves exactly the (role, arm, seed, split, sha256) tuples given (tests only)."""
    def check(path, *, role, arm, seed, split, sha256):
        if (role, arm, seed, split, sha256) not in approved:
            raise PredictionsError(f"{path}: {role} {arm} seed {seed} {split} not bound to Lock 2")
    return check


def digest(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def approvals(model_files, oracle_file):
    out = {("model", "arm", s, "test_ood", digest(p)) for s, p in model_files.items()}
    return out | {("oracle", "arm", None, "test_ood", digest(oracle_file))}


def test_binding_receives_identity_and_digest(data, files):
    model_files, oracle_file = files
    out = incremental_value(model_files, oracle_file, data, "test_ood", N, arm="arm",
                            binding=lock(approvals(model_files, oracle_file)))
    assert out["status"] in {"ok", "unavailable"}


def test_wrong_but_approved_oracle_refused(data, files, tmp_path):
    """Another oracle, approved for a different arm, is refused for this one."""
    model_files, oracle_file = files
    other = write_folder(data, tmp_path / "oracle2", model_id="oracle2", slots=None,
                         rule=lambda image, seed: -logit_rule(image, seed))
    other_file = other / predictions_name("test_ood")
    approved = approvals(model_files, oracle_file) | {("oracle", "other-arm", None, "test_ood", digest(other_file))}
    with pytest.raises(PredictionsError, match="oracle"):
        incremental_value(model_files, other_file, data, "test_ood", N, arm="arm", binding=lock(approved))


def test_duplicate_seed_file_refused(data, files):
    model_files, oracle_file = files
    dup = {0: model_files[0], 1: model_files[0]}
    with pytest.raises(PredictionsError, match="same"):
        incremental_value(dup, oracle_file, data, "test_ood", N, arm="arm", binding=ok)


def test_bytes_analysed_are_bytes_bound(data, files, monkeypatch):
    """The file is read once: the bytes the binding approved are the bytes parsed."""
    import promptshield.eval.incremental as inc
    model_files, oracle_file = files
    reads = []
    real = Path.read_bytes

    def counting(self):
        reads.append(self)
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", counting)
    inc.incremental_value(model_files, oracle_file, data, "test_ood", N, arm="arm", binding=ok)
    for p in [*model_files.values(), oracle_file]:
        assert reads.count(Path(p)) == 1
