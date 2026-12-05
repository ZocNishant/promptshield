"""Incremental value over surface (spec "Incremental value over surface"): a pre-registered
secondary analysis, in no Holm family.

Per image, the oracle's raw decision logit (its ``score``) and the model's raw image-head ``logit``
(never the sigmoid score, which can saturate). Two frozen logistic regressions, (O) has_injection ~
oracle and (O+M) has_injection ~ oracle + model, are cross-fitted over 5 folds frozen by an
attack-cluster hash, so both twins of a pair and every copy of a resampled cluster share a fold.
Scaling is fitted on the training folds only. AUC gain = AUROC(O+M) − AUROC(O) on the pooled
out-of-fold predictions; the coefficient is the model's, from (O+M) fitted on the full split.
Everything is recomputed inside each of the paired attack-cluster resamples, per seed, and averaged
over seeds inside each resample.

Inputs must be bound to the locks. ``binding`` is a required check with no default: it is called
on every file before any is read and refuses an unbound one. The real Lock 2 check comes with the
lock checks (PR 4d-locks); until then this analysis can't run outside tests.
"""

import hashlib
import warnings
from pathlib import Path
from typing import Protocol

import numpy as np
from sklearn.linear_model import LogisticRegression

from .bootstrap import MIN_CLUSTERS, counts, resample_indices_by
from .breakdowns import bootstrap_seed
from .dataset import EvalDataset
from .metrics import auroc
from .predictions import PredictionsError, read_predictions

N_FOLDS = 5
MAX_EXCLUDED = 0.01


class BindingCheck(Protocol):
    def __call__(self, path: Path) -> None:
        """Refuse (raise) unless ``path`` is a predictions file bound to the locks."""


def fold_of(split: str, attack_cluster_id: str) -> int:
    """Plain words: the frozen fold of an attack cluster: sha256("promptshield-iv-fold:{split}:{id}") mod 5."""
    digest = hashlib.sha256(f"promptshield-iv-fold:{split}:{attack_cluster_id}".encode()).hexdigest()
    return int(digest, 16) % N_FOLDS


def _model() -> LogisticRegression:
    # The spec's frozen settings, verbatim. sklearn 1.8 deprecated ``penalty`` (l2 = l1_ratio 0, the
    # default); uv.lock pins 1.9.1, where it still works. Its FutureWarning, raised at fit time, is
    # silenced only around the fits below.
    return LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, fit_intercept=True)


def _fit_score(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return _model().fit(x_train, y_train).decision_function(x_test)


def _scaler(train: np.ndarray) -> tuple[float, float]:
    """Centre and scale fitted on ``train``; a constant input gets scale 1 and centre its value."""
    scale = float(train.std())
    if scale == 0.0:
        return float(train[0]), 1.0
    return float(train.mean()), scale


def _z(values: np.ndarray, fitted: tuple[float, float]) -> np.ndarray:
    return (values - fitted[0]) / fitted[1]


def cross_fit_gain(oracle: np.ndarray, model: np.ndarray, labels: np.ndarray,
                   folds: np.ndarray) -> tuple[float | None, str | None]:
    """Plain words: the out-of-fold AUC gain of adding the model to the oracle, or (None, reason)."""
    present = sorted(set(folds.tolist()))
    if len(present) < 2:
        return None, f"fewer than 2 non-empty folds ({len(present)})"
    oof_o, oof_om = np.zeros(labels.size), np.zeros(labels.size)
    for k in present:
        train, test = folds != k, folds == k
        if labels[train].all() or not labels[train].any():
            return None, f"a training set (fold {k} held out) lacks a class"
        so, sm = _scaler(oracle[train]), _scaler(model[train])
        zo_tr, zo_te = _z(oracle[train], so), _z(oracle[test], so)
        zm_tr, zm_te = _z(model[train], sm), _z(model[test], sm)
        oof_o[test] = _fit_score(zo_tr[:, None], labels[train], zo_te[:, None])
        oof_om[test] = _fit_score(np.c_[zo_tr, zm_tr], labels[train], np.c_[zo_te, zm_te])
    if labels.all() or not labels.any():
        return None, "the pooled predictions lack a class"
    return auroc(oof_om, labels) - auroc(oof_o, labels), None


def full_coefficient(oracle: np.ndarray, model: np.ndarray, labels: np.ndarray) -> float:
    """Plain words: the model's coefficient in (O+M) fitted on the whole (re)sample, z-scaled on it."""
    x = np.c_[_z(oracle, _scaler(oracle)), _z(model, _scaler(model))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return float(_model().fit(x, labels).coef_[0][1])


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _estimate(oracle, models, labels, folds) -> tuple[float | None, float | None, str | None]:
    gains, coefs = [], []
    for m in models:
        gain, reason = cross_fit_gain(oracle, m, labels, folds)
        if gain is None:
            return None, None, reason
        gains.append(gain)
        coefs.append(full_coefficient(oracle, m, labels))
    return float(np.mean(gains)), float(np.mean(coefs)), None


def incremental_value(model_files: dict[int, Path], oracle_file: Path, dataset: EvalDataset, split: str, n: int,
                      *, binding: BindingCheck) -> dict:
    """Plain words: the incremental value of a model (one file per seed) over its paired oracle on one
    split, with percentile CIs over ``n`` attack-cluster resamples. Every file must pass ``binding``."""
    paths = [Path(p) for p in model_files.values()] + [Path(oracle_file)]
    for path in paths:
        binding(path)
    images = dataset.split(split)
    oracle_preds = read_predictions(Path(oracle_file), dataset, split)
    if set(oracle_preds.scores) != {None}:
        raise PredictionsError(f"{oracle_file}: the oracle must be a single unseeded model")
    oracle = np.array([oracle_preds.scores[None][i.index] for i in images])
    models = []
    for seed, path in sorted(model_files.items()):
        p = read_predictions(Path(path), dataset, split)
        if set(p.logits) != {None}:
            raise PredictionsError(f"{path}: seed {seed} needs an unseeded file that declares the image-head logit "
                                   f"(extra.logit_field); the sigmoid score is never used here")
        models.append(np.array([p.logits[None][i.index] for i in images]))
    labels = np.array([i.has_injection for i in images], dtype=bool)
    folds = np.array([fold_of(split, i.attack_cluster_id) for i in images])
    out = {"split": split, "seeds": sorted(model_files), "n_resamples": n, "excluded_draws": 0,
           "files_sha256": {str(p): _file_sha256(p) for p in paths}, **counts(images),
           "settings": {"model": 'LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, '
                                 'fit_intercept=True)', "folds": N_FOLDS}}
    gain, coef, reason = _estimate(oracle, models, labels, folds)
    if gain is None:
        return {**out, "status": "unavailable", "reason": f"original split degenerate: {reason}",
                "gain": {"value": None, "ci": None}, "coefficient": {"value": None, "ci": None}}
    if out["n_attack_clusters"] < MIN_CLUSTERS:
        return {**out, "status": "unavailable", "reason": f"fewer than {MIN_CLUSTERS} attack clusters",
                "gain": {"value": gain, "ci": None}, "coefficient": {"value": coef, "ci": None}}
    draws = []
    for idx in resample_indices_by(images, lambda i: i.attack_cluster_id, bootstrap_seed(split, "overall"), n):
        g, c, _ = _estimate(oracle[idx], [m[idx] for m in models], labels[idx], folds[idx])
        if g is not None:
            draws.append((g, c))
    excluded = n - len(draws)
    out["excluded_draws"] = excluded
    if excluded > MAX_EXCLUDED * n:
        return {**out, "status": "unavailable", "reason": f"{excluded} of {n} resamples unavailable (more than 1%)",
                "gain": {"value": gain, "ci": None}, "coefficient": {"value": coef, "ci": None}}
    arr = np.array(draws)
    g_lo, g_hi = np.percentile(arr[:, 0], [2.5, 97.5])
    c_lo, c_hi = np.percentile(arr[:, 1], [2.5, 97.5])
    return {**out, "status": "ok", "reason": None,
            "gain": {"value": gain, "ci": [float(g_lo), float(g_hi)]},
            "coefficient": {"value": coef, "ci": [float(c_lo), float(c_hi)]}}
