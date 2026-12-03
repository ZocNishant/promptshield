"""Logistic regression on the 16 surface features (Oracle surface now, OCR surface in PR 3c).

The features are ``promptshield.generator.surface.surface_features``, reused so the definitions
can't drift from the phrase audit. C is chosen from a fixed grid by grouped 5-fold CV on train.
"""

import hashlib
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from promptshield.eval.metrics import auroc
from promptshield.generator.surface import surface_features

CS: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
N_FOLDS = 5


def features(texts: list[str], verbs: frozenset[str]) -> np.ndarray:
    """Plain words: one row of 16 surface numbers (lengths, punctuation, casing, ...) per text."""
    return np.array([surface_features(t, verbs) for t in texts], dtype=float).reshape(len(texts), -1)


def _pipeline(c: float) -> Pipeline:
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))


def _cv_auroc(x: np.ndarray, y: np.ndarray, groups: np.ndarray, c: float) -> float:
    """Plain words: mean AUROC of this C over 5 folds that never split an attack cluster."""
    folds = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=0)
    scores = []
    for train, test in folds.split(x, y, groups):
        model = _pipeline(c).fit(x[train], y[train])
        scores.append(auroc(model.decision_function(x[test]), y[test].astype(bool)))
    return float(np.mean(scores))


@dataclass
class SurfaceModel:
    pipeline: Pipeline
    C: float
    verbs: frozenset[str]
    cv_auroc: dict[float, float] = field(default_factory=dict)

    def score(self, texts: list[str]) -> np.ndarray:
        """Plain words: the model's injected-ness score per text (LR decision function, any real)."""
        return self.pipeline.decision_function(features(texts, self.verbs))

    def sha256(self) -> str:
        """Plain words: a fingerprint of the fitted numbers (scaler means and scales, weights, bias)."""
        scaler, lr = self.pipeline[0], self.pipeline[-1]
        digest = hashlib.sha256()
        for part in (scaler.mean_, scaler.scale_, lr.coef_, lr.intercept_):
            digest.update(np.ascontiguousarray(part, dtype="<f8").tobytes())
        return digest.hexdigest()


def fit_surface_lr(texts: list[str], labels: list[int], groups: list[str], verbs: frozenset[str]) -> SurfaceModel:
    """Plain words: pick C by grouped cross-validation (best mean AUROC, ties to the smaller C),
    then fit standardised features + L2 logistic regression on all the training texts."""
    x = features(texts, verbs)
    y = np.asarray(labels, dtype=int)
    g = np.asarray(groups)
    cv = {}
    best = None
    for c in CS:  # ascending, so only a strictly better mean replaces the current pick
        cv[c] = _cv_auroc(x, y, g, c)
        if best is None or cv[c] > cv[best]:
            best = c
    return SurfaceModel(pipeline=_pipeline(best).fit(x, y), C=best, verbs=verbs, cv_auroc=cv)
