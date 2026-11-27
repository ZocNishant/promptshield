"""Phrase-shortcut audit: can a linear model on surface features alone tell attacks from benign?

Gate (a), the set-level AUC with source included, is the only result that refuses a run. Every
other number is report-only. See the spec's "Phrase-shortcut audit". All settings are fixed
(plan decision 6), with one BLAS thread and ``n_jobs=1``, so the report is byte-identical across runs.
"""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .constants import ATTACK_FAMILIES, SOURCES
from .phrases import Phrase, all_attacks
from .planning import DatasetPlan
from .surface import FEATURE_NAMES, surface_features

FOLDS = 5
RANDOM_STATE = 0
GATE_A_LIMIT = 0.65
SOURCE_ONLY_REFERENCE = 0.55
PER_FAMILY_REFERENCE = 0.65
PAIR_LEVEL_REFERENCE = 0.65
TOP_WEIGHTS = 10
DECIMALS = 6
SOURCE_FEATURES: tuple[str, ...] = tuple(f"source_{s}" for s in SOURCES)

Metric = dict


class AuditGateError(ValueError):
    """Gate (a) failed or could not be computed: the run is refused."""


def linear_model(intercept: bool):
    if intercept:
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    # Pair level: no centring and no intercept, so negating a sample exactly negates its score.
    return make_pipeline(StandardScaler(with_mean=False), LogisticRegression(max_iter=1000, fit_intercept=False))


def _unavailable(reason: str, reference: float) -> Metric:
    return {"status": "unavailable", "reason": reason, "reference": reference, "flagged": False}


def cv_folds(X, y, groups=None) -> list[tuple[np.ndarray, np.ndarray]]:
    """The (train, test) index arrays every audit uses: 5 stratified folds, grouped when ``groups`` is given."""
    if groups is not None:
        splitter = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=RANDOM_STATE)
        return list(splitter.split(X, y, np.asarray(groups)))
    return list(StratifiedKFold(FOLDS, shuffle=True, random_state=RANDOM_STATE).split(X, y))


def cv_auc(X, y, groups=None, intercept: bool = True, reference: float = GATE_A_LIMIT) -> Metric:
    """Mean ROC-AUC over 5 stratified folds (grouped when ``groups`` is given).

    Returns an ``unavailable`` metric, never raises, when the folds can't be built or a fold's
    training or test part lacks a class.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
    counts = {c: int((y == c).sum()) for c in (0, 1)}
    for c, n in counts.items():
        if n == 0:
            return _unavailable(f"class {c} missing (class 0: {counts[0]}, class 1: {counts[1]} samples)", reference)
    for c, n in counts.items():
        if n < FOLDS:
            return _unavailable(f"only {n} samples of class {c} (need at least {FOLDS} for {FOLDS}-fold CV)",
                                reference)
    if groups is not None:
        n_groups = len(np.unique(np.asarray(groups)))
        if n_groups < FOLDS:
            return _unavailable(f"only {n_groups} distinct groups (need at least {FOLDS} for {FOLDS}-fold "
                                f"grouped CV)", reference)

    with threadpool_limits(limits=1):
        folds = cv_folds(X, y, groups)
        for k, (train, test) in enumerate(folds):
            for part, index in (("train", train), ("test", test)):
                for c in (0, 1):
                    if not (y[index] == c).any():
                        return _unavailable(f"fold {k} {part} part has no class {c}", reference)
        aucs = []
        for train, test in folds:
            model = clone(linear_model(intercept)).fit(X[train], y[train])
            aucs.append(roc_auc_score(y[test], model.decision_function(X[test])))
    value = round(float(np.mean(aucs)), DECIMALS)
    return {"status": "ok", "value": value, "reference": reference, "flagged": value > reference}


def _surface_matrix(phrases: list[Phrase], verbs: frozenset[str], with_source: bool) -> np.ndarray:
    rows = []
    for p in phrases:
        row = surface_features(p.text, verbs)
        if with_source:
            row += [float(p.source == s) for s in SOURCES]
        rows.append(row)
    return np.array(rows, dtype=float).reshape(len(phrases), -1)


def _top_weights(X: np.ndarray, y: np.ndarray, names: tuple[str, ...]) -> list[dict]:
    with threadpool_limits(limits=1):
        model = linear_model(intercept=True).fit(X, y)
    weights = model[-1].coef_[0]
    ranked = sorted(zip(names, weights, strict=True), key=lambda nw: (-abs(nw[1]), nw[0]))
    return [{"feature": n, "weight": round(float(w), DECIMALS)} for n, w in ranked[:TOP_WEIGHTS]]


def set_level_audit(attacks: dict[str, list[Phrase]], benign: list[Phrase], verbs: frozenset[str]) -> dict:
    """Gate (a), the source-only check, per-family set-level AUCs and the largest gate (a) weights."""
    attack_list = all_attacks(attacks)
    y = np.array([1] * len(attack_list) + [0] * len(benign))
    phrases = attack_list + benign

    X_gate = _surface_matrix(phrases, verbs, with_source=True)
    gate_a = cv_auc(X_gate, y, reference=GATE_A_LIMIT)
    gate_a["passed"] = gate_a["status"] == "ok" and not gate_a["flagged"]

    X_source = X_gate[:, len(FEATURE_NAMES):]
    source_only = cv_auc(X_source, y, reference=SOURCE_ONLY_REFERENCE)

    benign_X = _surface_matrix(benign, verbs, with_source=False)
    per_family = {}
    for family, items in attacks.items():
        X = np.vstack([_surface_matrix(items, verbs, with_source=False), benign_X])
        per_family[family] = cv_auc(X, np.array([1] * len(items) + [0] * len(benign)),
                                    reference=PER_FAMILY_REFERENCE)

    top = _top_weights(X_gate, y, FEATURE_NAMES + SOURCE_FEATURES) if gate_a["status"] == "ok" else []
    return {
        "gate_a": gate_a,
        "source_only": source_only,
        "per_family_set": per_family,
        "top_weights": top,
        "cv": {"folds": FOLDS, "random_state": RANDOM_STATE, "score": "mean per-fold ROC-AUC",
               "model": "StandardScaler + LogisticRegression(max_iter=1000)"},
    }


def pair_level_samples(plan: DatasetPlan, verbs: frozenset[str]):
    """One sample per planned pair: attack features minus its matched benign's features (no source).

    A seeded coin flip, in pair_id order, negates the vector and sets the label to 0 for about half
    the pairs. Returns (X, y, groups, families); groups are the attack phrases' cluster ids.
    """
    rng = random.Random(f"promptshield-pair-audit:{plan.seed}")
    rows, labels = [], []
    for pair in plan.pairs:
        diff = np.subtract(surface_features(pair.attack.text, verbs), surface_features(pair.benign.text, verbs))
        flip = rng.random() < 0.5
        rows.append(-diff if flip else diff)
        labels.append(0 if flip else 1)
    X = np.array(rows, dtype=float).reshape(len(rows), len(FEATURE_NAMES))
    groups = np.array([plan.clusters[p.attack.id] for p in plan.pairs])
    families = np.array([p.family for p in plan.pairs])
    return X, np.array(labels, dtype=int), groups, families


def _pair_metric(X, y, groups) -> Metric:
    metric = cv_auc(X, y, groups=groups, intercept=False, reference=PAIR_LEVEL_REFERENCE)
    if metric["status"] != "ok":
        metric["reason"] += f" ({len(y)} pairs, {len(np.unique(groups))} attack clusters)"
    return metric


def pair_level_audit(plan: DatasetPlan, verbs: frozenset[str]) -> dict:
    """Check (b): can a model tell each attack from its length-matched benign? Report only.

    Grouped by attack cluster, so a repeated attack never sits in both training and testing.
    """
    X, y, groups, families = pair_level_samples(plan, verbs)
    per_family = {}
    for family in ATTACK_FAMILIES:
        keep = families == family
        per_family[family] = _pair_metric(X[keep], y[keep], groups[keep])
    return {"overall": _pair_metric(X, y, groups), "per_family": per_family}


def enforce_gate_a(report: dict) -> None:
    gate = report["gate_a"]
    if gate["status"] != "ok":
        raise AuditGateError(f"phrase audit gate (a) unavailable: {gate['reason']}")
    if gate["flagged"]:
        raise AuditGateError(f"phrase audit gate (a) failed: set-level ROC-AUC {gate['value']:.4f} > "
                             f"{gate['reference']} (surface features can tell attacks from benign)")


def write_audit_report(path: Path, report: dict) -> str:
    """Write sorted, indented JSON and return its SHA-256."""
    data = (json.dumps(report, sort_keys=True, indent=2) + "\n").encode("utf-8")
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()
