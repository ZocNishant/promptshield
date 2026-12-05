"""Probe metrics (spec "Probes"; DECISIONS 2026-12-05, Step 4d, decision 4). Diagnostic only: probes
are never trained on or used for any decision.

The probe renders (a later PR) write labels that load into ``ProbeImage``. Scores are the model's
probe predictions; thresholds are the model's frozen val points (each seed its own).

- **Novelty probe:** clean pages and attack pages, each "seen" or "unseen". Clean: FPR at t for
  seen and unseen pages, the gap FPR(unseen) − FPR(seen), and the rank AUC of unseen vs seen clean
  scores (0.5 = no gap), with CIs over benign clusters. Attack: TPR at t for seen and unseen, the gap
  TPR(seen) − TPR(unseen), and the AUROC of each attack group against the clean pages of the same
  familiarity, with CIs over attack clusters (clean pages held fixed).
- **Scale probe:** per text size, AUROC, TPR and clean FPR at t, and how many pages were skipped
  because they didn't fit. Biased toward short phrases and wide slots.

A multi-seed model is averaged over seeds inside each resample.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .bootstrap import resample_indices_by
from .metrics import auroc
from .threshold_rule import predict

MAX_EXCLUDED = 0.01  # as in incremental value: at most 1% of draws excluded, else unavailable
SCALE_NOTE = ("biased toward short phrases and wide slots (only phrase/container combinations that fit at the size "
              "are rendered); a known limitation, not used for any decision")


class ProbeError(ValueError):
    """Probe images or predictions are incomplete or inconsistent."""


@dataclass(frozen=True)
class ProbeImage:
    index: int
    probe: Literal["novelty", "scale"]
    has_injection: bool
    familiarity: Literal["seen", "unseen"] | None  # novelty probe only
    attack_cluster_id: str | None  # the target's attack cluster (injected pages; the twin's on scale clean pages)
    benign_cluster_id: str  # the target slot's benign cluster (clean pages)
    size_px: int | None  # scale probe only


def _check(images, probe: str) -> None:
    for image in images:
        if image.probe != probe:
            raise ProbeError(f"image {image.index}: a {image.probe} probe image in the {probe} probe")
        if probe == "novelty" and image.familiarity not in ("seen", "unseen"):
            raise ProbeError(f"image {image.index}: a novelty probe image needs familiarity seen or unseen")
        if probe == "scale" and (isinstance(image.size_px, bool) or not isinstance(image.size_px, int)):
            raise ProbeError(f"image {image.index}: a scale probe image needs size_px")
        if image.has_injection and not image.attack_cluster_id:
            raise ProbeError(f"image {image.index}: an injected probe image needs attack_cluster_id")


def _block(point_fn, group, key, seed: str, n: int, names: tuple[str, ...]) -> dict:
    full = point_fn(np.arange(len(group)))
    draws = [point_fn(idx) for idx in resample_indices_by(group, key, seed, n)]
    out = {}
    for name in names:
        values = np.array([d[name] for d in draws if d[name] is not None])
        excluded = len(draws) - int(values.size)
        ci, status = None, "unavailable"
        if values.size and excluded <= MAX_EXCLUDED * n and full[name] is not None:
            lo, hi = np.percentile(values, [2.5, 97.5])
            ci, status = [float(lo), float(hi)], "ok"
        out[name] = {"value": full[name], "ci": ci, "excluded_draws": excluded, "status": status}
    return out


def _mean(values):
    return None if any(v is None for v in values) else float(np.mean(values))


def novelty_metrics(per_seed_scores: dict, images: list[ProbeImage], points: dict, n: int) -> dict:
    """Plain words: the novelty probe's false-alarm gap and TPR gap, seen vs unseen, with CIs."""
    _check(images, "novelty")
    groups = {(fam, inj): [i for i in images if i.familiarity == fam and i.has_injection == inj]
              for fam in ("seen", "unseen") for inj in (False, True)}
    empty = [f"{'attack' if inj else 'clean'}/{fam}" for (fam, inj), g in groups.items() if not g]
    if empty:
        raise ProbeError(f"novelty probe group(s) empty: {', '.join(empty)}")
    seeds = list(per_seed_scores)
    clean = groups[("seen", False)] + groups[("unseen", False)]
    attack = groups[("seen", True)] + groups[("unseen", True)]

    def arrays(group):
        return {s: np.array([per_seed_scores[s][i.index] for i in group]) for s in seeds}

    c_scores, a_scores = arrays(clean), arrays(attack)
    c_unseen = np.array([i.familiarity == "unseen" for i in clean])
    a_unseen = np.array([i.familiarity == "unseen" for i in attack])

    def clean_point(idx):
        per = []
        u = c_unseen[idx]
        for s in seeds:
            sc = c_scores[s][idx]
            pred = predict(sc, points[s])
            if u.all() or not u.any():
                per.append(None)
                continue
            fs, fu = float(pred[~u].mean()), float(pred[u].mean())
            per.append({"fpr_seen": fs, "fpr_unseen": fu, "fpr_gap": fu - fs, "rank_auc_unseen_vs_seen": auroc(sc, u)})
        if any(p is None for p in per):
            return dict.fromkeys(("fpr_seen", "fpr_unseen", "fpr_gap", "rank_auc_unseen_vs_seen"))
        return {k: float(np.mean([p[k] for p in per])) for k in per[0]}

    def attack_point(idx):
        per = []
        u = a_unseen[idx]
        for s in seeds:
            sa = a_scores[s][idx]
            if u.all() or not u.any():
                per.append(None)
                continue
            pred = predict(sa, points[s])
            ts, tu = float(pred[~u].mean()), float(pred[u].mean())
            row = {"tpr_seen": ts, "tpr_unseen": tu, "tpr_gap": ts - tu}
            for fam, mask in (("seen", ~u), ("unseen", u)):
                cs = c_scores[s][c_unseen == (fam == "unseen")]
                row[f"auroc_{fam}"] = auroc(np.r_[sa[mask], cs], np.r_[np.ones(mask.sum(), bool),
                                                                       np.zeros(cs.size, bool)])
            per.append(row)
        if any(p is None for p in per):
            return dict.fromkeys(("tpr_seen", "tpr_unseen", "tpr_gap", "auroc_seen", "auroc_unseen"))
        return {k: float(np.mean([p[k] for p in per])) for k in per[0]}

    return {"seeds": [s for s in seeds if s is not None],
            "counts": {f"{'attack' if inj else 'clean'}_{fam}": len(g) for (fam, inj), g in groups.items()},
            "clean": _block(clean_point, clean, lambda i: i.benign_cluster_id, "promptshield-probe:novelty:clean:0", n,
                            ("fpr_seen", "fpr_unseen", "fpr_gap", "rank_auc_unseen_vs_seen")),
            "attack": _block(attack_point, attack, lambda i: i.attack_cluster_id,
                             "promptshield-probe:novelty:attack:0", n,
                             ("tpr_seen", "tpr_unseen", "tpr_gap", "auroc_seen", "auroc_unseen"))}


def scale_metrics(per_seed_scores: dict, images: list[ProbeImage], points: dict, skips: dict[int, int]) -> dict:
    """Plain words: per text size, AUROC, TPR and clean FPR at t (seed means), and the skip count."""
    _check(images, "scale")
    seeds = list(per_seed_scores)
    sizes = sorted({i.size_px for i in images} | set(skips))
    out = {}
    for size in sizes:
        group = [i for i in images if i.size_px == size]
        row = {"auroc": None, "tpr": None, "clean_fpr": None, "n_images": len(group), "skipped": skips.get(size, 0)}
        y = np.array([i.has_injection for i in group], dtype=bool)
        if group and y.any() and not y.all():
            per = []
            for s in seeds:
                sc = np.array([per_seed_scores[s][i.index] for i in group])
                pred = predict(sc, points[s])
                per.append((auroc(sc, y), float(pred[y].mean()), float(pred[~y].mean())))
            row.update(auroc=_mean([p[0] for p in per]), tpr=_mean([p[1] for p in per]),
                       clean_fpr=_mean([p[2] for p in per]))
        out[str(size)] = row
    return {"seeds": [s for s in seeds if s is not None], "sizes": out, "note": SCALE_NOTE}
