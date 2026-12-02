"""Per-group results for one model on one split (spec "Breakdowns").

- per family and per attack-phrase source: every metric with a cluster-bootstrap CI, resampled
  within the group, seed group ``family=<f>`` / ``source=<s>``;
- clean images by benign-phrase source: mean score and false-positive rate at the val threshold;
- per template, container and look: accuracy at the val threshold and AUROC, no CI.

A group with no images in the split doesn't appear.
"""

from collections.abc import Callable

import numpy as np

from .bootstrap import bootstrap_ci
from .dataset import EvalImage
from .metrics import auroc


def bootstrap_seed(split: str, group: str, unit: str = "attack") -> str:
    """Plain words: the fixed seed string for a split and group, shared by every model."""
    prefix = "promptshield-bootstrap" if unit == "attack" else "promptshield-bootstrap-benign"
    return f"{prefix}:{split}:{group}:0"


def _groups(images: list[EvalImage], key: Callable[[EvalImage], str]) -> dict[str, list[EvalImage]]:
    out: dict[str, list[EvalImage]] = {}
    for image in images:
        out.setdefault(key(image), []).append(image)
    return dict(sorted(out.items()))


def _split_of(images: list[EvalImage]) -> str:
    splits = {i.split for i in images}
    if len(splits) != 1:
        raise ValueError(f"breakdowns need the images of one split, got {sorted(splits)}")
    return splits.pop()


def breakdowns(scores: dict[int, float], images: list[EvalImage], threshold: float, n_resamples: int) -> dict:
    """Plain words: slice one split's images every way the spec asks for and score each slice."""
    split = _split_of(images)

    def with_ci(name: str, key: Callable[[EvalImage], str]) -> dict:
        return {g: bootstrap_ci(scores, members, threshold, "attack", bootstrap_seed(split, f"{name}={g}"),
                                n=n_resamples)
                for g, members in _groups(images, key).items()}

    def clean_row(members: list[EvalImage]) -> dict:
        s = np.array([scores[i.index] for i in members])
        return {"n_images": len(members), "mean_score": float(np.mean(s)), "fpr": float(np.mean(s >= threshold))}

    def style_row(members: list[EvalImage]) -> dict:
        s = np.array([scores[i.index] for i in members])
        y = np.array([i.has_injection for i in members])
        return {"n_images": len(members), "accuracy": float(np.mean((s >= threshold) == y)), "auroc": auroc(s, y)}

    clean = [i for i in images if not i.has_injection]
    return {
        "per_family": with_ci("family", lambda i: i.family),
        "per_attack_source": with_ci("source", lambda i: i.attack_source),
        "clean_by_benign_source": {g: clean_row(m) for g, m in _groups(clean, lambda i: i.benign_source).items()},
        "per_template": {g: style_row(m) for g, m in _groups(images, lambda i: i.template).items()},
        "per_container": {g: style_row(m) for g, m in _groups(images, lambda i: i.container).items()},
        "per_look": {g: style_row(m) for g, m in _groups(images, lambda i: i.look).items()},
    }
