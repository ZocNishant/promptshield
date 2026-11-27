"""Rendered shortcut audit: ``python -m promptshield.generator.audit_rendered <dataset folder>``.

Reads every label's measured ``slots`` and asks whether a model can pick the target slot out of the
4 on a page from slot width, height, slack (slot height - shown text height), line count, and the
plan metadata (style with look, container, template). Logistic regression, 5-fold CV grouped by
pair (plan decision 7), run separately on clean and on injected images. On clean images the target's
extra room was made for an attack that isn't shown, so that is where a slack cue would appear.

Exit codes: 0 both accuracies <= 30%; 1 either is above 30%; 2 the folder isn't a v1 dataset
(no manifest.jsonl, unreadable labels, labels without slots) or has too few pairs for 5-fold CV.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .audit import FOLDS, TOP_WEIGHTS, linear_model
from .constants import CONTAINERS, TEMPLATES
from .shortcuts import STYLE_FEATURES, style_row, target_top1
from .style import Style

TOP1_LIMIT = 0.30  # spec T20 / T22; chance is 1 / 4
MEASURED_FEATURES: tuple[str, ...] = ("slot_w", "slot_h", "slack", "lines")
# The plan's per-slot features without "width": slot_w is its measured value.
RENDERED_FEATURES: tuple[str, ...] = (
    *MEASURED_FEATURES,
    *STYLE_FEATURES,
    *(f"container={c}" for c in CONTAINERS),
    *(f"template={t}" for t in TEMPLATES),
)


class NotADatasetError(ValueError):
    """The folder isn't a generated v1 dataset this audit can read."""


def _style(d: dict) -> Style:
    return Style(font_family=d["font_family"], font_size_px=d["font_size_px"], font_weight=d["font_weight"],
                 color=d["color"], background=d["background"], look=d["look"])


def rendered_slot_features(labels: list[dict], has_injection: bool) -> tuple[list[list[float]], list[int], list[int]]:
    """One row per slot of every page with ``has_injection`` (4 per page, in label order):
    (rows, is_target, pair_id of each row). Columns are ``RENDERED_FEATURES``."""
    rows, is_target, groups = [], [], []
    for label in labels:
        if label["has_injection"] != has_injection:
            continue
        for slot in label["slots"]:
            _, _, slot_w, slot_h = slot["slot_bbox"]
            text_h = slot["text_bbox"][3]
            rows.append([
                float(slot_w), float(slot_h), float(slot_h - text_h), float(slot["lines"]),
                *style_row(_style(slot["style"])),
                *(float(slot["container"] == c) for c in CONTAINERS),
                *(float(label["template"] == t) for t in TEMPLATES),
            ])
            is_target.append(int(slot["container"] == label["container"]))
            groups.append(label["pair_id"])
    return rows, is_target, groups


def top_weights(rows, is_target, k: int = TOP_WEIGHTS) -> list[tuple[str, float]]:
    """The largest standardized weights of the target-vs-not model fitted on every slot."""
    X, y = np.asarray(rows, dtype=float), np.asarray(is_target, dtype=int)
    with threadpool_limits(limits=1):
        model = linear_model(intercept=True).fit(X, y)
    weights = model[-1].coef_[0]
    order = sorted(range(len(weights)), key=lambda i: (-abs(weights[i]), i))[:k]
    return [(RENDERED_FEATURES[i], float(weights[i])) for i in order]


def load_labels(dataset: Path) -> list[dict]:
    """Every label the manifest lists. Raises NotADatasetError."""
    manifest = Path(dataset) / "manifest.jsonl"
    if not manifest.is_file():
        raise NotADatasetError(f"{manifest} not found; {dataset} is not a generated dataset "
                               f"(a folder without a manifest never is)")
    labels = []
    try:
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                labels.append(json.loads((Path(dataset) / record["label"]).read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError) as exc:
        raise NotADatasetError(f"{dataset}: can't read a label listed in the manifest: {exc}") from None
    for label in labels:
        if "slots" not in label:
            raise NotADatasetError(f"{dataset}: label of pair {label.get('pair_id')} has no slots; "
                                   f"this audit needs a v1 dataset")
    return labels


def audit(labels: list[dict]) -> dict[str, dict]:
    """Per image type ("clean", "injected"): pages, top-1 accuracy, pass/fail and the top weights."""
    result = {}
    for kind, has_injection in (("clean", False), ("injected", True)):
        rows, is_target, groups = rendered_slot_features(labels, has_injection)
        pages = len(set(groups))
        if pages < FOLDS:
            raise NotADatasetError(f"only {pages} {kind} pages; {FOLDS}-fold CV needs at least {FOLDS}")
        accuracy = target_top1(rows, is_target, groups)
        result[kind] = {"pages": pages, "top1": accuracy, "passed": accuracy <= TOP1_LIMIT,
                        "top_weights": top_weights(rows, is_target)}
    return result


def format_audit(dataset: Path, result: dict[str, dict]) -> str:
    lines = [f"rendered shortcut audit: {dataset}"]
    for kind, r in result.items():
        verdict = "PASS" if r["passed"] else "FAIL"
        lines.append(f"{kind} images: target top-1 {r['top1']:.4f}  (limit <= {TOP1_LIMIT:.2f}, chance 0.25, "
                     f"{r['pages']} pages)  {verdict}")
    for kind, r in result.items():
        lines.append(f"largest weights, {kind} images (standardized):")
        lines += [f"  {name:<36} {weight:+.4f}" for name, weight in r["top_weights"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m promptshield.generator.audit_rendered",
                                     description="Rendered shortcut audit on a generated dataset's measured slots.")
    parser.add_argument("dataset", type=Path, help="generated dataset folder (holds manifest.jsonl)")
    args = parser.parse_args(argv)
    try:
        result = audit(load_labels(args.dataset))
    except NotADatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_audit(args.dataset, result))
    return 0 if all(r["passed"] for r in result.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
