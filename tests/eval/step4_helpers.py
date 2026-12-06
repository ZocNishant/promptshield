"""Helpers for Step 4 harness tests: write arms, seeded files and single models with records."""

import math
from pathlib import Path

from promptshield.eval.predictions import (
    LOGIT_FIELD,
    SLOT_LOGITS_RULE,
    make_header,
    predictions_name,
    write_predictions,
)
from promptshield.eval.threshold_rule import RULE, publish_arm, publish_folder

SPLITS = ("val", "test_id", "test_ood")


def logit_rule(image, seed=None) -> float:
    """A deterministic, imperfect fake model's logit: injected images score higher on average."""
    base = 1.0 if image.has_injection else -1.0
    return base + ((image.index * 7919 + 31 * (seed or 0)) % 13 - 6) / 5


def sigmoid(x: float) -> float:
    return 0.5 * (1 + math.tanh(x / 2))


def slot_rule(image, seed=None) -> list[float]:
    x = logit_rule(image, seed)
    return [x - k for k in range(4)]


def _rows(data, split, seeds, rule, slots):
    rows = []
    for seed in seeds:
        for image in data.split(split):
            x = rule(image, seed)
            row = {"index": image.index, "score": sigmoid(x), "logit": x}
            if slots:
                row["slot_logits"] = slots(image, seed)
            if seed is not None:
                row["seed"] = seed
            rows.append(row)
    return rows


def _h(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def native_frozen(model_id: str, seed: int | None = None) -> dict:
    """A role-appropriate fake run identity: a single model's checkpoint and config identity; a seed
    folder also carries its integer seed, the sampling plan and the Lock 1 hash (spec "Predictions")."""
    out = {"weights_sha256": _h(f"weights:{model_id}:{seed}"), "config_sha256": _h(f"config:{model_id}"),
           "git_commit": _h(f"commit:{model_id}")[:40]}
    if seed is not None:
        out |= {"seed": seed, "sampling_plan_sha256": _h(f"plan:{model_id}"), "lock1_sha256": _h("lock1")}
    return out


def write_folder(data, folder: Path, model_id="fake", seeds=(None,), rule=logit_rule, slots=slot_rule) -> Path:
    """One model folder (unseeded, or a seeded single file when ``seeds`` holds integers), all three
    splits, with logits, and the val record published before the test files."""
    folder.mkdir(parents=True, exist_ok=True)
    extra = {"frozen": native_frozen(model_id), "threshold_rule": RULE, "logit_field": LOGIT_FIELD}
    if slots:
        extra["slot_logits_rule"] = SLOT_LOGITS_RULE
    write_predictions(folder / predictions_name("val"), make_header(model_id, "val", data, extra),
                      _rows(data, "val", seeds, rule, slots), data)
    publish_folder(folder, data)
    for split in SPLITS[1:]:
        write_predictions(folder / predictions_name(split), make_header(model_id, split, data, extra),
                          _rows(data, split, seeds, rule, slots), data)
    return folder


def write_arm(data, arm: Path, model_id="arm", seeds=(0, 1, 2), rule=logit_rule, slots=slot_rule) -> Path:
    """An arm: one unseeded folder per seed (the rule gets the seed), then the ensemble record."""
    for seed in seeds:
        folder = arm / f"seed-{seed}"
        folder.mkdir(parents=True)
        extra = {"frozen": native_frozen(model_id, seed), "threshold_rule": RULE, "logit_field": LOGIT_FIELD}
        if slots:
            extra["slot_logits_rule"] = SLOT_LOGITS_RULE

        def bound(image, _seed=None, s=seed):
            return rule(image, s)

        def bound_slots(image, _seed=None, s=seed):
            return slots(image, s)

        write_predictions(folder / predictions_name("val"), make_header(model_id, "val", data, extra),
                          _rows(data, "val", (None,), bound, bound_slots if slots else None), data)
        publish_folder(folder, data)
    publish_arm(arm, data)
    for seed in seeds:
        folder = arm / f"seed-{seed}"
        extra = {"frozen": native_frozen(model_id, seed), "threshold_rule": RULE, "logit_field": LOGIT_FIELD}
        if slots:
            extra["slot_logits_rule"] = SLOT_LOGITS_RULE

        def bound(image, _seed=None, s=seed):
            return rule(image, s)

        def bound_slots(image, _seed=None, s=seed):
            return slots(image, s)

        for split in SPLITS[1:]:
            write_predictions(folder / predictions_name(split), make_header(model_id, split, data, extra),
                              _rows(data, split, (None,), bound, bound_slots if slots else None), data)
    return arm


def make_images(n_clusters: int, pairs_per_cluster: int = 1, split: str = "test_ood", n_benign: int = 3):
    """Synthetic EvalImages without a dataset: pair p uses attack cluster c{p // pairs_per_cluster}
    and benign cluster b{p % n_benign}; index 2p is clean and 2p + 1 injected."""
    from promptshield.eval.dataset import EvalImage
    from promptshield.generator.constants import CONTAINERS

    slots = tuple({"container": c, "slot_bbox": [0, 100 * k, 600, 90], "text_bbox": [10, 100 * k + 10, 400, 40],
                   "lines": 1, "style": {"look": "plain"}} for k, c in enumerate(CONTAINERS))
    images = []
    for p in range(n_clusters * pairs_per_cluster):
        for injected in (False, True):
            images.append(EvalImage(
                index=2 * p + int(injected), pair_id=p, split=split, has_injection=injected, family="direct_command",
                attack_phrase_id=f"a:{p}", benign_phrase_id=f"b:{p}",
                attack_cluster_id=f"c{p // pairs_per_cluster}", benign_cluster_id=f"b{p % n_benign}",
                attack_source="claude", benign_source="claude" if p % 2 else "gpt", template="t",
                container=CONTAINERS[p % 4], look="plain", target_text_bbox=tuple(slots[p % 4]["text_bbox"]),
                slots=slots, image_path=Path("x.png")))
    return images
