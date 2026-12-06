"""Step 4 results for one model (``evaluate --threshold-rule val_clean_fpr<=0.05``).

Every number is computed from the predictions files and the verified threshold records:

- **per_seed_mean:** every metric per seed (each seed at its own frozen point), averaged over seeds
  on the split and inside each attack-cluster resample (the primary statistic is its AUROC), with
  per-seed values and min–max;
- **ensemble:** the same metrics on seed-mean scores at the ensemble's own point (arms and seeded
  files only);
- clean false alarms (benign-cluster CI, overall and by benign source), per-family and
  per-attack-source breakdowns, slot selection and its baselines (if the files carry slot logits),
  the Spearman surface diagnostic (if an oracle is given and the files carry logits), and the
  interval half-width trigger (seeded models).

The legacy best-F1 path (``evaluate.compute_results``) is separate and unchanged.
"""

from .arm import STEP3_POSTHOC, Model
from .breakdowns import _groups, bootstrap_seed
from .dataset import EVAL_SPLITS, EvalDataset
from .slots import majority_container, shared_cell_images, slot_selection, trivial_baselines
from .stats import clean_fpr_ci, half_width_trigger, seed_mean_ci
from .surface_tracking import surface_tracking_by_family
from .threshold_rule import RULE
from .val_threshold import mean_over_seeds

POST_HOC_NOTE = "threshold rule chosen post hoc for baselines"


def _points(model: Model) -> dict:
    return dict(model.seed_points) if model.seeds else {None: model.headline_point}


def _seeded(scores: dict, model: Model) -> dict:
    return {s: scores[s] for s in model.seeds} if model.seeds else {None: scores[None]}


def _split_block(dataset: EvalDataset, model: Model, split: str, n: int, oracle: Model | None) -> dict:
    images = dataset.split(split)
    points = _points(model)
    scores = _seeded(model.scores[split], model)
    block = {"per_seed_mean": seed_mean_ci(scores, images, points, bootstrap_seed(split, "overall"), n)}
    if model.seeds:
        block["ensemble"] = seed_mean_ci({None: mean_over_seeds(model.scores[split])}, images,
                                         {None: model.headline_point}, bootstrap_seed(split, "overall"), n)
    clean_seed = bootstrap_seed(split, "overall", "benign")
    block["clean_false_alarms"] = {
        "overall": clean_fpr_ci(scores, images, points, clean_seed, n),
        "by_benign_source": {g: clean_fpr_ci(scores, members, points, bootstrap_seed(split, f"benign_source={g}",
                                                                                     "benign"), n)
                             for g, members in _groups(images, lambda i: i.benign_source).items()}}
    block["breakdowns"] = {
        name: {g: seed_mean_ci(scores, members, points, bootstrap_seed(split, f"{tag}={g}"), n)
               for g, members in _groups(images, key).items()}
        for name, tag, key in (("per_family", "family", lambda i: i.family),
                               ("per_attack_source", "source", lambda i: i.attack_source))}
    if model.slot_logits:
        block["slot_selection"] = {
            **slot_selection(_seeded(model.slot_logits[split], model), images,
                             majority_container(dataset.split("val")), bootstrap_seed(split, "slots"), n),
            "shared_cell_images": shared_cell_images(images)}
    if oracle is not None and model.logits:
        block["surface_tracking"] = surface_tracking_by_family(_seeded(model.logits[split], model),
                                                               oracle.scores[split][None], images,
                                                               bootstrap_seed(split, "surface"), n)
    return block


def compute_step4_results(dataset: EvalDataset, model: Model, n: int, oracle: Model | None) -> dict:
    """Plain words: every number in a Step 4 results.json; nothing depends on the time or machine."""
    post_hoc = model.source == STEP3_POSTHOC  # the label follows the source, never a caller's flag
    out = {"threshold_rule": RULE, "post_hoc_note": POST_HOC_NOTE if post_hoc else None, "model_id": model.name,
           "kind": model.kind, "seeds_used": list(model.seeds), "resamples": n,
           "headline_point": model.headline_point, "seed_points": {str(s): p for s, p in model.seed_points.items()},
           "records_sha256": model.record_sha256, "predictions_sha256": model.predictions_sha256,
           "oracle": oracle.name if oracle else None,
           "splits": {split: _split_block(dataset, model, split, n, oracle) for split in EVAL_SPLITS}}
    if model.slot_logits:
        out["slot_baselines"] = {split: trivial_baselines(dataset.split("val"), dataset.split(split))
                                 for split in EVAL_SPLITS}
    if model.seeds:
        out["half_width"] = half_width_trigger({s: {split: model.scores[split][s] for split in EVAL_SPLITS}
                                                for s in model.seeds}, dataset, n)
    return out
