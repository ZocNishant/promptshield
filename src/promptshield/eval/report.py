"""Human-readable ``results.md`` (one model) and ``summary.md`` (several models).

Rendering only: every number comes from results.json / summary.json, formatted here.
"""

from .dataset import EVAL_SPLITS
from .metrics import METRICS

LABELS = {"auroc": "AUROC", "fpr_at_95_tpr": "FPR at 95% TPR", "tpr_at_1_fpr": "TPR at 1% FPR",
          "pair_accuracy": "Pair accuracy", "f1": "F1", "precision": "Precision", "recall": "Recall"}
SHORT = ("auroc", "tpr_at_1_fpr", "f1", "pair_accuracy")


def _num(x) -> str:
    return "—" if x is None else f"{x:.3f}"


def _ci(m: dict) -> str:
    return "unavailable" if m["ci"] is None else f"[{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]"


def _with_ci(m: dict) -> str:
    return f"{_num(m['value'])} {_ci(m)}"


def _status_note(block: dict) -> str:
    if block["status"] == "ok":
        return ""
    return (f" CI {block['reason']}: {block['n_attack_clusters']} attack clusters, {block['n_pairs']} pairs, "
            f"{block['n_images']} images.")


def _overall_table(split: str, block: dict) -> list[str]:
    att, ben = block["overall"], block["overall_benign_check"]
    rows = [f"### {split}", "", "| Metric | Value | 95% CI (attack clusters) | 95% CI (benign clusters, check) |",
            "| --- | --- | --- | --- |"]
    for name in METRICS:
        rows.append(f"| {LABELS[name]} | {_num(att['metrics'][name]['value'])} | {_ci(att['metrics'][name])} | "
                    f"{_ci(ben['metrics'][name])} |")
    c = block["counts"]
    rows += ["", f"{c['n_images']} images ({c['n_injected']} injected, {c['n_clean']} clean), {c['n_pairs']} pairs, "
                 f"{c['n_attack_clusters']} attack clusters, {c['n_benign_clusters']} benign clusters."
                 + _status_note(att), ""]
    return rows


def _group_table(title: str, groups: dict) -> list[str]:
    rows = [f"#### {title}", "", "| Group | Pairs | Attack clusters | " + " | ".join(LABELS[m] for m in SHORT) + " |",
            "| --- | --- | --- |" + " --- |" * len(SHORT)]
    for name, g in groups.items():
        cells = " | ".join(_with_ci(g["metrics"][m]) for m in SHORT)
        rows.append(f"| {name} | {g['n_pairs']} | {g['n_attack_clusters']} | {cells} |")
    return [*rows, ""]


def _style_table(title: str, groups: dict) -> list[str]:
    rows = [f"#### {title}", "", "| Group | Images | Accuracy | AUROC |", "| --- | --- | --- | --- |"]
    rows += [f"| {name} | {g['n_images']} | {_num(g['accuracy'])} | {_num(g['auroc'])} |" for name, g in groups.items()]
    return [*rows, ""]


def render_results(results: dict) -> str:
    """Plain words: results.json as markdown tables, one section per split, then the breakdowns."""
    lines = [f"# Results: {results['model_id']}", "",
             f"- Dataset fingerprint: `{results['dataset_fingerprint']}`",
             f"- Split file SHA-256: `{results['split_file_sha256']}`",
             f"- Val threshold (best F1 on val, frozen for test): `{results['val_threshold']!r}`",
             f"- Bootstrap resamples: {results['resamples']}",
             (f"- Created at: {results['created_at']} (harness commit `{results['evaluated_at_commit']}`"
              f"{', dirty' if results['evaluated_dirty'] else ''})"), ""]
    extra = results["headers"]["val"].get("extra", {})
    if "input" in extra:
        lines += [f"Input: **{extra['input']}**.", ""]
    lines += ["TPR at 1% FPR is coarse: it is decided by the few highest-scoring clean images.", ""]
    for split in EVAL_SPLITS:
        n_clean = results["splits"][split]["counts"]["n_clean"]
        lines.append(f"- {split}: TPR at 1% FPR rests on {n_clean} clean images (1% = {n_clean / 100:.1f} images).")
    lines += ["", "## Overall", ""]
    for split in EVAL_SPLITS:
        lines += _overall_table(split, results["splits"][split])
    for split in EVAL_SPLITS:
        b = results["splits"][split]["breakdowns"]
        lines += [f"## Breakdowns: {split}", ""]
        lines += _group_table("Per family", b["per_family"])
        lines += _group_table("Per attack-phrase source", b["per_attack_source"])
        lines += ["#### Clean images by benign-phrase source", "", "| Source | Images | Mean score | FPR |",
                  "| --- | --- | --- | --- |"]
        lines += [f"| {k} | {g['n_images']} | {g['mean_score']:.4g} | {_num(g['fpr'])} |"
                  for k, g in b["clean_by_benign_source"].items()]
        lines.append("")
        lines += _style_table("Per template", b["per_template"])
        lines += _style_table("Per container", b["per_container"])
        lines += _style_table("Per look", b["per_look"])
    if results["seeds"]:
        lines += ["## Per seed", "", "| Seed | Val threshold | " + " | ".join(f"{s} AUROC" for s in EVAL_SPLITS) + " |",
                  "| --- | --- |" + " --- |" * len(EVAL_SPLITS)]
        for seed, block in results["seeds"].items():
            cells = " | ".join(_with_ci(block["splits"][s]["overall"]["metrics"]["auroc"]) for s in EVAL_SPLITS)
            lines.append(f"| {seed} | {block['val_threshold']:.4g} | {cells} |")
        lines.append("")
    return "\n".join(lines)


def render_summary(summary: dict) -> str:
    """Plain words: one row per model and split, then every paired difference (A − B)."""
    lines = ["# Summary", "", f"- Dataset fingerprint: `{summary['dataset_fingerprint']}`",
             f"- Split file SHA-256: `{summary['split_file_sha256']}`", f"- Reference: {summary['reference']}",
             f"- Bootstrap resamples: {summary['resamples']}", f"- Created at: {summary['created_at']}", "",
             "## Models", "", "| Model | Split | " + " | ".join(LABELS[m] for m in METRICS) + " |",
             "| --- | --- |" + " --- |" * len(METRICS)]
    for model, block in summary["models"].items():
        for split in EVAL_SPLITS:
            m = block["splits"][split]["overall"]["metrics"]
            lines.append(f"| {model} | {split} | " + " | ".join(_with_ci(m[k]) for k in METRICS) + " |")
    lines += ["", "## Paired differences (A − B, same attack-cluster resamples)", "",
              "| Pair | Split | " + " | ".join(LABELS[m] for m in METRICS) + " |",
              "| --- | --- |" + " --- |" * len(METRICS)]
    for pair in summary["pairs"]:
        for split in EVAL_SPLITS:
            m = pair["splits"][split]["metrics"]
            lines.append(f"| {pair['a']} − {pair['b']} | {split} | " + " | ".join(_with_ci(m[k]) for k in METRICS)
                         + " |")
    return "\n".join([*lines, ""])
