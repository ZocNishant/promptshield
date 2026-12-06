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


STEP4_LABELS = {"auroc": "AUROC", "fpr_at_95_tpr": "FPR at 95% TPR", "tpr_at_1_fpr": "TPR at 1% FPR",
                "pair_accuracy": "Pair accuracy (ties ½)", "pair_accuracy_ties_wrong": "Pair accuracy (ties wrong)",
                "tied_pairs": "Tied pairs", "tpr": "TPR at t", "clean_fpr": "Clean FPR at t",
                "precision": "Precision at t", "f1": "F1 at t"}


def _mm(m: dict) -> str:
    lo, hi = m.get("min_max") or [None, None]
    return "—" if lo is None else f"{lo:.3f}–{hi:.3f}"


def _point(p: dict) -> str:
    if p["mode"] == "predict_none":
        return "predict none (no finite threshold meets the rule)"
    return f"t = {p['threshold']:.6g} (val clean FPR {p['achieved_val_clean_fpr']:.3f})"


def render_step4_results(r: dict) -> str:
    """Plain words: results.md for a Step 4-mode results.json."""
    lines = [f"# {r['model_id']} — Step 4 results", "",
             f"Threshold rule `{r['threshold_rule']}` ({r['kind']}); headline: {_point(r['headline_point'])}."]
    if r["post_hoc_note"]:
        lines += ["", f"**{r['post_hoc_note']}.**"]
    for seed, p in r["seed_points"].items():
        lines.append(f"- seed {seed}: {_point(p)}")
    lines += ["", (f"Bootstrap: {r['resamples']} attack-cluster resamples; CIs are unadjusted 95% percentile "
                   "intervals. The primary statistic is the mean of per-seed AUROCs."), ""]
    for split, block in r["splits"].items():
        ens = block.get("ensemble")
        head = "| Metric | Per-seed mean [95% CI] | Min–max |" + (" Ensemble [95% CI] |" if ens else "")
        lines += [f"## {split}", "", head, "| --- | --- | --- |" + (" --- |" if ens else "")]
        for name, label in STEP4_LABELS.items():  # F1 last
            m = block["per_seed_mean"]["metrics"][name]
            row = f"| {label} | {_with_ci(m)} | {_mm(m)} |"
            if ens:
                row += f" {_with_ci(ens['metrics'][name])} |"
            lines.append(row)
        fa = block["clean_false_alarms"]
        lines += ["", f"Clean false alarms at t: {_with_ci(fa['overall'])} (benign clusters); by benign source: "
                      + ", ".join(f"{g} {_with_ci(v)}" for g, v in fa["by_benign_source"].items()) + "."]
        if "slot_selection" in block:
            s = block["slot_selection"]
            lines.append(f"Slot selection: injected {_with_ci(s['injected']['accuracy'])} vs reference "
                         f"{s['injected']['reference']:.3f}; clean {_with_ci(s['clean']['accuracy'])}"
                         + (" — **shortcut flag**" if s["clean"]["shortcut_flag"] else "") + ".")
        if "surface_tracking" in block:
            t = block["surface_tracking"]
            lines.append("Spearman vs oracle (all families): " + ", ".join(
                f"{g} {_with_ci(v)}" for g, v in t["all"].items()) + ".")
            for fam, groups in t["per_family"].items():
                lines.append(f"- {fam}: " + ", ".join(f"{g} {_with_ci(v)}" for g, v in groups.items()))
        lines.append("")
    if "half_width" in r:
        h = r["half_width"]
        lines.append("Interval half-width H: " + ", ".join(
            f"{s} {h[s]['H'] if isinstance(h[s]['H'], str) else format(h[s]['H'], '.3f')}" for s in EVAL_SPLITS)
            + (f"; v1.1 decision: unavailable ({h['decision_reason']})." if h["decision_reason"]
               else f"; v1.1 triggered (H_test_ood > {h['threshold']}): {h['v1_1_triggered']}."))
    return "\n".join(lines).rstrip() + "\n"


def _diff(r: dict) -> str:
    if r["status"] != "ok":
        return f"unavailable ({r['reason']})"
    flag = " — zero bootstrap spread" if r["zero_bootstrap_spread"] else ""
    return f"{r['d_hat']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}], p = {r['p']:.4f}{flag}"


def render_step4_summary(s: dict) -> str:
    """Plain words: summary.md for a Step 4-mode compare."""
    lines = ["# Step 4 comparison", "", (f"Threshold rule `{s['threshold_rule']}`. Differences are A − B of the "
             "per-seed-mean AUROC on matched seeds; CIs are unadjusted 95% percentile intervals; p is the "
             "approximate centred bootstrap p."), "", "## Models (test_ood AUROC)", "",
             "| Model | Kind | Seeds | Per-seed mean [95% CI] | Ensemble [95% CI] |", "| --- | --- | --- | --- | --- |"]
    for name, m in s["models"].items():
        t = m["splits"]["test_ood"]
        ens = _with_ci(t["ensemble"]["metrics"]["auroc"]) if "ensemble" in t else "—"
        label = f"{name} ({m['post_hoc_note']})" if m.get("post_hoc_note") else name
        lines.append(f"| {label} | {m['kind']} | {', '.join(map(str, m['seeds'])) or '—'} | "
                     f"{_with_ci(t['per_seed_mean']['metrics']['auroc'])} | {ens} |")
    for fam_name, fam in s["families"].items():
        lines += ["", f"## Family {fam_name} ({fam['status']})", ""]
        if fam["reason"]:
            lines += [f"**{fam['status']}:** {fam['reason']}.", ""]
        lines += ["| A | B | Split | Seeds | A − B [95% CI], p | Holm p | Beats |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for row in fam["comparisons"]:
            for split, r in row["splits"].items():
                holm_p = row["holm_p"] if split == "test_ood" else None
                winner = (row.get("beats") or "—") if split == "test_ood" else "—"  # the claim is test_ood only
                lines.append(f"| {row['a']} | {row['b']} | {split} | {', '.join(map(str, r.get('seeds_used', [])))} | "
                             f"{_diff(r)} | {_num(holm_p)} | {winner} |")
    if s["pairs"]:
        lines += ["", "## Descriptive pairs (in no Holm family)", "", "| A | B | Split | A − B [95% CI], p |",
                  "| --- | --- | --- | --- |"]
        for row in s["pairs"]:
            for split, r in row["splits"].items():
                lines.append(f"| {row['a']} | {row['b']} | {split} | {_diff(r)} |")
    return "\n".join(lines) + "\n"
