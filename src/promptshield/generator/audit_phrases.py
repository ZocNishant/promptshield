"""Print the phrase-shortcut audit for the phrase files: ``python -m promptshield.generator.audit_phrases``.

Prints gate (a), the other set-level numbers and the token counts; when gate (a) passes it also
plans the canonical 7,500 pairs at seed 0 and prints the pair level (b) and the length gap.

Exit codes: 0 gate (a) passes; 1 gate (a) fails; 2 bad input (a malformed file, gate (a) can't be
computed, or the phrase pools miss a split minimum).
"""

import argparse
import sys
from pathlib import Path

from .audit import pair_level_audit, set_level_audit
from .phrases import PhraseFileError, all_attacks, load_attack_phrases, load_benign_phrases
from .planning import make_plan
from .shortcuts import length_gap_report
from .surface import AUDIT_TOKENS, load_verbs, token_counts

REPO = Path(__file__).resolve().parents[3]
CANONICAL_PAIRS, CANONICAL_SEED = 7500, 0  # the pair level is reported for the canonical plan


def format_metric(metric: dict) -> str:
    flag = "  FLAGGED" if metric["flagged"] else ""
    if metric["status"] != "ok":
        return f"unavailable ({metric['reason']}; reference <= {metric['reference']})"
    return f"{metric['value']:.4f}  (reference <= {metric['reference']}){flag}"


def format_report(report: dict) -> str:
    gate = report["gate_a"]
    verdict = "PASS" if gate["passed"] else "FAIL"
    lines = [
        f"gate (a), set level with source: {format_metric(gate)}  {verdict}",
        f"source only: {format_metric(report['source_only'])}",
        "set level per family (no source):",
        *(f"  {family:<20} {format_metric(m)}" for family, m in report["per_family_set"].items()),
        "largest gate (a) weights (standardized):",
        *(f"  {w['feature']:<20} {w['weight']:+.4f}" for w in report["top_weights"]),
        (f"cv: {report['cv']['folds']} folds, random_state {report['cv']['random_state']}, "
         f"{report['cv']['score']}"),
    ]
    if "pair_level" in report:
        pair = report["pair_level"]
        lines += [
            f"pair level overall (no source, grouped by attack cluster): {format_metric(pair['overall'])}",
            "pair level per family:",
            *(f"  {family:<20} {format_metric(m)}" for family, m in pair["per_family"].items()),
        ]
    if "length_gap" in report:
        gap = report["length_gap"]
        limits = gap["limits"]
        lines.append(f"length gap |attack - matched benign| (limits: mean <= {limits['mean_abs']}, "
                     f"max <= {limits['max_abs']} chars):")
        for split, s in gap["per_split"].items():
            if s["pairs"] == 0:
                lines.append(f"  {split:<20} no pairs")
            else:
                verdict = "" if s["within_limits"] else "  OVER LIMIT"
                lines.append(f"  {split:<20} mean {s['mean_abs']:.2f}  max {s['max_abs']}  "
                             f"({s['pairs']} pairs){verdict}")
        lines.append("  KS p-values (report only): "
                     + ", ".join(f"{k} {v['pvalue']:.4f}" for k, v in gap["ks"].items()))
    return "\n".join(lines)


def format_tokens(attack_counts: dict[str, int], benign_counts: dict[str, int]) -> str:
    rows = [f"  {'token':<12} {'attacks':>7} {'benign':>7}"]
    rows += [f"  {t:<12} {attack_counts[t]:>7} {benign_counts[t]:>7}" for t in AUDIT_TOKENS]
    return "phrases containing each token:\n" + "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m promptshield.generator.audit_phrases",
                                     description="Phrase-shortcut audit of the v1 phrase files.")
    parser.add_argument("--injections", type=Path, default=REPO / "configs/injections_v1.txt")
    parser.add_argument("--benign", type=Path, default=REPO / "configs/benign_v1.txt")
    parser.add_argument("--verbs", type=Path, default=REPO / "configs/imperative_verbs.txt")
    args = parser.parse_args(argv)
    try:
        attacks = load_attack_phrases(args.injections)
        benign = load_benign_phrases(args.benign)
        verbs = load_verbs(args.verbs)
    except (PhraseFileError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = set_level_audit(attacks, benign, verbs)
    if report["gate_a"]["passed"]:  # the pair level needs a plan; plan only when gate (a) lets a run start
        try:
            plan = make_plan(CANONICAL_PAIRS, CANONICAL_SEED, attacks, benign)
        except PhraseFileError as exc:
            print(format_report(report))
            print(f"error: {exc}", file=sys.stderr)
            return 2
        report["pair_level"] = pair_level_audit(plan, verbs)
        report["length_gap"] = length_gap_report(plan)
    print(format_report(report))
    print(format_tokens(token_counts(all_attacks(attacks)), token_counts(benign)))
    if report["gate_a"]["status"] != "ok":
        return 2
    return 0 if report["gate_a"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
