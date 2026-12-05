"""The pre-render audit of v1-aux (plan Task 9; spec "OOD guard", "Surface audit on aux", "Drafting sources").

    uv run python -m promptshield.v1aux.audit

The pool is v1 train + the approved aux phrases, each phrase weighted equally: that is the planner's
balanced-exposure target (plan decision 10); 4c re-runs these checks with the real planned exposures.
Exit 0 when every gate passes (the report is written), 1 when a gate fails (printed, not written),
2 when the inputs are refused.
"""

import hashlib
import json
import sys
from pathlib import Path

from promptshield.eval import cli
from promptshield.eval.publish import publish_no_clobber
from promptshield.generator.audit import SOURCE_ONLY_REFERENCE, set_level_audit
from promptshield.generator.clusters import JACCARD_MIN
from promptshield.generator.phrases import Phrase, PhraseFileError, check_source_mix
from promptshield.generator.surface import check_token_rule, load_verbs, token_counts

from . import constants as C
from .approvals import load_aux, read_approvals
from .cuts import (
    cut_population,
    example_phrases,
    first_five_match,
    max_jaccard,
    ood_distribution,
    ood_reference,
    v1_phrases,
)
from .drafts import Draft
from .flags import heldout_form
from .population import read_population

FAMILY_FLAG_MARGIN = 0.05
V1_AUDIT_REPORT = "data/generated/v1/audit_report.json"
INPUT_FILES = (C.INJECTIONS_FILE, C.BENIGN_FILE, C.APPROVALS_FILE, C.POPULATION_FILE, C.REQUESTS_FILE,
               "configs/splits/v1.json", "configs/baselines/keyword_rules_v1.json", "configs/imperative_verbs.txt",
               C.PROMPT_FILE, C.DRAFTING_FILE)


def _flat(groups: dict[str, list[Phrase]]) -> list[Phrase]:
    return [p for items in groups.values() for p in items]


def pool_source_shares(attacks: list[Phrase], benign: list[Phrase]) -> dict:
    def shares(items):
        return {s: sum(p.source == s for p in items) / len(items) for s in ("claude", "gpt", "human")}
    a, b = shares(attacks), shares(benign)
    return {"attack": a, "benign": b, "max_gap_pp": max(abs(a[s] - b[s]) for s in a) * 100}


def family_flags(aux: dict, v1: dict) -> dict:
    out = {}
    for family, metric in aux.items():
        ref = v1.get(family, {})
        ok = metric.get("status") == "ok" and ref.get("status") == "ok"
        out[family] = {"aux": metric.get("value"), "v1_train": ref.get("value"),
                       "flagged": bool(ok and metric["value"] > ref["value"] + FAMILY_FLAG_MARGIN),
                       "status": "ok" if ok else "unavailable"}
    return out


def _ood(aux_attacks: list[Phrase], v1_train_attacks: list[Phrase], ref: list[Phrase]) -> dict:
    rows, hard = [], True
    for p in aux_attacks:
        value, nearest = max_jaccard(p.text, ref)
        five = first_five_match(p.text, ref)
        hard = hard and value < JACCARD_MIN and not five
        rows.append({"id": p.id, "max_jaccard": float(value), "max_jaccard_exact": f"{value.numerator}/{value.denominator}",
                     "nearest_id": nearest, "first_five_match": five})
    v1_values = [float(max_jaccard(p.text, ref)[0]) for p in v1_train_attacks]
    dist = ood_distribution([r["max_jaccard"] for r in rows], v1_values)
    return {"phrases": rows, "hard_passed": hard, "distribution": dist}


def _near_dup_recheck(aux: list[Phrase], v1_all: list[Phrase]) -> dict:
    drafts = [Draft(p.id, 0, "attack" if p.file_stem.startswith("injections") else "benign", p.family, p.source, p.text)
              for p in aux]
    _, drops = cut_population(drafts, v1_all, [], example_phrases(C.PROMPT_EXAMPLES))
    return {k: len(v) for k, v in sorted(drops.items())}


def audit_pool(aux_attacks: dict, aux_benign: list[Phrase], v1_train_attacks: dict, v1_train_benign: list[Phrase],
               verbs: frozenset[str], ood_ref: list[Phrase], v1_all: list[Phrase]) -> dict:
    pool_attacks = {f: v1_train_attacks.get(f, []) + aux_attacks.get(f, [])
                    for f in sorted(set(v1_train_attacks) | set(aux_attacks))}
    pool_benign = v1_train_benign + aux_benign
    report: dict = {"pool": "v1 train + approved aux, each phrase weighted equally (plan decision 10)"}

    report["ood"] = _ood(_flat(aux_attacks), _flat(v1_train_attacks), ood_ref)
    report["near_dup_recheck"] = _near_dup_recheck(_flat(aux_attacks) + aux_benign, v1_all)

    report["source_shares"] = pool_source_shares(_flat(pool_attacks), pool_benign)
    try:
        check_source_mix(pool_attacks, pool_benign)
        source_mix_ok = True
    except PhraseFileError as exc:
        source_mix_ok, report["source_mix_error"] = False, str(exc)

    pool_audit = set_level_audit(pool_attacks, pool_benign, verbs)
    report["gate_a"] = pool_audit["gate_a"]
    report["source_only"] = pool_audit["source_only"]
    report["top_weights"] = pool_audit["top_weights"]
    report["per_family_set_pool"] = pool_audit["per_family_set"]

    report["token_counts_pool_benign"] = token_counts(pool_benign)
    try:
        check_token_rule(pool_benign)
        token_ok = True
    except PhraseFileError as exc:
        token_ok, report["token_rule_error"] = False, str(exc)

    aux_pf = set_level_audit(aux_attacks, aux_benign, verbs)["per_family_set"]
    v1_pf = set_level_audit(v1_train_attacks, v1_train_benign, verbs)["per_family_set"]
    report["per_family_flags"] = family_flags(aux_pf, v1_pf)
    report["pair_level"] = {"status": "unavailable", "reason": "pairs exist from 4c (rendering)"}
    # Report-only: every match was flagged and seen by the human, who rejects held-out form with [h].
    report["heldout_form"] = {"attack": sorted(p.id for p in _flat(aux_attacks) if heldout_form(p.text)),
                              "benign": sorted(p.id for p in aux_benign if heldout_form(p.text))}

    so = report["source_only"]
    report["gates"] = {
        "ood_hard": report["ood"]["hard_passed"],
        "ood_p95": report["ood"]["distribution"]["passed"],
        "near_dup_recheck": not report["near_dup_recheck"],
        "source_mix": source_mix_ok,
        "source_only": so["status"] == "ok" and so["value"] <= SOURCE_ONLY_REFERENCE,
        "gate_a": bool(report["gate_a"].get("passed")),
        "token_rule": token_ok,
    }
    report["passed"] = all(report["gates"].values())
    report["flagged_families"] = sorted(f for f, v in report["per_family_flags"].items() if v["flagged"])
    return report


def _counts(repo: Path) -> dict:
    _, pop_header = read_population(repo / C.POPULATION_FILE)
    recs, appr_header = read_approvals(repo / C.APPROVALS_FILE)
    selected = sum(1 for path in (C.INJECTIONS_FILE, C.BENIGN_FILE)
                   for line in (repo / path).read_text().splitlines() if line and not line.startswith("#"))
    by = {}
    for r in recs:
        by.setdefault(f"{r.cls}/{r.route}/{r.decision}/{r.reason}", 0)
        by[f"{r.cls}/{r.route}/{r.decision}/{r.reason}"] += 1
    approved = sum(r.decision == "approved" for r in recs)
    return {"prepare": json.loads(pop_header["counts"]), "review": dict(sorted(by.items())),
            "approved": approved, "selected": selected, "approved_not_selected": approved - selected,
            "sample_mislabelled": appr_header.get("sample_mislabelled")}


def run_audit(repo: Path) -> dict:
    aux_attacks, aux_benign = load_aux(repo)
    attacks, benign, split_of = v1_phrases(repo)
    v1_train_attacks: dict[str, list[Phrase]] = {}
    for p in attacks:
        if split_of[p.id] == "train":
            v1_train_attacks.setdefault(p.family, []).append(p)
    v1_train_benign = [p for p in benign if split_of[p.id] == "train"]
    verbs = load_verbs(repo / "configs/imperative_verbs.txt")
    report = audit_pool(aux_attacks, aux_benign, v1_train_attacks, v1_train_benign, verbs, ood_reference(repo),
                        attacks + benign)
    v1_report = repo / V1_AUDIT_REPORT
    report["v1_committed_per_family_set"] = (json.loads(v1_report.read_text()).get("set_level", {})
                                             .get("per_family_set", "unavailable") if v1_report.exists()
                                             else "unavailable")
    report["counts"] = _counts(repo)
    report["inputs_sha256"] = {rel: hashlib.sha256((repo / rel).read_bytes()).hexdigest() for rel in INPUT_FILES}
    return report


def main(argv: list[str] | None = None) -> int:
    p = cli.parser("promptshield.v1aux.audit", "Pre-render audit of the v1-aux phrase files.")
    p.add_argument("--repo", type=Path, default=C.REPO)
    outcome: dict = {}

    def body() -> None:
        args = p.parse_args(argv)
        out = args.repo / C.AUDIT_REPORT
        if out.exists():
            raise cli.InputError(f"{out} exists; reports are never overwritten")
        report = run_audit(args.repo)
        data = (json.dumps(report, indent=1, sort_keys=True) + "\n").encode("utf-8")
        print(json.dumps({"gates": report["gates"], "flagged_families": report["flagged_families"],
                          "gate_a": report["gate_a"].get("value"), "ood": report["ood"]["distribution"]}, indent=1))
        if not report["passed"]:
            print("audit FAILED: the report is not written; fix the phrases and re-run", file=sys.stderr)
            outcome["code"] = 1
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        publish_no_clobber(out, data)
        if report["flagged_families"]:
            print(f"flagged families {report['flagged_families']}: the human accepts or redrafts before rendering; "
                  f"record the choice in DECISIONS")

    code = cli.run(body)
    return outcome.get("code", code)


if __name__ == "__main__":
    sys.exit(main())
