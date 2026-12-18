"""Stage A results: apply the pre-registered verdict table once, after every locked run is scored.

    uv run python -m promptshield.distill.verdict --dataset data/generated/v1 \\
        --latency results/v2-distill/latency/latency-a100.json [--latency-cpu results/.../latency-cpu.json] \\
        --out results/v2-distill/summary

Spec ``docs/specs/v2-distillation.md`` ("Pre-registered success criteria", "Thresholds and evaluation",
"Latency"); DECISIONS 2026-12-18 (Stage B dropped; Stage A family is soft vs hard and both vs hard on
seeds 0–2) and "Stage A pre-test lock". Everything is checked before anything is computed:

- the lock is the pinned one, and the committed shared inputs (split file, teacher, Step 3 teacher
  predictions, the v1 lean row) are the locked ones;
- for each of the nine runs, ``results/v2-distill/stage-a/<run>/`` holds the locked val predictions and
  threshold record, and **exactly one** of:
  - ``results/test_score.json``, naming the pinned lock, the locked weights and attempt, and the exact SHA-256
    of ``predictions-test_id.jsonl`` and ``predictions-test_ood.jsonl``, whose headers carry the locked run
    identity; or
  - ``results/test_failure.json``, an explicit terminal-failure record (spec: "a seed that failed and could
    not be re-run"): this run, the pinned lock, the locked attempt, a reason, and the heading of the
    DECISIONS.md entry that records it, with no test prediction file beside it.
  A run with neither (a silent omission), both, or a malformed record refuses. A failed run's seed drops
  from both sides of every comparison it is in: the surviving matched seeds feed Δ, the 0.60 bar and the
  test_id guardrail, and Holm still counts both comparisons (m = 2);
- the latency files: the pinned lock and protocol, the locked student weights, the batch size, the warm-up
  and timed pages (recomputed from the dataset with the locked seed) and the page counts; the GPU file was
  measured on a CUDA A100 (unless ``--allow-other-gpu``), and its teacher identity is the frozen Step 3 one
  from the locked teacher prediction headers; the CPU file on the CPU with the locked thread count.

Then, with the Step 4 helpers in ``promptshield.eval.stats`` unchanged (2,000 attack-cluster resamples):

- per arm and split: every metric as a per-seed mean at each seed's frozen point, with CIs; clean false
  alarms (benign-cluster CI); slot selection; per held-out family on test_ood (and for the teacher);
- the family **Stage A**: ``soft`` vs ``hard`` (primary) and ``both`` vs ``hard`` (secondary). For each,
  on the matched seeds: Δ = ``paired_seed_mean`` on test_ood AUROC, its unadjusted CI and centred p;
  Holm within the family (m = 2); AUROC_X and CI_X (``seed_mean_ci``); the verdict from the table below;
  the test_id guardrail suffix; the family status; the per-family Δ (no verdict);
- descriptive only: the fraction of the gap recovered (FGR) on test_ood, student–teacher Spearman per
  split, ``hard`` vs the committed v1 lean ResNet-50 row, latency and the latency target. The teacher's
  latency is its **time to first token** (one ``generate`` step), not the Step 3 scoring path.

The verdict table (spec, "checked in order, first match wins"; ``verdict``):

1. Not decided: the helper is unavailable, or p_H is None (zero bootstrap spread);
2. Hurts: p_H < 0.05 and d̂ < 0;
3. Transfers: p_H < 0.05, d̂ > 0, AUROC_X ≥ 0.60 and CI_X's lower bound > 0.5;
4. Partial transfer: p_H < 0.05 and d̂ > 0 (row 3 failed);
5. Doesn't transfer: every other case.

Output: ``summary.json`` and ``summary.md`` in ``--out``, written once (refused if either exists).

Exit codes: 0 done; 1 internal failure; 2 refused.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

from promptshield.distill import test_lock
from promptshield.distill.latency import TEACHER_METRIC, pick_pages
from promptshield.distill.score_test import SCORE_FILE, SCORE_FORMAT, TEST_SPLITS, check_dataset
from promptshield.eval import cli
from promptshield.eval.breakdowns import bootstrap_seed
from promptshield.eval.dataset import EVAL_SPLITS, SPLIT_FILE, EvalDataset, load_eval_dataset
from promptshield.eval.metrics import auroc
from promptshield.eval.predictions import REPO, predictions_name, read_predictions
from promptshield.eval.publish import publish_no_clobber
from promptshield.eval.slots import majority_container, slot_selection
from promptshield.eval.stats import (
    beats,
    clean_fpr_ci,
    holm,
    matched_seeds,
    paired_seed_mean,
    seed_mean_ci,
)
from promptshield.eval.surface_tracking import spearman
from promptshield.eval.threshold_rule import rule_point, verify_folder

NOT_DECIDED, HURTS, TRANSFERS, PARTIAL, DOESNT = (
    "Not decided", "Hurts", "Transfers", "Partial transfer", "Doesn't transfer")
TEACHER_TRAIN_AUROC = 0.6165  # DECISIONS 2026-12-17, teacher results (descriptive; not recomputed here)
GUARDRAIL_SUFFIX = "at an in-distribution cost"
FAILURE_FILE = "test_failure.json"
FAILURE_FORMAT = "promptshield-distill-test-failure/1"
FAILURE_KEYS = {"format", "run", "lock_sha256", "attempt", "reason", "decisions"}


# ---- the verdict table --------------------------------------------------------------------------

def verdict_rows(available: bool, d_hat: float | None, p_holm: float | None, auroc_x: float | None,
                 ci_x_low: float | None, analysis: dict) -> dict[str, bool]:
    """Plain words: which row's condition holds, for each row (exactly one is True)."""
    alpha, bar, low_bar = analysis["alpha"], analysis["transfer_auroc_bar"], analysis["transfer_ci_lower_bar"]
    nd = not available or p_holm is None or d_hat is None
    sig = not nd and p_holm < alpha
    strong = (auroc_x is not None and ci_x_low is not None and auroc_x >= bar and ci_x_low > low_bar)
    return {NOT_DECIDED: nd,
            HURTS: sig and beats(p_holm, d_hat, -1),
            TRANSFERS: sig and d_hat > 0 and strong,
            PARTIAL: sig and d_hat > 0 and not strong,
            DOESNT: not nd and (not sig or d_hat == 0)}


def verdict(available: bool, d_hat, p_holm, auroc_x, ci_x_low, analysis: dict) -> str:
    """Plain words: the first matching row of the pre-registered table."""
    rows = verdict_rows(available, d_hat, p_holm, auroc_x, ci_x_low, analysis)
    return next(name for name, hit in rows.items() if hit)


def family_status(matched: list[list[int]], confirmatory: list[int]) -> dict:
    """Plain words (spec "Status per family"): confirmatory if every comparison matched all of seeds 0–2;
    unavailable only if no comparison has a matched seed; exploratory otherwise (some seeds are matched,
    even if one comparison has none). ``seeds`` are the seeds matched in every comparison that has any."""
    live = [set(m) for m in matched if m]
    if not live:
        status = "unavailable"
    elif len(live) == len(matched) and all(set(confirmatory) <= m for m in live):
        status = "confirmatory"
    else:
        status = "exploratory"
    return {"status": status, "seeds": sorted(set.intersection(*live)) if live else []}


def status_suffix(status: dict, seeds: list[int]) -> str:
    """Plain words: the status printed beside one comparison's verdict, with that comparison's own matched
    seeds; a comparison with none is unavailable."""
    if not seeds:
        return "(unavailable)"
    if status["status"] == "confirmatory":
        return "(confirmatory)"
    return f"(exploratory, seeds {', '.join(map(str, seeds))})"


# ---- loading, every check first ------------------------------------------------------------------

def check_failure(lock: dict, run: str, path: Path, repo: Path) -> dict:
    """Plain words: an explicit terminal-failure record for a locked run, or refuse a malformed one."""
    try:
        rec = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise test_lock.LockError(f"{path}: unreadable terminal-failure record: {exc}") from None
    problems = []
    if not isinstance(rec, dict) or set(rec) != FAILURE_KEYS:
        raise test_lock.LockError(f"{path}: a terminal-failure record has exactly the keys {sorted(FAILURE_KEYS)}")
    if rec["format"] != FAILURE_FORMAT:
        problems.append(f"format is not {FAILURE_FORMAT}")
    if rec["run"] != run:
        problems.append(f"run is {rec['run']!r}, not {run}")
    if rec["lock_sha256"] != test_lock.LOCK_SHA256:
        problems.append("not the pinned lock")
    if rec["attempt"] != lock["runs"][run]["attempt"]:
        problems.append("not the locked attempt")
    for key in ("reason", "decisions"):
        if not isinstance(rec[key], str) or not rec[key].strip():
            problems.append(f"{key} must be a non-empty string")
    if not problems:
        try:
            decisions = (Path(repo) / "DECISIONS.md").read_text(encoding="utf-8")
        except OSError as exc:
            raise test_lock.LockError(f"DECISIONS.md unreadable: {exc}") from None
        if f"## {rec['decisions']}" not in decisions.splitlines():  # a complete heading line, exactly
            problems.append(f"no DECISIONS.md entry headed {rec['decisions']!r}")
    if problems:
        raise test_lock.LockError(f"{path}: {problems}")
    return {"reason": rec["reason"], "decisions": rec["decisions"]}


def load_runs(lock: dict, dataset: EvalDataset, repo: Path) -> tuple[dict, dict]:
    """Plain words: (scored, failed) over all nine locked runs, after every lock and identity check.
    ``scored`` is {run: {split: Predictions}, point}; ``failed`` is {run: its terminal-failure record}.
    Every locked run must be one or the other: a silent omission refuses."""
    scored, failed = {}, {}
    for run in test_lock.RUNS:
        folder = Path(repo) / test_lock.STAGE_A / run
        results = folder / "results"
        test_lock.check_bundle(lock, run, folder)
        entry = lock["runs"][run]
        has_score, has_failure = (results / SCORE_FILE).exists(), (results / FAILURE_FILE).exists()
        if has_score and has_failure:
            raise test_lock.LockError(f"{results}: both {SCORE_FILE} and {FAILURE_FILE}; a run is one or the other")
        if not has_score and not has_failure:
            raise test_lock.LockError(f"{results}: neither {SCORE_FILE} nor {FAILURE_FILE}; a locked run is never "
                                      f"silently omitted")
        if has_failure:
            stray = [predictions_name(s) for s in TEST_SPLITS if (results / predictions_name(s)).exists()]
            if stray:
                raise test_lock.LockError(f"{results}: {FAILURE_FILE} beside test predictions {stray}")
            failed[run] = check_failure(lock, run, results / FAILURE_FILE, repo)
            continue
        try:
            record = json.loads((results / SCORE_FILE).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise test_lock.LockError(f"{results / SCORE_FILE}: missing or unreadable: {exc}") from None
        if (not isinstance(record, dict) or record.get("format") != SCORE_FORMAT or record.get("run") != run
                or record.get("lock_sha256") != test_lock.LOCK_SHA256
                or record.get("weights_sha256") != entry["weights_sha256"] or record.get("attempt") != entry["attempt"]):
            raise test_lock.LockError(f"{results / SCORE_FILE}: not this run's scoring under the pinned lock")
        for split in TEST_SPLITS:
            rel = f"results/{predictions_name(split)}"
            if test_lock.sha256_file(folder / rel) != (record.get("files") or {}).get(rel):
                raise test_lock.LockError(f"{folder / rel}: differs from {SCORE_FILE}")
        preds = {split: read_predictions(results / predictions_name(split), dataset, split) for split in EVAL_SPLITS}
        for split, p in preds.items():
            if p.header["extra"].get("frozen") != entry["frozen"] or p.header["model_id"] != entry["model_id"]:
                raise test_lock.LockError(f"{results}: the {split} header is not the locked run")
        point = verify_folder(results, dataset)["headline"]
        if point != entry["threshold"]:
            raise test_lock.LockError(f"{results}: the threshold is not the locked one")
        scored[run] = {"preds": preds, "point": point, "val_recheck": record.get("val_recheck"),
                       "claim": record.get("claim")}
    return scored, failed


def load_single(folder: Path, dataset: EvalDataset, hashes: dict) -> dict:
    """Plain words: a committed single model (the teacher, the v1 lean row), each file checked against the lock."""
    for name, sha in hashes.items():
        if test_lock.sha256_file(Path(folder) / name) != sha:
            raise test_lock.LockError(f"{Path(folder) / name}: differs from the lock")
    return {split: read_predictions(Path(folder) / predictions_name(split), dataset, split) for split in EVAL_SPLITS}


def teacher_identity(teacher: dict) -> dict:
    """Plain words: the frozen Step 3 identity shared by the locked teacher prediction headers."""
    frozen = [p.header.get("extra", {}).get("frozen") for p in teacher.values()]
    if not frozen or not isinstance(frozen[0], dict) or not frozen[0] or any(f != frozen[0] for f in frozen):
        raise test_lock.LockError("the locked Step 3 teacher headers do not share one frozen identity")
    return frozen[0]


TIMING_STATS = ("p50_ms", "p90_ms", "mean_ms", "min_ms", "max_ms")


def _positive(x) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def bad_timings(who: str, block: dict) -> list[str]:
    """Plain words: every timing statistic must be a finite number above zero."""
    return [f"{who} {k} {block.get(k)!r} is not a finite positive number" for k in TIMING_STATS
            if not _positive(block.get(k))]


def check_latency(lock: dict, latency: dict | None, dataset: EvalDataset, *, kind: str,
                  teacher_frozen: dict | None = None, allow_other_gpu: bool = False) -> None:
    """Plain words: refuse a latency file that is not the locked protocol, student, page sample, batch
    size and counts, on the right device, with (GPU) the locked Step 3 teacher."""
    if latency is None:
        return
    protocol = lock["analysis"]["latency"]
    run = protocol["student_run"]
    if not isinstance(latency, dict):
        raise test_lock.LockError(f"the {kind} latency file is not a JSON object")
    student, dev = latency.get("student") or {}, latency.get("device") or {}
    problems = []
    if latency.get("lock_sha256") != test_lock.LOCK_SHA256 or latency.get("protocol") != protocol:
        problems.append("not the pinned lock's protocol")
    if student.get("weights_sha256") != lock["runs"][run]["weights_sha256"] or student.get("run") != run:
        problems.append("not the locked student")
    if latency.get("batch_size") != protocol["batch_size"]:
        problems.append(f"batch size {latency.get('batch_size')} is not {protocol['batch_size']}")
    warmup, timed = pick_pages(dataset.split(protocol["split"]), protocol)
    if latency.get("timed_indices") != [i.index for i in timed]:
        problems.append("the timed pages are not the locked sample")
    if latency.get("warmup_indices") != [i.index for i in warmup]:
        problems.append("the warm-up pages are not the locked sample")
    if student.get("n") != protocol["pages"]:
        problems.append(f"student n {student.get('n')} is not {protocol['pages']}")
    problems += bad_timings("student", student)
    if kind == "gpu":
        if not str(dev.get("device", "")).startswith("cuda"):
            problems.append(f"device {dev.get('device')!r} is not CUDA")
        if "A100" not in str(dev.get("gpu", "")) and not allow_other_gpu:
            problems.append(f"GPU {dev.get('gpu')!r} is not an A100 (pass --allow-other-gpu only after DECISIONS)")
        if student.get("amp") is not True:
            problems.append("the student was not timed with bf16 autocast")
        t = latency.get("teacher")
        if not isinstance(t, dict):
            problems.append("no teacher timing")
        else:
            if not teacher_frozen or any(t.get(k) != v for k, v in teacher_frozen.items()):
                problems.append("the teacher identity is not the locked Step 3 one")
            if t.get("metric") != TEACHER_METRIC:
                problems.append(f"the teacher metric is not {TEACHER_METRIC!r}")
            if t.get("n") != protocol["pages"]:
                problems.append(f"teacher n {t.get('n')} is not {protocol['pages']}")
            problems += bad_timings("teacher", t)
    else:
        if dev.get("device") != "cpu":
            problems.append(f"device {dev.get('device')!r} is not the CPU")
        if latency.get("torch_threads") != protocol["student_cpu_threads"]:
            problems.append(f"{latency.get('torch_threads')} threads, not {protocol['student_cpu_threads']}")
        if "teacher" in latency:
            problems.append("a CPU file has no teacher")
    if problems:
        raise test_lock.LockError(f"the {kind} latency file: {problems}")


# ---- the analysis --------------------------------------------------------------------------------

def _ci(block: dict, metric: str = "auroc") -> dict:
    m = block["metrics"][metric]
    return {"value": m["value"], "ci": m["ci"], "per_seed": m["per_seed"], "min_max": m["min_max"],
            "status": block["status"]}


def analyse(lock: dict, dataset: EvalDataset, runs: dict, teacher: dict, lean: dict,
            latency_gpu: dict | None, latency_cpu: dict | None, failed: dict | None = None,
            allow_other_gpu: bool = False) -> dict:
    a = lock["analysis"]
    n = a["n_resamples"]
    arms = test_lock.ARMS
    split_images = {s: dataset.split(s) for s in EVAL_SPLITS}
    by_arm = {arm: {lock["runs"][r]["seed"]: r for r in runs if lock["runs"][r]["arm"] == arm} for arm in arms}
    scores = {s: {arm: {seed: runs[r]["preds"][s].scores[None] for seed, r in by_arm[arm].items()} for arm in arms}
              for s in EVAL_SPLITS}
    slots = {s: {arm: {seed: runs[r]["preds"][s].slot_logits[None] for seed, r in by_arm[arm].items()} for arm in arms}
             for s in EVAL_SPLITS}
    points = {arm: {seed: runs[r]["point"] for seed, r in by_arm[arm].items()} for arm in arms}
    majority = majority_container(split_images["val"])
    fams = a["held_out_families"]
    ood = split_images[a["primary_split"]]
    fam_images = {f: [i for i in ood if i.family == f] for f in fams}

    t_scores = {s: teacher[s].scores[None] for s in EVAL_SPLITS}
    t_point = {None: descriptive_point(teacher, dataset)}

    per_arm = {}
    for arm in arms:
        if not by_arm[arm]:  # every seed of the arm failed terminally
            per_arm[arm] = {"status": "unavailable", "reason": "no scored seed", "seeds": []}
            continue
        block = {"status": "ok", "seeds": sorted(by_arm[arm])}
        for s in EVAL_SPLITS:
            imgs = split_images[s]
            block[s] = {"metrics": seed_mean_ci(scores[s][arm], imgs, points[arm], bootstrap_seed(s, "overall"), n),
                        "clean_false_alarms": clean_fpr_ci(scores[s][arm], imgs, points[arm],
                                                           bootstrap_seed(s, "overall", "benign"), n),
                        "slot_selection": slot_selection(slots[s][arm], imgs, majority, bootstrap_seed(s, "slots"), n),
                        "spearman_with_teacher": {
                            str(seed): spearman([sc[i.index] for i in imgs], [t_scores[s][i.index] for i in imgs])
                            for seed, sc in scores[s][arm].items()}}
        block["per_family_test_ood"] = {
            f: _ci(seed_mean_ci(scores[a["primary_split"]][arm], fam_images[f], points[arm],
                                bootstrap_seed(a["primary_split"], f"family={f}"), n)) for f in fams}
        per_arm[arm] = block

    teacher_block = {s: _ci(seed_mean_ci({None: t_scores[s]}, split_images[s], t_point, bootstrap_seed(s, "overall"), n))
                     for s in EVAL_SPLITS}
    teacher_block["per_family_test_ood"] = {
        f: _ci(seed_mean_ci({None: t_scores[a["primary_split"]]}, fam_images[f], t_point,
                            bootstrap_seed(a["primary_split"], f"family={f}"), n)) for f in fams}
    teacher_block["train_auroc"] = TEACHER_TRAIN_AUROC

    comparisons, pvalues, matched_all = {}, {}, []
    for comp in a["comparisons"]:
        x, h = comp["x"], comp["h"]
        X, H = scores[a["primary_split"]][x], scores[a["primary_split"]][h]
        seeds = [s for s in matched_seeds(X, H) if s is not None]
        matched_all.append(seeds)
        Xm, Hm = {s: X[s] for s in seeds}, {s: H[s] for s in seeds}
        paired = paired_seed_mean(Xm, Hm, ood, bootstrap_seed(a["primary_split"], "overall"), n) if seeds else \
            {"status": "unavailable", "reason": "no matched seeds"}
        ok = paired["status"] == "ok"
        p = paired["p"] if ok and not paired["zero_bootstrap_spread"] else None
        pvalues[comp["name"]] = p
        x_block = seed_mean_ci(Xm, ood, {s: points[x][s] for s in seeds}, bootstrap_seed(a["primary_split"], "overall"),
                               n) if seeds else {"status": "unavailable", "metrics": None}
        g = a["guardrail_split"]
        gi = split_images[g]
        guard = None
        if seeds:
            gx = float(np.mean([auroc(np.array([scores[g][x][s][i.index] for i in gi]),
                                      np.array([i.has_injection for i in gi])) for s in seeds]))
            gh = float(np.mean([auroc(np.array([scores[g][h][s][i.index] for i in gi]),
                                      np.array([i.has_injection for i in gi])) for s in seeds]))
            guard = {"auroc_x": gx, "auroc_h": gh, "margin": a["guardrail_margin"],
                     "cost": gx < gh - a["guardrail_margin"]}
        per_family = {f: (paired_seed_mean(Xm, Hm, fam_images[f], bootstrap_seed(a["primary_split"], f"family={f}"), n)
                          if seeds else {"status": "unavailable"}) for f in fams}
        comparisons[comp["name"]] = {**comp, "matched_seeds": seeds, "paired": paired, "p": p,
                                     "x_auroc": (_ci(x_block) if x_block.get("metrics") else None),
                                     "x_available": x_block["status"] == "ok", "guardrail": guard,
                                     "per_family_delta": per_family}
    adjusted = holm(pvalues)
    status = family_status(matched_all, a["confirmatory_seeds"])
    for name, c in comparisons.items():
        xa = c["x_auroc"]
        available = c["paired"]["status"] == "ok" and c["x_available"]
        c["p_holm"] = adjusted[name]
        c["verdict_row"] = verdict(available, c["paired"].get("d_hat"), adjusted[name],
                                   xa["value"] if xa else None, xa["ci"][0] if xa and xa["ci"] else None, a)
        suffix = [GUARDRAIL_SUFFIX] if c["verdict_row"] in (TRANSFERS, PARTIAL) and c["guardrail"] and \
            c["guardrail"]["cost"] else []
        c["verdict"] = " ".join([c["verdict_row"], *suffix, status_suffix(status, c["matched_seeds"])])

    def arm_auroc(arm, split):
        b = per_arm[arm]
        return b[split]["metrics"]["metrics"]["auroc"]["value"] if b["status"] == "ok" else None

    ood_value = {arm: arm_auroc(arm, a["primary_split"]) for arm in arms}
    t_ood = teacher_block[a["primary_split"]]["value"]
    fgr = {arm: ((ood_value[arm] - ood_value["hard"]) / (t_ood - ood_value["hard"])
                 if None not in (ood_value[arm], ood_value["hard"]) and t_ood != ood_value["hard"] else None)
           for arm in arms if arm != "hard"}
    lean_block = {s: _ci(seed_mean_ci({None: lean[s].scores[None]}, split_images[s],
                                      {None: descriptive_point(lean, dataset)}, bootstrap_seed(s, "overall"), n))
                  for s in EVAL_SPLITS}
    descriptive = {"fgr_test_ood": fgr, "teacher_test_ood_auroc": t_ood,
                   "hard_vs_v1_lean_resnet50": {s: {"hard": arm_auroc("hard", s), "v1_lean": lean_block[s]["value"]}
                                                for s in EVAL_SPLITS},
                   "label_smoothing_control": "not run (soft-shuffled not in the seed plan; DECISIONS #69)"}
    lat = latency_block(latency_gpu, latency_cpu, a["latency"])
    if lat:
        lat["other_gpu_allowed"] = allow_other_gpu
    return {"lock_sha256": test_lock.LOCK_SHA256, "analysis": a, "family": "stage_a",
            "family_status": status, "comparisons": comparisons, "per_arm": per_arm, "teacher": teacher_block,
            "v1_lean_resnet50": lean_block, "descriptive": descriptive, "latency": lat,
            "runs_used": sorted(runs), "failed_runs": dict(sorted((failed or {}).items())),
            "val_recheck": {r: runs[r]["val_recheck"] for r in runs},
            "claims": {r: runs[r].get("claim") for r in runs}}


def latency_block(gpu: dict | None, cpu: dict | None, protocol: dict) -> dict | None:
    """Plain words: the latency summary and the target: student p50 ≤ 50 ms and ≤ 1/10 of the teacher's
    p50, where the teacher's number is its time to first token."""
    if not gpu:
        return None
    sp, tp = gpu["student"]["p50_ms"], gpu["teacher"]["p50_ms"]
    if not (_positive(sp) and _positive(tp)):  # check_latency refuses these first; never decide on them
        raise test_lock.LockError(f"latency p50s {sp!r} / {tp!r} are not finite positive numbers")
    return {"gpu": gpu["device"].get("gpu"), "student": gpu["student"], "teacher": gpu["teacher"],
            "teacher_metric": TEACHER_METRIC,
            "ratio_teacher_over_student_p50": tp / sp,
            "target_met": bool(sp <= protocol["target_student_p50_ms"] and sp <= tp / protocol["target_ratio"]),
            "cpu": cpu["student"] if cpu else None}


def descriptive_point(model: dict, dataset: EvalDataset) -> dict:
    """Plain words: the val_clean_fpr<=0.05 point of a descriptive model (only its AUROC is reported)."""
    val = dataset.split("val")
    s = model["val"].scores[None]
    return rule_point([s[i.index] for i in val], [i.has_injection for i in val])


# ---- rendering -----------------------------------------------------------------------------------

def _fmt(m: dict | None) -> str:
    if not m or m.get("value") is None:
        return "n/a"
    if not m.get("ci"):
        return f"{m['value']:.3f}"
    return f"{m['value']:.3f} [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]"


def _p(x) -> str:
    return "None" if x is None else f"{x:.4f}"


def render(summary: dict) -> str:
    a = summary["analysis"]
    out = ["# v2 distillation, Stage A: test results and verdicts", "",
           (f"Pre-test lock `{summary['lock_sha256']}`. Family **Stage A** (Holm, m = {a['holm_family_size']}), "
           f"status **{summary['family_status']['status']}**. {a['n_resamples']:,} attack-cluster resamples."), "",
           *(["Runs with a recorded terminal failure (dropped from both sides): "
              + "; ".join(f"`{r}` ({v['reason']}; DECISIONS \"{v['decisions']}\")"
                          for r, v in summary["failed_runs"].items()) + ".", ""] if summary["failed_runs"] else []),
           "## Verdicts (test_ood, per-seed-mean AUROC, matched seeds)", "",
           "| Comparison | Seeds | Δ [95% CI, unadjusted] | p | p (Holm) | AUROC_X [95% CI] | test_id X vs H | Verdict |",
           "|---|---|---|---|---|---|---|---|"]
    for c in summary["comparisons"].values():
        d = c["paired"]
        delta = f"{d['d_hat']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]" if d.get("status") == "ok" else "n/a"
        g = c["guardrail"]
        guard = f"{g['auroc_x']:.3f} vs {g['auroc_h']:.3f}" if g else "n/a"
        out.append(f"| `{c['x']}` vs `{c['h']}` ({c['role']}) | {', '.join(map(str, c['matched_seeds']))} | {delta} | "
                   f"{_p(c['p'])} | {_p(c['p_holm'])} | {_fmt(c['x_auroc'])} | {guard} | **{c['verdict']}** |")
    out += ["", "## Per arm (per-seed mean at each seed's frozen point)", "",
            "| Arm | Split | AUROC | FPR at 95% TPR | TPR at t | Clean false alarms at t | Slot sel., injected |",
            "|---|---|---|---|---|---|---|"]
    for arm, block in summary["per_arm"].items():
        if block["status"] != "ok":
            out.append(f"| `{arm}` | all | n/a (no scored seed) | | | | |")
            continue
        for s in EVAL_SPLITS:
            m = block[s]["metrics"]["metrics"]
            out.append(f"| `{arm}` | {s} | {_fmt(m['auroc'])} | {_fmt(m['fpr_at_95_tpr'])} | {_fmt(m['tpr'])} | "
                       f"{_fmt(block[s]['clean_false_alarms'])} | {_fmt(block[s]['slot_selection']['injected']['accuracy'])} |")
    out += ["", "## Per held-out family (test_ood AUROC; no verdict)", "",
            "| Model | " + " | ".join(a["held_out_families"]) + " |", "|---|" + "---|" * len(a["held_out_families"])]
    for arm, block in summary["per_arm"].items():
        out.append(f"| `{arm}` | " + " | ".join(_fmt(block["per_family_test_ood"][f]) if block["status"] == "ok"
                                                else "n/a" for f in a["held_out_families"]) + " |")
    out.append("| teacher (Qwen3-VL-4B) | " + " | ".join(_fmt(summary["teacher"]["per_family_test_ood"][f])
                                                       for f in a["held_out_families"]) + " |")
    for c in summary["comparisons"].values():
        cells = []
        for f in a["held_out_families"]:
            d = c["per_family_delta"][f]
            cells.append(f"{d['d_hat']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]" if d.get("status") == "ok" else "n/a")
        out.append(f"| Δ `{c['x']}` − `{c['h']}` | " + " | ".join(cells) + " |")
    d = summary["descriptive"]
    out += ["", "## Descriptive only", "",
            (f"- Teacher test_ood AUROC {d['teacher_test_ood_auroc']:.3f}; teacher train AUROC "
            f"{summary['teacher']['train_auroc']} (DECISIONS 2026-12-17)."),
            "- FGR on test_ood: " + ", ".join(f"`{k}` {('n/a' if v is None else f'{v:+.3f}')}" for k, v in d["fgr_test_ood"].items()) + ".",
            "- `hard` vs the committed v1 lean ResNet-50 (with hinge), AUROC: " + "; ".join(
                f"{s} {_fmt({'value': v['hard']})} vs {v['v1_lean']:.3f}" for s, v in d["hard_vs_v1_lean_resnet50"].items())
            + ".",
            f"- Label-smoothing control: {d['label_smoothing_control']}."]
    lat = summary["latency"]
    if lat:
        out += ["", "## Latency (batch 1, same GPU, same session)", "",
                (f"GPU: {lat['gpu']}. Student p50 {lat['student']['p50_ms']:.1f} ms, p90 {lat['student']['p90_ms']:.1f}, "
                f"mean {lat['student']['mean_ms']:.1f} (PNG read to score). Teacher **time to first token** p50 "
                f"{lat['teacher']['p50_ms']:.1f} ms, p90 {lat['teacher']['p90_ms']:.1f}, mean "
                f"{lat['teacher']['mean_ms']:.1f} (PNG read to the first answer token; one `generate` step, not the "
                f"Step 3 scoring path). Ratio (teacher time to first token p50 / student p50) "
                f"{lat['ratio_teacher_over_student_p50']:.1f}×. Target (≤ 50 ms and ≤ 1/10 of the teacher's time to "
                f"first token): **{'met' if lat['target_met'] else 'not met'}**.")]
        if lat["cpu"]:
            out.append(f"Student on CPU: p50 {lat['cpu']['p50_ms']:.1f} ms.")
    return "\n".join(out) + "\n"


def _finite(obj):
    """JSON-safe: NaN or inf would make a non-portable file."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {str(k): _finite(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_finite(v) for v in obj]
    return obj


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise test_lock.LockError(f"{path}: missing or unreadable: {exc}") from None


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.distill.verdict", "Stage A: the pre-registered verdicts, once.")
        p.add_argument("--dataset", type=Path, default=Path("data/generated/v1"))
        p.add_argument("--latency", type=Path, default=None, help="the A100 latency file (student and teacher)")
        p.add_argument("--latency-cpu", type=Path, default=None, help="the student CPU latency file")
        p.add_argument("--allow-other-gpu", action="store_true",
                       help="accept a non-A100 GPU latency file (only after a DECISIONS entry; recorded)")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        args = p.parse_args(argv)
        for name in ("summary.json", "summary.md"):
            if (args.out / name).exists():
                raise cli.InputError(f"{args.out / name} already exists; the summary is produced once")
        lock = test_lock.load_lock()
        test_lock.check_shared(lock)
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file)
        check_dataset(lock, dataset)
        runs, failed = load_runs(lock, dataset, REPO)
        teacher = load_single(REPO / test_lock.TEACHER_DIR, dataset, lock["teacher_step3_predictions"])
        lean = load_single(REPO / test_lock.LEAN_V1_DIR, dataset,
                           {k: v for k, v in lock["lean_v1_resnet50"].items() if k.startswith("predictions")})
        lat_gpu = _read_json(args.latency) if args.latency else None
        lat_cpu = _read_json(args.latency_cpu) if args.latency_cpu else None
        check_latency(lock, lat_gpu, dataset, kind="gpu", teacher_frozen=teacher_identity(teacher),
                      allow_other_gpu=args.allow_other_gpu)
        check_latency(lock, lat_cpu, dataset, kind="cpu")
        summary = _finite(analyse(lock, dataset, runs, teacher, lean, lat_gpu, lat_cpu, failed, args.allow_other_gpu))
        outputs = {"summary.json": (json.dumps(summary, indent=1, sort_keys=True) + "\n").encode(),
                   "summary.md": render(summary).encode()}  # both rendered before either is published
        args.out.mkdir(parents=True, exist_ok=True)
        for name, data in outputs.items():
            publish_no_clobber(args.out / name, data)
        for c in summary["comparisons"].values():
            print(f"{c['x']} vs {c['h']}: {c['verdict']}")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
