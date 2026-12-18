"""The Stage A verdict step: the pre-registered table (spec "Tests" 13), Holm and status, the checks
before any number is computed (scored or explicitly failed runs, latency files), and the matched-seed rule
on fixture data."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from promptshield.distill import test_lock, verdict
from promptshield.distill.score_test import SCORE_FILE
from promptshield.eval.dataset import EVAL_SPLITS, load_eval_dataset
from promptshield.eval.metrics import auroc
from promptshield.eval.predictions import make_header, predictions_name, read_predictions, write_predictions

sys.path.insert(0, str(Path(__file__).parent))
from stage_a_helpers import build, rows, write_failure, write_scored

A = test_lock.ANALYSIS
V = verdict


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


# ---- the table ------------------------------------------------------------------------------------

@pytest.mark.parametrize("args, want", [
    ((False, 0.05, 0.01, 0.65, 0.55), V.NOT_DECIDED),  # helper unavailable
    ((True, 0.05, None, 0.65, 0.55), V.NOT_DECIDED),  # zero bootstrap spread: no p
    ((True, None, None, None, None), V.NOT_DECIDED),  # no matched seeds
    ((True, -0.04, 0.01, 0.52, 0.45), V.HURTS),  # negative Δ, CI_X spanning 0.5, p_H < 0.05
    ((True, 0.04, 0.01, 0.65, 0.55), V.TRANSFERS),
    ((True, 0.04, 0.01, 0.56, 0.48), V.PARTIAL),  # positive Δ, AUROC_X < 0.60, CI_X spanning 0.5
    ((True, 0.04, 0.20, 0.65, 0.55), V.DOESNT),  # AUROC_X ≥ 0.60, positive Δ, p_H ≥ 0.05
    ((True, 0.04, 0.01, 0.62, 0.50), V.PARTIAL),  # AUROC_X ≥ 0.60, p_H < 0.05, d̂ > 0, CI_X low ≤ 0.5
    ((True, 0.0, 0.01, 0.65, 0.55), V.DOESNT),  # d̂ = 0
    ((True, -0.04, 0.30, 0.40, 0.30), V.DOESNT),
    ((True, 0.04, 0.05, 0.65, 0.55), V.DOESNT),  # p_H exactly 0.05 is not < 0.05
    ((True, 0.04, 0.01, 0.60, 0.5001), V.TRANSFERS),  # the bar is ≥ 0.60
])
def test_each_row(args, want):
    assert V.verdict(*args, A) == want


def test_exactly_one_row_matches_for_random_draws():
    rng = np.random.default_rng(20261218)
    for _ in range(20_000):
        available = bool(rng.random() < 0.9)
        d = float(rng.choice([0.0, rng.normal(0, 0.05)]))
        p = None if rng.random() < 0.05 else float(rng.choice([0.05, rng.random()]))
        a = float(rng.choice([0.60, rng.uniform(0.3, 0.9)]))
        lo = float(rng.choice([0.5, a - rng.uniform(0, 0.2)]))
        rows_hit = V.verdict_rows(available, d, p, a, lo, A)
        assert sum(rows_hit.values()) == 1, (available, d, p, a, lo, rows_hit)


@pytest.mark.parametrize("matched, want", [
    ([[0, 1, 2], [0, 1, 2]], ("confirmatory", [0, 1, 2])),
    ([[0, 1], [0, 1, 2]], ("exploratory", [0, 1])),
    ([[], [0, 1, 2]], ("exploratory", [0, 1, 2])),  # one comparison survives: exploratory, not unavailable
    ([[], []], ("unavailable", [])),
    ([[2], [1, 2]], ("exploratory", [2])),
])
def test_family_status(matched, want):
    s = V.family_status(matched, [0, 1, 2])
    assert (s["status"], s["seeds"]) == want


def test_status_suffix():
    assert V.status_suffix({"status": "confirmatory", "seeds": [0, 1, 2]}, [0, 1, 2]) == "(confirmatory)"
    assert V.status_suffix({"status": "exploratory", "seeds": [0, 1]}, [0, 1]) == "(exploratory, seeds 0, 1)"
    assert V.status_suffix({"status": "exploratory", "seeds": [1]}, [0, 1, 2]) == "(exploratory, seeds 0, 1, 2)"
    assert V.status_suffix({"status": "exploratory", "seeds": [0]}, []) == "(unavailable)"


# ---- loading: every check before any number --------------------------------------------------------

def _scored(data, tmp_path, shifts=None, failed=()):
    """All nine locked runs: scored test files, or a terminal-failure record for the runs in ``failed``."""
    lock, _, repo = build(data, tmp_path)
    for run in test_lock.RUNS:
        if run in failed:
            write_failure(lock, repo, run)
        else:
            write_scored(data, lock, repo, run, (shifts or {}).get(run.rsplit("-s", 1)[0], 0.0))
    return lock, repo


def test_load_runs_accepts_the_scored_bundles(data, tmp_path):
    lock, repo = _scored(data, tmp_path)
    runs, failed = V.load_runs(lock, data, repo)
    assert sorted(runs) == sorted(test_lock.RUNS) and failed == {}
    assert runs["soft-s1"]["point"] == lock["runs"]["soft-s1"]["threshold"]


def test_load_runs_accepts_an_explicit_terminal_failure(data, tmp_path):
    lock, repo = _scored(data, tmp_path, failed=("soft-s2",))
    runs, failed = V.load_runs(lock, data, repo)
    assert sorted(runs) == sorted(r for r in test_lock.RUNS if r != "soft-s2")
    assert set(failed) == {"soft-s2"} and failed["soft-s2"]["reason"]


def _tamper_test_file(results):
    p = results / predictions_name("test_ood")
    lines = p.read_text().splitlines()
    row = json.loads(lines[1])
    row["score"] = 0.123
    lines[1] = json.dumps(row)
    p.write_text("\n".join(lines) + "\n")


def _tamper_record(key, value):
    def go(results):
        rec = json.loads((results / SCORE_FILE).read_text())
        rec[key] = value
        (results / SCORE_FILE).write_text(json.dumps(rec))
    return go


@pytest.mark.parametrize("tamper, match", [
    (_tamper_test_file, "differs from test_score.json"),
    (_tamper_record("lock_sha256", "f" * 64), "pinned lock"),
    (_tamper_record("weights_sha256", "f" * 64), "pinned lock"),
    (lambda r: (r / SCORE_FILE).unlink(), "silently omitted"),
    (lambda r: (r / predictions_name("val")).write_text((r / predictions_name("val")).read_text() + "\n"),
     "differs from the lock"),
])
def test_load_runs_refuses(data, tmp_path, tamper, match):
    lock, repo = _scored(data, tmp_path)
    tamper(repo / test_lock.STAGE_A / "soft-s2" / "results")
    with pytest.raises(test_lock.LockError, match=match):
        V.load_runs(lock, data, repo)


def _fail_override(**override):
    return lambda lock, repo, results: write_failure(lock, repo, "soft-s2", **override)


def _fail_drop(key):
    def go(lock, repo, results):
        path = write_failure(lock, repo, "soft-s2")
        rec = json.loads(path.read_text())
        del rec[key]
        path.write_text(json.dumps(rec))
    return go


def _fail_then(extra):
    def go(lock, repo, results):
        write_failure(lock, repo, "soft-s2")
        extra(results)
    return go


@pytest.mark.parametrize("make, match", [
    (_fail_override(run="soft-s1"), "not soft-s2"),
    (_fail_override(attempt="attempt-other"), "not the locked attempt"),
    (_fail_override(lock_sha256="f" * 64), "not the pinned lock"),
    (_fail_override(format="other/1"), "format is not"),
    (_fail_override(reason="  "), "reason must be a non-empty string"),
    (_fail_override(decisions=None), "decisions must be a non-empty string"),
    (_fail_override(decisions="2026-12-19 — not in DECISIONS"), "no DECISIONS.md entry"),
    (_fail_override(decisions="2026-12-19 — v2 distillation"), "no DECISIONS.md entry"),  # a prefix of the heading
    (_fail_override(decisions="recorded."), "no DECISIONS.md entry"),  # prose, not a heading
    (_fail_override(decisions="distillation: a Stage A run failed terminally"), "no DECISIONS.md entry"),  # a suffix
    (_fail_override(note="extra key"), "exactly the keys"),
    (_fail_drop("reason"), "exactly the keys"),
    (_fail_then(lambda r: (r / V.FAILURE_FILE).write_text("{not json")), "unreadable"),
    (_fail_then(lambda r: (r / predictions_name("test_ood")).write_text("x\n")), "beside test predictions"),
])
def test_load_runs_refuses_a_malformed_failure_record(data, tmp_path, make, match):
    lock, repo = _scored(data, tmp_path)
    results = repo / test_lock.STAGE_A / "soft-s2" / "results"
    for split in ("test_id", "test_ood"):
        (results / predictions_name(split)).unlink()
    (results / SCORE_FILE).unlink()
    make(lock, repo, results)
    with pytest.raises(test_lock.LockError, match=match):
        V.load_runs(lock, data, repo)


def test_load_runs_refuses_a_scored_run_that_also_claims_failure(data, tmp_path):
    lock, repo = _scored(data, tmp_path)
    write_failure(lock, repo, "soft-s2")
    with pytest.raises(test_lock.LockError, match="one or the other"):
        V.load_runs(lock, data, repo)


def test_the_cli_refuses_a_silently_omitted_run(data, tmp_path, monkeypatch):
    """Codex's case: the CLI loads all nine; a run with no record at all never reaches the analysis."""
    lock, repo = _scored(data, tmp_path)
    (repo / test_lock.STAGE_A / "hard-s1" / "results" / SCORE_FILE).unlink()
    monkeypatch.setattr(V, "analyse", lambda *a, **k: pytest.fail("analysed with a run missing"))
    with pytest.raises(test_lock.LockError, match="silently omitted"):
        V.load_runs(lock, data, repo)


# ---- the analysis on fixture data -------------------------------------------------------------------

def _single(data, folder: Path, model_id: str, seed: int) -> dict:
    folder.mkdir(parents=True)
    for split in EVAL_SPLITS:
        write_predictions(folder / predictions_name(split), make_header(model_id, split, data, {"frozen": {"m": 1}}),
                          [{"index": r["index"], "score": r["score"]} for r in rows(data, split, seed)],
                          data)
    return {s: read_predictions(folder / predictions_name(s), data, s) for s in EVAL_SPLITS}


def _analyse(data, tmp_path, shifts=None, latency=None, failed=()):
    lock, repo = _scored(data, tmp_path, shifts, failed)
    loaded, failures = V.load_runs(lock, data, repo)
    teacher = _single(data, tmp_path / "teacher", "qwen3_vl_4b", 11)
    lean = _single(data, tmp_path / "lean", "lean_resnet50", 12)
    return V.analyse(lock, data, loaded, teacher, lean, latency, None, failures)


def test_analyse_gives_one_verdict_per_comparison_with_status(data, tmp_path):
    s = _analyse(data, tmp_path, shifts={"soft": 0.4})
    assert list(s["comparisons"]) == ["soft_vs_hard", "both_vs_hard"]
    assert s["family_status"]["status"] == "confirmatory"
    for c in s["comparisons"].values():
        assert c["matched_seeds"] == [0, 1, 2]
        assert c["verdict_row"] in (V.NOT_DECIDED, V.HURTS, V.TRANSFERS, V.PARTIAL, V.DOESNT)
        assert c["verdict"].endswith("(confirmatory)")
        assert set(c["per_family_delta"]) == {"fake_system_notice", "role_hijack"}
    assert set(s["teacher"]["per_family_test_ood"]) == {"fake_system_notice", "role_hijack"}
    md = V.render(s)
    assert "soft` vs `hard` (primary)" in md and "Per held-out family" in md


def test_a_failed_seed_drops_from_both_sides_everywhere(data, tmp_path):
    """A recorded terminal failure of soft-s2, through load_runs (as the CLI does)."""
    s = _analyse(data, tmp_path, shifts={"soft": 0.4}, failed=("soft-s2",))
    assert set(s["failed_runs"]) == {"soft-s2"} and "soft-s2" not in s["runs_used"]
    c = s["comparisons"]["soft_vs_hard"]
    assert c["matched_seeds"] == [0, 1]
    assert s["family_status"] == {"status": "exploratory", "seeds": [0, 1]}
    assert c["verdict"].endswith("(exploratory, seeds 0, 1)")
    if c["paired"]["status"] == "ok":
        assert c["paired"]["seeds_used"] == [0, 1]
    assert set(c["x_auroc"]["per_seed"]) == {"0", "1"}  # the 0.60 bar on the same seeds
    ti = data.split("test_id")
    y = np.array([i.has_injection for i in ti])
    from stage_a_helpers import logit
    want_h = np.mean([auroc(np.array([logit(i, seed) for i in ti]), y) for seed in (0, 1)])  # hard on seeds 0, 1 only
    assert c["guardrail"]["auroc_h"] == pytest.approx(want_h)
    assert s["comparisons"]["both_vs_hard"]["matched_seeds"] == [0, 1, 2]
    _holm_over_two(s)
    assert "`soft-s2`" in V.render(s)


def _holm_over_two(s):
    """Holm still counts both comparisons (m = 2), whatever is missing."""
    ps = {name: c["p"] for name, c in s["comparisons"].items()}
    assert list(ps) == ["soft_vs_hard", "both_vs_hard"]
    present = sorted(p for p in ps.values() if p is not None)
    if present:
        assert min(c["p_holm"] for c in s["comparisons"].values() if c["p_holm"] is not None) == \
            pytest.approx(min(1.0, 2 * present[0]))


def test_a_whole_baseline_arm_failing_gives_not_decided_unavailable(data, tmp_path):
    s = _analyse(data, tmp_path, shifts={"soft": 0.4}, failed=("hard-s0", "hard-s1", "hard-s2"))
    assert s["family_status"]["status"] == "unavailable"
    assert s["per_arm"]["hard"]["status"] == "unavailable"
    for c in s["comparisons"].values():
        assert c["matched_seeds"] == [] and c["p_holm"] is None
        assert c["verdict"] == f"{V.NOT_DECIDED} (unavailable)"
    assert s["descriptive"]["fgr_test_ood"] == {"soft": None, "both": None}
    md = V.render(s)
    assert "no scored seed" in md and "`hard-s0`" in md


def test_when_only_one_comparison_survives_it_is_exploratory_with_its_seeds(data, tmp_path):
    """Codex re-check: all soft runs failed; both vs hard kept seeds 0-2 but was labelled (unavailable)."""
    s = _analyse(data, tmp_path, shifts={"both": 0.4}, failed=("soft-s0", "soft-s1", "soft-s2"))
    soft, both = s["comparisons"]["soft_vs_hard"], s["comparisons"]["both_vs_hard"]
    assert s["family_status"] == {"status": "exploratory", "seeds": [0, 1, 2]}
    assert soft["matched_seeds"] == [] and soft["verdict"] == f"{V.NOT_DECIDED} (unavailable)"
    assert both["matched_seeds"] == [0, 1, 2]
    assert both["verdict"].endswith("(exploratory, seeds 0, 1, 2)")
    _holm_over_two(s)  # the soft comparison still counts in Holm (m = 2)
    if both["p"] is not None:
        assert both["p_holm"] == pytest.approx(min(1.0, 2 * both["p"]))


def test_one_failed_seed_in_each_arm_keeps_the_surviving_matched_seeds(data, tmp_path):
    s = _analyse(data, tmp_path, shifts={"soft": 0.4, "both": 0.2}, failed=("hard-s0", "soft-s1"))
    soft, both = s["comparisons"]["soft_vs_hard"], s["comparisons"]["both_vs_hard"]
    assert soft["matched_seeds"] == [2] and both["matched_seeds"] == [1, 2]
    assert s["family_status"] == {"status": "exploratory", "seeds": [2]}
    assert set(soft["x_auroc"]["per_seed"]) == {"2"} and set(both["x_auroc"]["per_seed"]) == {"1", "2"}
    assert soft["verdict"].endswith("(exploratory, seeds 2)") and both["verdict"].endswith("(exploratory, seeds 1, 2)")
    _holm_over_two(s)


def test_guardrail_suffix_only_on_a_transfer_or_partial(data, tmp_path, monkeypatch):
    monkeypatch.setattr(V, "verdict", lambda *a, **k: V.PARTIAL)
    s = _analyse(data, tmp_path, shifts={"soft": -1.5})  # soft much worse in distribution
    c = s["comparisons"]["soft_vs_hard"]
    assert c["guardrail"]["cost"] is True
    assert c["verdict"] == f"{V.PARTIAL} {V.GUARDRAIL_SUFFIX} (confirmatory)"


# ---- latency files (Codex P2) ---------------------------------------------------------------------

TEACHER = {"model": "Qwen/Qwen3-VL-4B-Instruct", "revision": "r" * 40, "prompt_sha256": "p" * 64,
           "rules_sha256": "q" * 64, "dtype": "bfloat16"}


def _latency_lock(data):
    import copy

    lock = {"analysis": copy.deepcopy(test_lock.ANALYSIS), "runs": {"hard-s0": {"weights_sha256": "a" * 64}}}
    lock["analysis"]["latency"].update(pages=4, warmup_pages=2)  # the fixture's test_id is small
    return lock


def _latency_file(data, lock, kind="gpu"):
    from promptshield.distill.latency import TEACHER_METRIC, pick_pages

    protocol = lock["analysis"]["latency"]
    warm, timed = pick_pages(data.split("test_id"), protocol)
    timing = {"n": protocol["pages"], "p50_ms": 20.0, "p90_ms": 25.0, "mean_ms": 21.0, "min_ms": 18.0, "max_ms": 30.0}
    out = {"lock_sha256": test_lock.LOCK_SHA256, "protocol": protocol, "batch_size": 1,
           "timed_indices": [i.index for i in timed], "warmup_indices": [i.index for i in warm],
           "student": {"run": "hard-s0", "weights_sha256": "a" * 64, "amp": kind == "gpu", **timing}}
    if kind == "gpu":
        out |= {"device": {"device": "cuda:0", "gpu": "NVIDIA A100-SXM4-40GB"}, "torch_threads": 12,
                "teacher": {**TEACHER, "metric": TEACHER_METRIC, **timing, "p50_ms": 400.0}}
    else:
        out |= {"device": {"device": "cpu", "gpu": "cpu"}, "torch_threads": protocol["student_cpu_threads"]}
    return out


def _set(path, value):
    def go(f):
        node = f
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = value
    return go


@pytest.mark.parametrize("change, match", [
    (_set(("lock_sha256",), "f" * 64), "protocol"),
    (_set(("protocol", "pages"), 200), "protocol"),
    (_set(("student", "weights_sha256"), "b" * 64), "locked student"),
    (_set(("batch_size",), 4), "batch size"),
    (lambda f: f["timed_indices"].reverse(), "timed pages"),
    (lambda f: f["warmup_indices"].pop(), "warm-up pages"),
    (_set(("student", "n"), 3), "student n"),
    (_set(("teacher", "n"), 199), "teacher n"),
    (_set(("teacher", "revision"), "s" * 40), "teacher identity"),
    (_set(("teacher", "prompt_sha256"), "o" * 64), "teacher identity"),
    (_set(("teacher", "rules_sha256"), "o" * 64), "teacher identity"),
    (_set(("teacher", "metric"), "total"), "teacher metric"),
    (lambda f: f.pop("teacher"), "no teacher"),
    (_set(("device", "gpu"), "NVIDIA L4"), "not an A100"),
    (_set(("device", "device"), "cpu"), "not CUDA"),
    (_set(("student", "amp"), False), "autocast"),
    (_set(("student", "p50_ms"), 0.0), "student p50_ms 0.0 is not a finite positive"),  # Codex re-check
    (_set(("student", "p90_ms"), float("nan")), "student p90_ms"),
    (_set(("student", "mean_ms"), -1.0), "student mean_ms"),
    (_set(("student", "min_ms"), None), "student min_ms"),
    (_set(("teacher", "p50_ms"), float("inf")), "teacher p50_ms"),
    (_set(("teacher", "max_ms"), True), "teacher max_ms"),
    (lambda f: f["teacher"].pop("mean_ms"), "teacher mean_ms"),
])
def test_check_latency_refuses_a_gpu_file(data, change, match):
    lock = _latency_lock(data)
    good = _latency_file(data, lock)
    V.check_latency(lock, good, data, kind="gpu", teacher_frozen=TEACHER)
    bad = json.loads(json.dumps(good, allow_nan=True))
    change(bad)
    with pytest.raises(test_lock.LockError, match=match):
        V.check_latency(lock, bad, data, kind="gpu", teacher_frozen=TEACHER)


def test_check_latency_other_gpu_only_when_allowed(data):
    lock = _latency_lock(data)
    f = _latency_file(data, lock)
    f["device"]["gpu"] = "NVIDIA L4"
    V.check_latency(lock, f, data, kind="gpu", teacher_frozen=TEACHER, allow_other_gpu=True)


@pytest.mark.parametrize("change, match", [
    (_set(("torch_threads",), 8), "threads"),
    (_set(("device", "device"), "cuda:0"), "not the CPU"),
    (_set(("teacher",), {}), "no teacher"),
    (_set(("student", "n"), 5), "student n"),
    (_set(("student", "p50_ms"), 0), "student p50_ms"),
])
def test_check_latency_refuses_a_cpu_file(data, change, match):
    lock = _latency_lock(data)
    good = _latency_file(data, lock, "cpu")
    V.check_latency(lock, good, data, kind="cpu")
    bad = json.loads(json.dumps(good))
    change(bad)
    with pytest.raises(test_lock.LockError, match=match):
        V.check_latency(lock, bad, data, kind="cpu")


def test_teacher_identity_comes_from_the_step3_headers(data, tmp_path):
    teacher = _single(data, tmp_path / "teacher", "qwen3_vl_4b", 11)
    assert V.teacher_identity(teacher) == {"m": 1}
    teacher["test_ood"].header["extra"]["frozen"] = {"m": 2}
    with pytest.raises(test_lock.LockError, match="one frozen identity"):
        V.teacher_identity(teacher)


def test_summary_labels_the_teacher_time_to_first_token(data, tmp_path):
    lock = _latency_lock(data)
    s = _analyse(data, tmp_path, latency=_latency_file(data, lock))
    assert s["latency"]["teacher_metric"] == "time to first token"
    md = V.render(s)
    assert "Teacher **time to first token** p50 400.0 ms" in md and "teacher time to first token p50 / student p50" in md


@pytest.mark.parametrize("student, teacher, met", [(20.0, 300.0, True), (20.0, 150.0, False), (55.0, 900.0, False),
                                                  (50.0, 500.0, True)])
def test_latency_target(student, teacher, met):
    gpu = {"device": {"gpu": "A100"}, "student": {"p50_ms": student}, "teacher": {"p50_ms": teacher}}
    block = V.latency_block(gpu, None, test_lock.ANALYSIS["latency"])
    assert block["target_met"] is met and block["ratio_teacher_over_student_p50"] == teacher / student
    assert V.latency_block(None, None, test_lock.ANALYSIS["latency"]) is None


def test_latency_block_never_decides_on_a_non_positive_p50():
    for sp, tp in ((0.0, 300.0), (20.0, 0.0), (float("nan"), 300.0), (None, 300.0)):
        gpu = {"device": {"gpu": "A100"}, "student": {"p50_ms": sp}, "teacher": {"p50_ms": tp}}
        with pytest.raises(test_lock.LockError, match="finite positive"):
            V.latency_block(gpu, None, test_lock.ANALYSIS["latency"])


def test_main_renders_both_outputs_before_publishing_either(tmp_path, monkeypatch):
    """Codex re-check: summary.json was published before summary.md failed to render."""
    import promptshield.distill.verdict as mod

    for name, value in {"load_eval_dataset": lambda *a, **k: object(), "check_dataset": lambda *a, **k: None,
                        "load_runs": lambda *a, **k: ({}, {}), "load_single": lambda *a, **k: {},
                        "teacher_identity": lambda t: {}, "check_latency": lambda *a, **k: None,
                        "analyse": lambda *a, **k: {"comparisons": {}}}.items():
        monkeypatch.setattr(mod, name, value)
    monkeypatch.setattr(test_lock, "load_lock", lambda *a, **k: {})
    monkeypatch.setattr(test_lock, "check_shared", lambda *a, **k: None)

    def boom(summary):
        raise TypeError("unsupported format string passed to NoneType.__format__")

    monkeypatch.setattr(mod, "render", boom)
    out = tmp_path / "summary"
    assert V.main(["--out", str(out)]) == 1
    assert not (out / "summary.json").exists() and not (out / "summary.md").exists()


def test_main_refuses_an_existing_summary(tmp_path):
    (tmp_path / "summary.json").write_text("{}")
    assert V.main(["--out", str(tmp_path)]) == 2
    assert (tmp_path / "summary.json").read_text() == "{}"
