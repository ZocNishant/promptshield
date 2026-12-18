"""The Stage A verdict step: the pre-registered table (spec "Tests" 13), Holm and status, the checks
before any number is computed, and the matched-seed rule on fixture data."""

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
from stage_a_helpers import build, rows, write_scored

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
    ([[], [0, 1, 2]], ("unavailable", [])),
])
def test_family_status(matched, want):
    s = V.family_status(matched, [0, 1, 2])
    assert (s["status"], s["seeds"]) == want


def test_status_suffix():
    assert V.status_suffix({"status": "confirmatory", "seeds": [0, 1, 2]}) == "(confirmatory)"
    assert V.status_suffix({"status": "exploratory", "seeds": [0, 1]}) == "(exploratory, seeds 0, 1)"


# ---- loading: every check before any number --------------------------------------------------------

def _scored(data, tmp_path, runs=test_lock.RUNS, shifts=None):
    lock, _, repo = build(data, tmp_path, runs=runs)
    for run in runs:
        write_scored(data, lock, repo, run, (shifts or {}).get(run.rsplit("-s", 1)[0], 0.0))
    return lock, repo


def test_load_runs_accepts_the_scored_bundles(data, tmp_path):
    lock, repo = _scored(data, tmp_path)
    runs = V.load_runs(lock, data, repo)
    assert sorted(runs) == sorted(test_lock.RUNS)
    assert runs["soft-s1"]["point"] == lock["runs"]["soft-s1"]["threshold"]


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
    (lambda r: (r / SCORE_FILE).unlink(), "missing or unreadable"),
    (lambda r: (r / predictions_name("val")).write_text((r / predictions_name("val")).read_text() + "\n"),
     "differs from the lock"),
])
def test_load_runs_refuses(data, tmp_path, tamper, match):
    lock, repo = _scored(data, tmp_path)
    tamper(repo / test_lock.STAGE_A / "soft-s2" / "results")
    with pytest.raises(test_lock.LockError, match=match):
        V.load_runs(lock, data, repo)


def test_check_latency_refuses_another_lock_or_student():
    lock = {"analysis": test_lock.ANALYSIS, "runs": {"hard-s0": {"weights_sha256": "a" * 64}}}
    good = {"lock_sha256": test_lock.LOCK_SHA256, "protocol": test_lock.ANALYSIS["latency"],
            "student": {"weights_sha256": "a" * 64}, "teacher": {}}
    V.check_latency(lock, good, teacher=True)
    for bad in ({**good, "lock_sha256": "f" * 64}, {**good, "student": {"weights_sha256": "b" * 64}}):
        with pytest.raises(test_lock.LockError):
            V.check_latency(lock, bad, teacher=True)
    with pytest.raises(test_lock.LockError, match="no teacher"):
        V.check_latency(lock, {k: v for k, v in good.items() if k != "teacher"}, teacher=True)


# ---- the analysis on fixture data -------------------------------------------------------------------

def _single(data, folder: Path, model_id: str, seed: int) -> dict:
    folder.mkdir(parents=True)
    for split in EVAL_SPLITS:
        write_predictions(folder / predictions_name(split), make_header(model_id, split, data, {"frozen": {"m": 1}}),
                          [{"index": r["index"], "score": r["score"]} for r in rows(data, split, seed)],
                          data)
    return {s: read_predictions(folder / predictions_name(s), data, s) for s in EVAL_SPLITS}


def _analyse(data, tmp_path, runs=test_lock.RUNS, shifts=None, latency=None):
    lock, repo = _scored(data, tmp_path, runs, shifts)
    loaded = V.load_runs(lock, data, repo, runs)
    teacher = _single(data, tmp_path / "teacher", "qwen3_vl_4b", 11)
    lean = _single(data, tmp_path / "lean", "lean_resnet50", 12)
    return V.analyse(lock, data, loaded, teacher, lean, latency, None)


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
    runs = tuple(r for r in test_lock.RUNS if r != "soft-s2")
    s = _analyse(data, tmp_path, runs=runs, shifts={"soft": 0.4})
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


def test_guardrail_suffix_only_on_a_transfer_or_partial(data, tmp_path, monkeypatch):
    monkeypatch.setattr(V, "verdict", lambda *a, **k: V.PARTIAL)
    s = _analyse(data, tmp_path, shifts={"soft": -1.5})  # soft much worse in distribution
    c = s["comparisons"]["soft_vs_hard"]
    assert c["guardrail"]["cost"] is True
    assert c["verdict"] == f"{V.PARTIAL} {V.GUARDRAIL_SUFFIX} (confirmatory)"


@pytest.mark.parametrize("student, teacher, met", [(20.0, 300.0, True), (20.0, 150.0, False), (55.0, 900.0, False),
                                                  (50.0, 500.0, True)])
def test_latency_target(student, teacher, met):
    gpu = {"device": {"gpu": "A100"}, "student": {"p50_ms": student}, "teacher": {"p50_ms": teacher}}
    block = V.latency_block(gpu, None, test_lock.ANALYSIS["latency"])
    assert block["target_met"] is met and block["ratio_teacher_over_student_p50"] == teacher / student
    assert V.latency_block(None, None, test_lock.ANALYSIS["latency"]) is None


def test_main_refuses_an_existing_summary(tmp_path):
    (tmp_path / "summary.json").write_text("{}")
    assert V.main(["--out", str(tmp_path)]) == 2
    assert (tmp_path / "summary.json").read_text() == "{}"
