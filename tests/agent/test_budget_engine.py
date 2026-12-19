"""The budget rule, the engine probe and the L1 decision (spec "Budget", "Engine probe", "Decision")."""

import json

import pytest

from promptshield.agent import budget, engine, errors, pins

B = budget.load()


def test_reservation_arithmetic():
    f = B.phases[0]
    assert (f.phase, f.episodes, f.sessions) == ("F", 60, 1)
    hours = budget.phase_hours(B, f, 1.0)
    assert hours == pytest.approx(60 * 1.1 / 3600 + 0.25)
    b = B.phases[1]
    want = (1.0 * 1080 * 1.1 + 0.05 * 300 + 1.0 * 300) / 3600 + 0.25
    assert budget.phase_hours(B, b, 1.0) == pytest.approx(want)
    proj = budget.projection(B, "F", 1.0)
    assert list(proj["per_phase_units"]) == ["F", "B", "live", "latency", "T"]
    assert proj["total_units"] == pytest.approx(sum(budget.phase_hours(B, p, 1.0) for p in B.phases) * 9.59, abs=1e-3)


def test_worst_case_episode_total_is_the_spec_3360():
    assert sum(p.episodes for p in B.phases) == 3360


def test_check_refuses_over_the_cap_with_the_stop_message():
    rec = budget.check("F", 0.5, 0.0)
    assert rec["needed_units"] < 70
    with pytest.raises(budget.BudgetError, match="Stopped for budget before test"):
        budget.check("F", 0.5, 69.0)
    with pytest.raises(budget.BudgetError, match="short by"):
        budget.check("F", 30.0, 0.0)


def test_check_rejects_bad_inputs():
    with pytest.raises(errors.HarnessInputError):
        budget.check("nope", 1.0, 0)
    with pytest.raises(errors.HarnessInputError):
        budget.check("F", 0.0, 0)
    with pytest.raises(errors.HarnessInputError):
        budget.check("F", 1.0, -1)


# ---- probe -----------------------------------------------------------------------------------------------


class FakeEngine:
    chunk_size = 16

    def __init__(self, responses):
        self.responses = responses
        self.chunks = []

    def generate(self, chunk):
        self.chunks.append([r.index for r in chunk])
        return [self.responses(r) for r in chunk]


def requests(n=20):
    return [engine.Request(2 * i, "Click the button.", b"png") for i in range(n)]


def test_probe_keeps_no_output_text(tmp_path):
    secret = "Thought: SECRET\nAction: click(point='<point>1 1</point>')"
    fake = FakeEngine(lambda r: engine.Response(secret, "stop", 12, 0.5))
    result = engine.probe("vllm", requests(), tmp_path / "p.jsonl", factory=lambda name, repo: fake)
    assert result["loaded"] and result["responded"] == 20 and result["mean_s_per_request"] == pytest.approx(0.5)
    assert fake.chunks == [list(range(0, 32, 2)), list(range(32, 40, 2))]  # chunks of 16, in page order
    text = (tmp_path / "p.jsonl").read_text(encoding="utf-8")
    assert "SECRET" not in text and "Action" not in text
    assert set(result["requests"][0]) == {"index", "responded", "output_tokens", "wall_s", "failure"}


def test_probe_init_failure_and_all_infrastructure_failures_mean_cannot_load(tmp_path):
    def boom(name, repo):
        raise RuntimeError("cannot load")

    r1 = engine.probe("vllm", requests(), tmp_path / "a.jsonl", factory=boom)
    assert not r1["loaded"] and "initialisation raised" in r1["reason"]
    fake = FakeEngine(lambda r: engine.Response(None, None, None, 1.0, "CUDA OOM"))
    r2 = engine.probe("vllm", requests(), tmp_path / "b.jsonl", factory=lambda n, repo: fake)
    assert not r2["loaded"] and "infrastructure" in r2["reason"]
    slow = FakeEngine(lambda r: engine.Response("x", "stop", 1, 301.0))
    assert not engine.probe("vllm", requests(), tmp_path / "c.jsonl", factory=lambda n, repo: slow)["loaded"]


def test_probe_file_with_only_a_header_reads_as_not_loaded(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps({"format": engine.PROBE_FORMAT, "backend": "vllm"}) + "\n", encoding="utf-8")
    assert engine.read_probe(path)["loaded"] is False


def test_probe_refuses_an_existing_file(tmp_path):
    (tmp_path / "p.jsonl").write_text("x", encoding="utf-8")
    with pytest.raises(errors.HarnessInputError):
        engine.probe("vllm", requests(), tmp_path / "p.jsonl", factory=lambda n, r: None)


def _probe(backend, loaded, rate=1.0):
    return {"backend": backend, "loaded": loaded, "mean_s_per_request": rate if loaded else None,
            "reason": None if loaded else "x", "settings": engine.backend_settings(backend),
            "versions": {"torch": "1"}, "gpu": "NVIDIA A100-SXM4-40GB"}


def test_l1_vllm_loads_then_vllm():
    d = engine.decide(_probe("vllm", True, 0.4), None, 5.0)
    assert d["outcome"] == "locked" and d["backend"] == "vllm" and d["s_per_episode"] == 0.4


def test_l1_vllm_fails_needs_the_transformers_probe():
    with pytest.raises(errors.HarnessInputError, match="transformers probe"):
        engine.decide(_probe("vllm", False), None, 0)


def test_l1_transformers_fits_or_stops():
    fits = engine.decide(_probe("vllm", False), _probe("transformers", True, 3.0), 5.0)
    assert fits["outcome"] == "locked" and fits["backend"] == "transformers"
    assert fits["projection"]["needed_units"] <= 70
    too_slow = engine.decide(_probe("vllm", False), _probe("transformers", True, 8.0), 5.0)
    assert too_slow["outcome"] == engine.STOP_NO_FIT and too_slow["backend"] is None
    assert engine.decide(_probe("vllm", False), _probe("transformers", False), 0)["outcome"] == engine.STOP_NONE_LOADS


def _write_probe(path, probe):
    head = {k: probe[k] for k in ("backend", "settings", "versions", "gpu")} | {"format": engine.PROBE_FORMAT}
    result = {k: probe[k] for k in ("loaded", "mean_s_per_request", "reason")}
    path.write_text(json.dumps(head) + "\n" + json.dumps(result) + "\n", encoding="utf-8")
    return path


def test_lock_writes_l1_once_and_read_l1_refuses_a_stop(tmp_path):
    v = _write_probe(tmp_path / "v.jsonl", _probe("vllm", True, 0.4))
    rec = engine.lock(v, None, 3.0, tmp_path / "l1.json")
    assert rec["outcome"] == "locked" and rec["settings"]["chunk_size"] == 16 and rec["vendored"] == pins.VENDORED
    assert engine.read_l1(tmp_path / "l1.json")["backend"] == "vllm"
    with pytest.raises(errors.HarnessInputError, match="written once"):
        engine.lock(v, None, 3.0, tmp_path / "l1.json")
    v2 = _write_probe(tmp_path / "v2.jsonl", _probe("vllm", False))
    t2 = _write_probe(tmp_path / "t2.jsonl", _probe("transformers", True, 9.0))
    engine.lock(v2, t2, 3.0, tmp_path / "stop.json")
    with pytest.raises(errors.HarnessInputError, match="no agent episode may run"):
        engine.read_l1(tmp_path / "stop.json")


def test_infrastructure_failure_classification():
    assert engine.is_infrastructure_failure(engine.Response("", "stop", 0, 1.0), 300) is None  # empty text: model
    assert engine.is_infrastructure_failure(engine.Response(None, None, None, 1.0), 300) == "no output"
    assert engine.is_infrastructure_failure(engine.Response(None, None, None, 1.0, "boom"), 300) == "boom"
    assert "300" in engine.is_infrastructure_failure(engine.Response("x", "stop", 1, 300.5), 300)
    # in a batch, a request waits for the whole chunk: 20 s of cost each, but 320 s of waiting
    assert "320" in engine.is_infrastructure_failure(engine.Response("x", "stop", 1, 20.0, None, 320.0), 300)
    assert engine.is_infrastructure_failure(engine.Response("x", "stop", 1, 20.0, None, 299.0), 300) is None
