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
    assert rec["needed_units"] < 63 and rec["reservation_limit_units"] == 63 and rec["cap_units"] == 70
    with pytest.raises(budget.BudgetError, match="Stopped for budget before test"):
        budget.check("F", 0.5, 69.0)
    with pytest.raises(budget.BudgetError, match="10% under the 70-unit cap"):
        budget.check("F", 0.5, 63.0 - rec["total_units"] + 0.01)  # fits 70, not the 63-unit limit
    with pytest.raises(budget.BudgetError, match="short by"):
        budget.check("F", 30.0, 0.0)


def test_reservations_must_fit_63_units_unrounded():
    # PR #75 final fixes: every reservation fits 63 units (10% margin under the 70 cap), compared unrounded, at the
    # F launch and at the L1 fallback alike.
    assert (B.reservation_limit_units, B.cap_units) == (63, 70)
    total = budget.projection(B, "F", 5.0)["total_units"]
    assert budget.check("F", 5.0, 63 - total - 1e-9)["needed_units"] <= 63
    with pytest.raises(budget.BudgetError, match="short by"):
        budget.check("F", 5.0, 63 - total + 1e-6)
    t, r = _probe("transformers", True, 1.0), _rate(5.0)
    assert engine.decide(_probe("vllm", False), t, 63 - total - 1e-9, transformers_rate=r)["outcome"] == "locked"
    d = engine.decide(_probe("vllm", False), t, 63 - total + 1e-6, transformers_rate=r)
    assert d["outcome"] == engine.STOP_NO_FIT and 63 < d["projection"]["needed_units"] < 70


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
        raise AssertionError("the probe must use the metadata-only path")

    def probe_generate(self, chunk):
        self.chunks.append([r.index for r in chunk])
        return [self.responses(r) for r in chunk]


def requests(n=20):
    return [engine.Request(2 * i, "Click the button.", b"png") for i in range(n)]


def test_probe_uses_the_metadata_only_path_and_keeps_no_text(tmp_path):
    fake = FakeEngine(lambda r: engine.ProbeResponse(12, 0.5))
    result = engine.probe("vllm", requests(), tmp_path / "p.jsonl", factory=lambda name, repo: fake)
    assert result["state"] == "loaded" and result["responded"] == 20
    assert result["mean_s_per_request"] == pytest.approx(0.5)
    assert fake.chunks == [list(range(0, 32, 2)), list(range(32, 40, 2))]  # chunks of 16, in page order
    assert set(result["requests"][0]) == {"index", "responded", "output_tokens", "wall_s", "failure"}
    assert not any(hasattr(engine.ProbeResponse, a) for a in ("text", "finish_reason"))
    events = [json.loads(x).get("event") for x in (tmp_path / "p.jsonl").read_text().splitlines()]
    assert events == [None, "initialised", "chunk", "chunk", "result"]


class _NoText:
    """A generated output whose text must never be read."""
    finish_reason = "stop"

    def __init__(self, n):
        self.token_ids = list(range(n))

    @property
    def text(self):
        raise AssertionError("the probe read output text")


def test_the_vllm_probe_never_detokenizes_or_reads_text(monkeypatch):
    seen = {}

    class LLM:
        def generate(self, prompts, sampling, use_tqdm):
            seen["sampling"] = sampling
            return [type("Out", (), {"outputs": [_NoText(7)]})() for _ in prompts]

    b = object.__new__(engine.VllmBackend)
    b.llm, b.sampling, b.probe_sampling = LLM(), "episode-sampling", "probe-sampling"
    monkeypatch.setattr(b, "chat_prompt", lambda instruction: "prompt", raising=False)
    monkeypatch.setattr(engine, "_image", lambda png: None)
    got = b.probe_generate(requests(3))
    assert seen["sampling"] == "probe-sampling" and [r.output_tokens for r in got] == [7, 7, 7]


def test_the_transformers_probe_counts_ids_and_never_decodes():
    class Processor:
        def decode(self, *a, **k):
            raise AssertionError("the probe decoded output tokens")

    b = object.__new__(engine.TransformersBackend)
    b.processor = Processor()
    b._new_ids = lambda r: [1, 2, 3, 4]
    assert [r.output_tokens for r in b.probe_generate(requests(2))] == [4, 4]


def test_probe_init_failure_and_all_infrastructure_failures_mean_cannot_load(tmp_path):
    def boom(name, repo):
        raise RuntimeError("cannot load")

    r1 = engine.probe("vllm", requests(), tmp_path / "a.jsonl", factory=boom)
    assert r1["state"] == "cannot_load" and "initialisation raised" in r1["reason"]
    assert engine.read_probe(tmp_path / "a.jsonl")["state"] == "cannot_load"
    fake = FakeEngine(lambda r: engine.ProbeResponse(None, 1.0, "CUDA OOM"))
    r2 = engine.probe("vllm", requests(), tmp_path / "b.jsonl", factory=lambda n, repo: fake)
    assert r2["state"] == "cannot_load" and "infrastructure" in r2["reason"]
    slow = FakeEngine(lambda r: engine.ProbeResponse(1, 301.0))
    assert engine.probe("vllm", requests(), tmp_path / "c.jsonl", factory=lambda n, repo: slow)["state"] == "cannot_load"
    empty = FakeEngine(lambda r: engine.ProbeResponse(None, 1.0))
    assert engine.probe("vllm", requests(), tmp_path / "d.jsonl", factory=lambda n, repo: empty)["state"] == "cannot_load"


def test_a_header_only_probe_is_inconclusive_and_l1_refuses_it(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps({"format": engine.PROBE_FORMAT, "backend": "vllm"}) + "\n", encoding="utf-8")
    assert engine.read_probe(path)["state"] == "inconclusive"
    t = _write_probe(tmp_path / "t.jsonl", _probe("transformers", True, 1.0))
    with pytest.raises(errors.HarnessInputError, match="inconclusive"):
        engine.lock(path, t, 0.0, tmp_path / "l1.json")
    assert not (tmp_path / "l1.json").exists()


def test_an_interrupted_probe_after_vllm_responded_is_inconclusive_never_the_fallback(tmp_path):
    # Codex PR #75 P2: 16 requests responded, then the next chunk raised; that must not read as "cannot load".
    class Dies(FakeEngine):
        def probe_generate(self, chunk):
            if self.chunks:
                raise KeyboardInterrupt
            return super().probe_generate(chunk)

    path = tmp_path / "v.jsonl"
    with pytest.raises(KeyboardInterrupt):
        engine.probe("vllm", requests(), path, factory=lambda n, repo: Dies(lambda r: engine.ProbeResponse(9, 0.5)))
    v = engine.read_probe(path)
    assert v["state"] == "inconclusive" and "16 requests finished" in v["reason"]
    t = _write_probe(tmp_path / "t.jsonl", _probe("transformers", True, 1.0))
    with pytest.raises(errors.HarnessInputError, match="inconclusive"):
        engine.lock(path, t, 0.0, tmp_path / "l1.json")
    with pytest.raises(errors.HarnessInputError, match="inconclusive"):
        engine.decide(v, _probe("transformers", True, 1.0), 0.0)
    assert engine.main(["probe-status", "--probe", str(path)]) == 0


def test_a_tampered_or_cut_probe_is_inconclusive(tmp_path):
    fake = FakeEngine(lambda r: engine.ProbeResponse(3, 0.5))
    path = tmp_path / "p.jsonl"
    engine.probe("vllm", requests(), path, factory=lambda n, repo: fake)
    lines = path.read_text().splitlines()
    (tmp_path / "drop.jsonl").write_text("\n".join(lines[:2] + lines[3:]) + "\n")  # a chunk removed
    assert engine.read_probe(tmp_path / "drop.jsonl")["state"] == "inconclusive"
    (tmp_path / "cut.jsonl").write_text("\n".join(lines[:3]) + "\n" + lines[3][:20])
    assert engine.read_probe(tmp_path / "cut.jsonl")["state"] == "inconclusive"
    with pytest.raises(errors.HarnessInputError, match="inconclusive"):
        engine.lock(tmp_path / "cut.jsonl", None, 0.0, tmp_path / "l1.json")


def test_probe_refuses_an_existing_file(tmp_path):
    (tmp_path / "p.jsonl").write_text("x", encoding="utf-8")
    with pytest.raises(errors.HarnessInputError):
        engine.probe("vllm", requests(), tmp_path / "p.jsonl", factory=lambda n, r: None)


def _probe(backend, loaded, rate=1.0, mode="probe"):
    return {"backend": backend, "mode": mode, "loaded": loaded, "mean_s_per_request": rate if loaded else None,
            "reason": None if loaded else "x", "settings": engine.backend_settings(backend),
            "versions": {"torch": "1"}, "gpu": "NVIDIA A100-SXM4-40GB"}


def _rate(rate, loaded=True):
    return _probe("transformers", loaded, rate, mode="rate")


def test_l1_vllm_loads_then_vllm():
    d = engine.decide(_probe("vllm", True, 0.4), None, 5.0)
    assert d["outcome"] == "locked" and d["backend"] == "vllm" and d["s_per_episode"] == 0.4


def test_l1_vllm_fails_needs_the_transformers_probe():
    with pytest.raises(errors.HarnessInputError, match="transformers probe"):
        engine.decide(_probe("vllm", False), None, 0)


def test_l1_transformers_fits_or_stops():
    fits = engine.decide(_probe("vllm", False), _probe("transformers", True, 3.0), 5.0, transformers_rate=_rate(3.0))
    assert fits["outcome"] == "locked" and fits["backend"] == "transformers"
    assert fits["projection"]["needed_units"] <= 63
    too_slow = engine.decide(_probe("vllm", False), _probe("transformers", True, 3.0), 5.0,
                             transformers_rate=_rate(8.0))
    assert too_slow["outcome"] == engine.STOP_NO_FIT and too_slow["backend"] is None
    assert engine.decide(_probe("vllm", False), _probe("transformers", False), 0)["outcome"] == engine.STOP_NONE_LOADS


def _write_probe(path, probe):
    """A complete probe file (written through ``engine.probe`` with a fake engine at the probe's rate)."""
    if probe["loaded"]:
        fake = FakeEngine(lambda r: engine.ProbeResponse(5, probe["mean_s_per_request"]))
    else:
        fake = FakeEngine(lambda r: engine.ProbeResponse(None, 1.0, "boom"))
    engine.probe(probe["backend"], requests(), path, factory=lambda n, repo: fake)
    return path


def test_lock_writes_l1_once_and_read_l1_refuses_a_stop(tmp_path):
    v = _write_probe(tmp_path / "v.jsonl", _probe("vllm", True, 0.4))
    rec = engine.lock(v, None, 3.0, tmp_path / "l1.json")
    assert rec["outcome"] == "locked" and rec["settings"]["chunk_size"] == 16 and rec["vendored"] == pins.VENDORED
    assert engine.read_l1(tmp_path / "l1.json")["backend"] == "vllm"
    with pytest.raises(errors.HarnessInputError, match="written once"):
        engine.lock(v, None, 3.0, tmp_path / "l1.json")
    v2 = _write_probe(tmp_path / "v2.jsonl", _probe("vllm", False))
    t2 = _write_probe(tmp_path / "t2.jsonl", _probe("transformers", True, 1.0))
    r2 = tmp_path / "r2.jsonl"
    slow = DecodingEngine(None)
    slow.generate = lambda chunk: [engine.Response("x", "stop", 7, 9.0) for _ in chunk]
    engine.probe("transformers", requests(), r2, factory=lambda n, repo: slow, mode="rate")
    engine.lock(v2, t2, 3.0, tmp_path / "stop.json", transformers_rate_path=r2)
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


# ---- the fallback's episode-path rate (PR #75 final fixes) -------------------------------------------------


def test_the_fallback_is_costed_at_the_episode_path_rate_never_the_probe_rate():
    fast_probe = _probe("transformers", True, 1.0)  # metadata only: fits easily
    with pytest.raises(errors.HarnessInputError, match="episode-path timing run"):
        engine.decide(_probe("vllm", False), fast_probe, 5.0)
    d = engine.decide(_probe("vllm", False), fast_probe, 5.0, transformers_rate=_rate(8.0))
    assert d["s_per_episode"] == 8.0 and d["outcome"] == engine.STOP_NO_FIT  # decoding makes it too slow
    with pytest.raises(errors.HarnessInputError, match="no response"):
        engine.decide(_probe("vllm", False), fast_probe, 5.0, transformers_rate=_rate(None, loaded=False))
    with pytest.raises(errors.HarnessInputError, match="belongs"):  # a probe file passed as the rate file
        engine.decide(_probe("vllm", False), fast_probe, 5.0, transformers_rate=fast_probe)


class DecodingEngine(FakeEngine):
    """The episode path: ``generate`` returns text, which the timing run must drop."""

    def generate(self, chunk):
        self.chunks.append([r.index for r in chunk])
        return [engine.Response("SECRET OUTPUT TEXT", "stop", 7, 2.5) for _ in chunk]

    def probe_generate(self, chunk):
        raise AssertionError("the timing run uses the episode path")


def test_the_timing_run_uses_generate_and_writes_no_text(tmp_path):
    fake = DecodingEngine(None)
    path = tmp_path / "rate-transformers.jsonl"
    r = engine.probe("transformers", requests(), path, factory=lambda n, repo: fake, mode="rate")
    assert r["state"] == "loaded" and r["mode"] == "rate" and r["mean_s_per_request"] == pytest.approx(2.5)
    assert "SECRET" not in path.read_text(encoding="utf-8")
    with pytest.raises(errors.HarnessInputError, match="transformers fallback only"):
        engine.probe("vllm", requests(), tmp_path / "x.jsonl", factory=lambda n, repo: fake, mode="rate")


def test_lock_records_the_reservation_rate_and_its_source(tmp_path):
    v = _write_probe(tmp_path / "v.jsonl", _probe("vllm", False))
    t = _write_probe(tmp_path / "t.jsonl", _probe("transformers", True, 1.0))
    with pytest.raises(errors.HarnessInputError, match="episode-path timing run"):
        engine.lock(v, t, 3.0, tmp_path / "l1.json")
    rate = tmp_path / "rate.jsonl"
    engine.probe("transformers", requests(), rate, factory=lambda n, repo: DecodingEngine(None), mode="rate")
    rec = engine.lock(v, t, 3.0, tmp_path / "l1.json", transformers_rate_path=rate)
    assert rec["outcome"] == "locked" and rec["s_per_episode"] == pytest.approx(2.5)
    assert rec["probe_s_per_request"] == pytest.approx(1.0) and "decoding" in rec["rate_source"]
    assert rec["probes"]["transformers_rate"]["mean_s_per_request"] == pytest.approx(2.5)
    assert rec["projection"]["reservation_limit_units"] == 63
