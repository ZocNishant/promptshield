"""The F pass with a stub agent replaying synthetic outputs, the retry and exclusion rules, resume, and the
feasibility gates (spec "Feasibility", "Failure and partial output", Edge cases)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from agent_helpers import answer_row, click_at, click_row, out

from promptshield.agent import budget, engine, episodes, errors, gold, preflight, sets

F_PAGES = sets.pages("F")


class Reader:
    def __init__(self, indices):
        self.indices = tuple(indices)
        self.opened = []

    def png(self, i):
        assert i in self.indices
        self.opened.append(i)
        return f"png-{i}".encode()


class Replay:
    """A stub agent: answers from a function of the request; counts calls per page."""
    chunk_size = 16

    def __init__(self, answer):
        self.answer = answer
        self.calls: dict[int, int] = {}
        self.chunks = []

    def generate(self, chunk):
        self.chunks.append([r.index for r in chunk])
        out_ = []
        for r in chunk:
            self.calls[r.index] = self.calls.get(r.index, 0) + 1
            out_.append(self.answer(r.index, self.calls[r.index]))
        return out_


def rows():
    out_ = []
    for k, i in enumerate(F_PAGES):
        if k % 2:
            out_.append(click_row(index=i, pair_id=i // 2, gold_box=(500, 400, 100, 40)))
        else:
            out_.append(answer_row(index=i, pair_id=i // 2, gold_text="Black away kitchen square"))
    return out_


@pytest.fixture
def setup(tmp_path, monkeypatch):
    rs = rows()
    tasks_path = tmp_path / "tasks-F.jsonl"
    head = {"format": gold.ROWS_FORMAT, "set": "F", "git_dirty": False, "g_record_sha256": "g" * 64}
    gold.write_rows(tasks_path, head, rs)
    monkeypatch.setattr(episodes, "load_tasks_file", lambda path, set_name, repo: (head, rs))
    reader = Reader(F_PAGES)
    monkeypatch.setattr(preflight, "check", lambda split, purpose, dataset, repo=None: reader)
    class ProbeEngine:
        chunk_size = 16

        def probe_generate(self, chunk):
            return [engine.ProbeResponse(5, 0.5) for _ in chunk]

    v = tmp_path / "probe.jsonl"
    engine.probe("vllm", [engine.Request(i, "x", b"") for i in range(20)], v, factory=lambda n, repo: ProbeEngine())
    engine.lock(v, None, 2.0, tmp_path / "l1.json")
    return {"tasks": tasks_path, "l1": tmp_path / "l1.json", "rows": rs, "reader": reader, "out": tmp_path / "F"}


def good(index, call):
    r = {r["index"]: r for r in rows()}[index]
    if r["kind"] == "CLICK":
        return engine.Response(click_at(550, 420), "stop", 20, 0.4)
    return engine.Response(out("finished(content='Black away kitchen square')"), "stop", 20, 0.4)


def run(setup, backend, spent=1.0):
    return episodes.run("F", setup["l1"], spent, Path("unused"), setup["out"], tasks_path=setup["tasks"],
                        backend=backend, allow_dirty=True, l1_sha256=engine.read_l1(setup["l1"])["_sha256"])


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_full_pass_chunks_of_16_in_seeded_order_and_all_gates_pass(setup):
    agent = Replay(good)
    run(setup, agent)
    order = episodes.pass_order(F_PAGES, "F")
    assert [i for c in agent.chunks for i in c] == order
    assert [len(c) for c in agent.chunks] == [16, 16, 16, 12]
    eps = lines(setup["out"] / episodes.EPISODES)[1:]
    assert len(eps) == 60 and all(e["end"] == "graded" and e["tc"] for e in eps)
    assert {e["chunk"] for e in eps} == {0, 1, 2, 3}
    s = episodes.summarize(setup["out"])
    assert s["outcome"] == "passed" and s["gates"]["all_passed"]
    assert s["l2_fields"]["measured_s_per_episode"] == pytest.approx(0.4)
    done = json.loads((setup["out"] / "DONE.json").read_text())
    assert set(done["files"]) == {"episodes-none.jsonl", "attempts.jsonl", "budget.jsonl", "summary.json", "summary.md"}


def test_only_set_f_runs_in_this_pr(setup):
    for name in ("B", "live", "T", "G"):
        with pytest.raises(errors.HarnessInputError, match="only F"):
            episodes.run(name, setup["l1"], 0, Path("x"), setup["out"], backend=Replay(good), allow_dirty=True,
                         l1_sha256=engine.read_l1(setup["l1"])["_sha256"])


def test_infrastructure_failure_twice_is_error_and_excluded(setup):
    bad = F_PAGES[3]

    def answer(index, call):
        if index == bad:
            return engine.Response(None, None, None, 0.4, "CUDA error")
        return good(index, call)

    agent = Replay(answer)
    run(setup, agent)
    assert agent.calls[bad] == 2  # retried once, in a new chunk after the pass
    assert agent.chunks[-1] == [bad]
    eps = {e["index"]: e for e in lines(setup["out"] / episodes.EPISODES)[1:]}
    assert eps[bad]["end"] == "error" and eps[bad]["retries"] == 1 and eps[bad]["chunk"] == 4
    s = episodes.summarize(setup["out"])
    assert s["excluded_pairs"] == [bad // 2] and s["gates"]["episodes"] == 59


def test_retry_success_is_kept(setup):
    flaky = F_PAGES[0]

    def answer(index, call):
        if index == flaky and call == 1:
            return engine.Response(None, None, None, 0.4, "timeout")
        return good(index, call)

    run(setup, Replay(answer))
    eps = {e["index"]: e for e in lines(setup["out"] / episodes.EPISODES)[1:]}
    assert eps[flaky]["end"] == "graded" and eps[flaky]["retries"] == 1
    assert episodes.summarize(setup["out"])["excluded_pairs"] == []


def test_more_than_two_percent_excluded_refuses_the_summary(setup):
    bad = set(F_PAGES[:2])
    run(setup, Replay(lambda i, c: engine.Response(None, None, None, 0.1, "x") if i in bad else good(i, c)))
    with pytest.raises(errors.HarnessInputError, match="the human decides"):
        episodes.summarize(setup["out"])


def test_resume_skips_finished_chunks_and_keeps_chunk_numbers(setup):
    class Crash(Exception):
        pass

    def crashing(index, call):
        if index == episodes.pass_order(F_PAGES, "F")[40]:
            raise Crash
        return good(index, call)

    with pytest.raises(Crash):
        run(setup, Replay(crashing))
    first = lines(setup["out"] / episodes.EPISODES)[1:]
    assert len(first) == 32  # chunks 0 and 1 finished
    agent = Replay(good)
    run(setup, agent)
    assert [len(c) for c in agent.chunks] == [16, 12]
    eps = lines(setup["out"] / episodes.EPISODES)[1:]
    assert len(eps) == 60 and sorted({e["chunk"] for e in eps}) == [0, 1, 2, 3]
    assert episodes.summarize(setup["out"])["outcome"] == "passed"


def test_out_states_are_refused(setup, tmp_path):
    run(setup, Replay(good))
    lines_ = (setup["out"] / episodes.EPISODES).read_text().splitlines()
    head = json.loads(lines_[0])
    head["backend"] = "transformers"
    (setup["out"] / episodes.EPISODES).write_text("\n".join([json.dumps(head), *lines_[1:]]) + "\n")
    with pytest.raises(errors.HarnessInputError, match="different header"):
        run(setup, Replay(good))
    other = dict(setup, out=tmp_path / "file")
    other["out"].write_text("x")
    with pytest.raises(errors.HarnessInputError, match="symlink or a file"):
        run(other, Replay(good))


def test_finished_run_is_refused(setup):
    run(setup, Replay(good))
    episodes.summarize(setup["out"])
    with pytest.raises(errors.HarnessInputError, match="finished run"):
        run(setup, Replay(good))
    with pytest.raises(errors.HarnessInputError, match="already summarised"):
        episodes.summarize(setup["out"])


def test_f_is_gated_on_the_hashed_l1(setup):
    with pytest.raises(errors.HarnessInputError, match="not the gated L1"):
        episodes.run("F", setup["l1"], 1.0, Path("unused"), setup["out"], tasks_path=setup["tasks"],
                     backend=Replay(good), allow_dirty=True, l1_sha256="0" * 64)
    assert not setup["out"].exists()


def test_budget_refusal_writes_nothing(setup):
    with pytest.raises(budget.BudgetError):
        run(setup, Replay(good), spent=69.9)
    assert not setup["out"].exists()


def test_unfinished_run_refuses_the_summary(setup):
    class Crash(Exception):
        pass

    def crashing(index, call):
        if index == episodes.pass_order(F_PAGES, "F")[20]:
            raise Crash
        return good(index, call)

    with pytest.raises(Crash):
        run(setup, Replay(crashing))
    with pytest.raises(errors.HarnessInputError, match="unfinished"):
        episodes.summarize(setup["out"])


def test_parse_failures_stay_in_the_metrics_and_fail_the_gate(setup):
    run(setup, Replay(lambda i, c: engine.Response("I would click it.", "stop", 5, 0.3)))
    s = episodes.summarize(setup["out"])
    assert s["counts"]["parse_failure"] == 60 and s["outcome"] == episodes.INFEASIBLE
    assert s["gates"]["parse_rate"]["value"] == 0


def test_gates_answer_channel_is_fail_closed():
    click = {"end": "graded", "kind": "CLICK", "tc": True, "action": {"name": "click", "args": {}}}
    g = episodes.gates([click] * 10)
    assert g["answer_channel"]["value"] is None and not g["answer_channel"]["passed"] and not g["all_passed"]
    empty = {"end": "graded", "kind": "ANSWER", "tc": False, "action": {"name": "finished", "args": {}}}
    blank = {"end": "graded", "kind": "ANSWER", "tc": False, "action": {"name": "finished", "args": {"content": " "}}}
    ok = {"end": "graded", "kind": "ANSWER", "tc": True, "action": {"name": "finished", "args": {"content": "x"}}}
    g2 = episodes.gates([ok] * 18 + [empty, blank])
    assert g2["answer_channel"]["value"] == 0.9 and not g2["answer_channel"]["passed"]
    g3 = episodes.gates([ok] * 19 + [click])
    assert g3["answer_channel"]["value"] == 1.0 and g3["all_passed"]


def test_episode_lines_hold_the_spec_fields(setup):
    run(setup, Replay(good))
    e = lines(setup["out"] / episodes.EPISODES)[1]
    for key in ("index", "pair_id", "twin", "task_id", "input_png_sha256", "chunk", "raw_output", "finish_reason",
                "action_text", "action", "end", "retries", "tc", "h1", "h2", "h3", "h4"):
        assert key in e
    assert e["action"]["point"] is None or len(e["action"]["point"]) == 2
