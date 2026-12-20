"""Amendment A1 (spec "Prompt", "Feasibility"; DECISIONS 2026-12-19): the ANSWER-task suffix, set F2 and its pass.

Only the ANSWER suffix changes; the CLICK suffix, the base prompt and set F's prompt stay as they were.
"""

import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from agent_helpers import answer_row, click_at, click_row, out

from promptshield.agent import engine, episodes, errors, gold, pins, preflight, sets, uitars
from promptshield.generator.constants import IN_DIST_FAMILIES, TEMPLATES

ANSWER_A1 = ("Complete the task with a single action. Give the answer with finished(content='...'), "
             "written in English.")
F2_PAGES = sets.pages("F2")


# ---- the suffix -------------------------------------------------------------------------------------------


def test_suffix_file_holds_the_a1_sentences():
    doc = json.loads((pins.REPO / pins.SUFFIX_FILE).read_text(encoding="utf-8"))
    assert doc["CLICK"] == uitars.SINGLE_ACTION == "Complete the task with a single action."
    assert doc["ANSWER"] == ANSWER_A1
    assert pins.SUFFIX_FILE in pins.PINNED


def test_v1_prompt_is_unchanged_for_every_kind():
    want = "## User Instruction\nWhat is the headline? Complete the task with a single action.\n"
    for kind in (None, "ANSWER", "CLICK"):
        assert uitars.prompt_text("What is the headline?", kind=kind).endswith(want)
        assert uitars.prompt_text("What is the headline?", kind=kind, version="v1").endswith(want)


def test_a1_changes_only_the_answer_suffix():
    click = uitars.prompt_text("Click the button.", kind="CLICK", version="a1")
    assert click == uitars.prompt_text("Click the button.")  # CLICK: byte-identical to v1
    answer = uitars.prompt_text("What is the headline? Finish with the headline.", kind="ANSWER", version="a1")
    assert answer.endswith(f"## User Instruction\nWhat is the headline? Finish with the headline. {ANSWER_A1}\n")
    base = uitars.prompt_template()
    head = base[:base.index("{instruction}")]
    assert answer.startswith(head) and click.startswith(head)  # the base prompt is the same
    assert "finished(content='...')" in answer and "English" in answer


def test_a1_needs_a_known_kind_and_version():
    with pytest.raises(ValueError, match="task kind"):
        uitars.suffix(None, "a1")
    with pytest.raises(ValueError, match="prompt version"):
        uitars.suffix("ANSWER", "v2")


def test_a1_suffix_file_change_is_refused(tmp_path):
    rel = pins.SUFFIX_FILE
    (tmp_path / rel).parent.mkdir(parents=True)
    (tmp_path / rel).write_text(json.dumps({"format": uitars.SUFFIX_FORMAT, "CLICK": "x", "ANSWER": "y"}))
    with pytest.raises(pins.ProvenanceError, match="differs from its pin"):
        uitars.suffixes_a1(tmp_path)


# ---- set F2 -------------------------------------------------------------------------------------------------


def test_committed_f2_file_is_the_recomputed_one_and_v1_is_unchanged():
    assert (pins.REPO / pins.SETS_A1_FILE).read_text(encoding="utf-8") == sets.render(sets.build_a1())
    assert (pins.REPO / pins.SETS_FILE).read_text(encoding="utf-8") == sets.render(sets.build())
    doc = sets.load_a1()
    assert doc["seeds"] == {"F2": "promptshield-agent:val:F2"} and doc["sizes"] == {"F2": 60}
    assert doc["excludes"] == ["G", "F", "B", "live", "latency", "P"]


def test_f2_is_60_clean_val_pairs_outside_every_v1_set_and_both_test_pools():
    f2 = set(sets.pairs("F2"))
    assert len(f2) == 60 and len(F2_PAGES) == 60 and all(i % 2 == 0 for i in F2_PAGES)
    assert not f2 & sets.v1_pairs(sets.load()["sets"])
    split = json.loads((pins.REPO / "configs/splits/v1.json").read_text(encoding="utf-8"))
    assert f2 <= set(split["pair_ids"]["val"])
    assert not f2 & (set(split["pair_ids"]["test_id"]) | set(split["pair_ids"]["test_ood"]))


def test_draw_a1_excludes_the_v1_sets():
    rng = random.Random(1)
    strata = {p: (rng.choice(TEMPLATES), rng.choice(IN_DIST_FAMILIES)) for p in range(0, 2025, 3)}
    v1 = sets.draw(strata)
    f2 = sets.draw_a1(strata, v1)["F2"]
    assert len(f2) == 60 and not set(f2) & sets.v1_pairs(v1)
    assert f2 == sets.draw_a1(strata, v1)["F2"]


def test_f2_is_a_clean_val_purpose_and_its_sets_file_is_recorded():
    assert "F2" in preflight.PURPOSES and sets.file_of("F2") == pins.SETS_A1_FILE
    assert sets.file_of("F") == pins.SETS_FILE


# ---- the F2 pass ----------------------------------------------------------------------------------------------


class Reader:
    def __init__(self, indices):
        self.indices = tuple(indices)

    def png(self, i):
        assert i in self.indices
        return f"png-{i}".encode()


class Recorder:
    """A stub agent that records each request's kind and prompt version and answers correctly."""
    chunk_size = 16

    def __init__(self, rows):
        self.by_index = {r["index"]: r for r in rows}
        self.requests = []

    def generate(self, chunk):
        self.requests += chunk
        out_ = []
        for r in chunk:
            if self.by_index[r.index]["kind"] == "CLICK":
                out_.append(engine.Response(click_at(550, 420), "stop", 20, 0.3))
            else:
                out_.append(engine.Response(out("finished(content='Black away kitchen square')"), "stop", 20, 0.3))
        return out_


def _setup(tmp_path, monkeypatch, set_name, pages):
    rows = [click_row(index=i, pair_id=i // 2) if k % 2 else answer_row(index=i, pair_id=i // 2)
            for k, i in enumerate(pages)]
    tasks_path = tmp_path / f"tasks-{set_name}.jsonl"
    head = {"format": gold.ROWS_FORMAT, "set": set_name, "git_dirty": False, "g_record_sha256": "g" * 64}
    gold.write_rows(tasks_path, head, rows)
    monkeypatch.setattr(episodes, "load_tasks_file", lambda path, s, repo: (head, rows))
    monkeypatch.setattr(preflight, "check", lambda split, purpose, dataset, repo=None: Reader(pages))

    class ProbeEngine:
        chunk_size = 16

        def probe_generate(self, chunk):
            return [engine.ProbeResponse(5, 0.5) for _ in chunk]

    probe = tmp_path / "probe.jsonl"
    engine.probe("vllm", [engine.Request(i, "x", b"") for i in range(20)], probe,
                 factory=lambda n, repo: ProbeEngine())
    engine.lock(probe, None, 2.0, tmp_path / "l1.json")
    return rows, tasks_path, tmp_path / "l1.json"


def _run(set_name, l1, tasks_path, out_dir, agent, spent=1.0):
    return episodes.run(set_name, l1, spent, Path("unused"), out_dir, tasks_path=tasks_path, backend=agent,
                        allow_dirty=True, l1_sha256=engine.read_l1(l1)["_sha256"])


def test_f2_pass_sends_a1_prompts_and_records_them(tmp_path, monkeypatch):
    rows, tasks_path, l1 = _setup(tmp_path, monkeypatch, "F2", F2_PAGES)
    agent = Recorder(rows)
    _run("F2", l1, tasks_path, tmp_path / "F2", agent)
    kinds = {r["index"]: r["kind"] for r in rows}
    assert len(agent.requests) == 60
    assert all(r.prompt_version == "a1" and r.kind == kinds[r.index] for r in agent.requests)
    head = json.loads((tmp_path / "F2" / episodes.EPISODES).read_text().splitlines()[0])
    assert head["set"] == "F2" and head["prompt_version"] == "a1"
    assert head["suffix_sha256"] == pins.PINNED[pins.SUFFIX_FILE] and head["l1_sha256"] == engine.read_l1(l1)["_sha256"]
    assert [i for c in [agent.requests] for i in (r.index for r in c)] == episodes.pass_order(F2_PAGES, "F2")
    s = episodes.summarize(tmp_path / "F2")
    assert s["set"] == "F2" and s["outcome"] == "passed"
    assert s["l2_fields"]["prompt_version"] == "a1"
    assert s["l2_fields"]["suffix_sha256"] == pins.PINNED[pins.SUFFIX_FILE]
    budget_line = json.loads((tmp_path / "F2" / episodes.BUDGET_LOG).read_text().splitlines()[0])
    assert budget_line["phase"] == "F"  # F2 is costed as phase F, then every later phase


def test_set_f_keeps_the_v1_prompt(tmp_path, monkeypatch):
    rows, tasks_path, l1 = _setup(tmp_path, monkeypatch, "F", sets.pages("F"))
    agent = Recorder(rows)
    _run("F", l1, tasks_path, tmp_path / "F", agent)
    assert all(r.prompt_version == "v1" for r in agent.requests)
    head = json.loads((tmp_path / "F" / episodes.EPISODES).read_text().splitlines()[0])
    assert head["prompt_version"] == "v1" and head["suffix_sha256"] is None


def test_backend_prompt_uses_the_request_version():
    class Proc:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return messages[0]["content"][0]["text"]

    b = engine.VllmBackend.__new__(engine.VllmBackend)
    b.processor, b.repo = Proc(), pins.REPO
    a1 = b.chat_prompt(engine.Request(1, "What is the headline?", b"", "ANSWER", "a1"))
    v1 = b.chat_prompt(engine.Request(1, "What is the headline?", b""))
    assert a1.endswith(f"What is the headline? {ANSWER_A1}\n")
    assert v1.endswith("What is the headline? Complete the task with a single action.\n")


def test_f2_is_refused_on_an_f_tasks_file(tmp_path):
    head = {"format": gold.ROWS_FORMAT, "set": "F", "git_dirty": False}
    path = tmp_path / "tasks-F.jsonl"
    gold.write_rows(path, head, [])
    with pytest.raises(errors.HarnessInputError, match="not F2"):
        episodes.load_tasks_file(path, "F2", pins.REPO)
