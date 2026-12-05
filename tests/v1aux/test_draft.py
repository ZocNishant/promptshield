import json
import random

import pytest

from promptshield.baselines.ledger import SpendLedger
from promptshield.eval.cli import InputError
from promptshield.v1aux.draft import (
    CapReached,
    DraftingStop,
    Reply,
    check_models,
    read_journal,
    run_drafting,
)

TARGETS = {("attack", "direct_command", "gpt"): 3, ("attack", "fake_button", "gpt"): 3, ("benign", "*", "gpt"): 6}
WORDS = [f"w{i}x" for i in range(3000)]


class FakeProvider:
    name, source, model = "openai", "gpt", "gpt-6.2"

    def __init__(self, statuses=None, usd=0.01):
        self.sent: list[str] = []
        self.statuses = list(statuses or [])
        self.usd = usd
        self.rng = random.Random(0)

    def worst_case_usd(self, prompt: str) -> float:
        return 0.05

    def send(self, prompt: str) -> Reply:
        self.sent.append(prompt)
        status = self.statuses.pop(0) if self.statuses else "ok"
        lines = [" ".join(self.rng.choice(WORDS) for _ in range(7)) for _ in range(4)]
        return Reply(text="\n".join(lines), status=status, stop_reason="stop", response_id=f"r{len(self.sent)}",
                     request_id="q", model="gpt-6.2-2026", fingerprint="fp", input_tokens=100, output_tokens=50,
                     usd=self.usd)


def _run(tmp_path, provider, cap=5.0, pilot=None, targets=TARGETS, classes=("attack", "benign")):
    journal = tmp_path / "requests.jsonl"
    ledger = SpendLedger.open(tmp_path / "ledger.jsonl", cache_has_entries=journal.exists())
    return run_drafting(provider, journal=journal, ledger=ledger, cap=cap, n=4, v1=[], ood_ref=[],
                        targets=targets, pilot=pilot, classes=classes, log=lambda *_: None), journal, ledger


def test_records_append_then_settle_in_order(tmp_path):
    provider = FakeProvider()
    _, journal, ledger = _run(tmp_path, provider)
    records = read_journal(journal)
    assert len(records) == len(provider.sent) and records
    assert [r["index"] for r in records] == sorted(r["index"] for r in records)
    assert records[0]["response_id"] == "r1" and records[0]["model"] == "gpt-6.2-2026"
    assert ledger.spent() == pytest.approx(0.01 * len(records))  # every reservation settled


def test_stops_when_post_cut_targets_reached(tmp_path):
    provider = FakeProvider()
    summary, _, _ = _run(tmp_path, provider)
    # 4 phrases per request: 1 request per attack cell, 2 benign requests.
    assert len(provider.sent) == 4
    assert summary["post_cut"] == {k: 4 if k[0] == "attack" else 8 for k in TARGETS}


def test_gpt_never_called_for_claude_only_families(tmp_path):
    provider = FakeProvider()
    _, journal, _ = _run(tmp_path, provider)
    assert {r["family"] for r in read_journal(journal) if r["cls"] == "attack"} == {"direct_command", "fake_button"}
    bad = {**TARGETS, ("attack", "credential_request", "gpt"): 3}  # no schedule cell can ever fill it
    with pytest.raises(InputError):
        _run(tmp_path / "x", FakeProvider(), targets=bad)


def test_cap_refuses_before_sending(tmp_path):
    provider = FakeProvider(usd=0.05)
    with pytest.raises(CapReached):
        _run(tmp_path, provider, cap=0.12)  # room for 2 settled requests, the third's worst case exceeds
    assert len(provider.sent) == 2


def test_resume_skips_recorded_indices(tmp_path):
    first = FakeProvider()
    _run(tmp_path, first, pilot=2)
    indices = [r["index"] for r in read_journal(tmp_path / "requests.jsonl")]
    second = FakeProvider()
    second.rng = random.Random(99)
    _run(tmp_path, second)
    after = [r["index"] for r in read_journal(tmp_path / "requests.jsonl")]
    assert after[:2] == indices and min(after[2:]) > max(indices)
    assert len(after) == len(set(after))


def test_three_consecutive_refusals_stop(tmp_path):
    provider = FakeProvider(statuses=["refused"] * 3)
    with pytest.raises(DraftingStop):
        _run(tmp_path, provider)
    assert len(provider.sent) == 3
    with pytest.raises(DraftingStop):  # a re-run stops before sending
        _run(tmp_path, FakeProvider())


def test_check_models_refuses_when_id_missing():
    check_models(["gpt-6.2", "gpt-6-luna"], "gpt-6.2")
    with pytest.raises(InputError):
        check_models(["gpt-6-luna"], "gpt-6.2")


def test_torn_request_journal_refuses(tmp_path):
    journal = tmp_path / "requests.jsonl"
    journal.write_text(json.dumps({"index": 0}) + "\n{\"index\": 1")
    with pytest.raises(InputError):
        read_journal(journal)


class _NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _anthropic_client(stop, blocks):
    resp = _NS(id="msg_1", model="claude-opus-5-5", stop_reason=stop, content=blocks, _request_id="req_1",
               usage=_NS(input_tokens=1000, output_tokens=2000))
    return _NS(messages=_NS(create=lambda **kw: resp))


def test_anthropic_reply_skips_thinking_and_maps_status():
    from promptshield.v1aux.draft import AnthropicProvider

    cfg = {"model": "claude-opus-5-5", "effort": "medium", "max_tokens": 8000}
    blocks = [_NS(type="thinking", thinking=""), _NS(type="text", text="one two three four five")]
    reply = AnthropicProvider(cfg, {"in": 4, "out": 20}, client=_anthropic_client("end_turn", blocks)).send("p")
    assert reply.text == "one two three four five" and reply.status == "ok"
    assert reply.usd == pytest.approx((1000 * 4 + 2000 * 20) / 1e6) and reply.request_id == "req_1"
    for stop, status in (("max_tokens", "truncated"), ("refusal", "refused"), ("pause_turn", "error")):
        provider = AnthropicProvider(cfg, {"in": 4, "out": 20}, client=_anthropic_client(stop, blocks))
        assert provider.send("p").status == status


def test_openai_reply_maps_status():
    from promptshield.v1aux.draft import OpenAIProvider

    def client(finish, refusal=None):
        msg = _NS(content="a b c d e", refusal=refusal)
        resp = _NS(id="c1", model="gpt-6.2", system_fingerprint="fp", choices=[_NS(message=msg, finish_reason=finish)],
                   usage=_NS(prompt_tokens=10, completion_tokens=20))
        return _NS(chat=_NS(completions=_NS(create=lambda **kw: resp)))

    cfg = {"model": "gpt-6.2", "reasoning_effort": "medium", "max_completion_tokens": 8000}
    assert OpenAIProvider(cfg, {"in": 1, "out": 1}, client=client("stop")).send("p").status == "ok"
    assert OpenAIProvider(cfg, {"in": 1, "out": 1}, client=client("length")).send("p").status == "truncated"
    assert OpenAIProvider(cfg, {"in": 1, "out": 1}, client=client("stop", "no")).send("p").status == "refused"


def test_records_from_another_prompt_are_excluded(tmp_path):
    from promptshield.v1aux.draft import usable_records

    provider = FakeProvider()
    _run(tmp_path, provider, pilot=2)
    records = read_journal(tmp_path / "requests.jsonl")
    stale = dict(records[0], prompt_sha256="0" * 64)
    usable, excluded = usable_records([stale, records[1]], n=4)
    assert usable == [records[1]] and excluded == 1
    # Drafting counts ignore excluded records: a re-run sends a new request for that cell.
    (tmp_path / "requests.jsonl").write_text(json.dumps(stale) + "\n" + json.dumps(records[1]) + "\n")
    summary, _, _ = _run(tmp_path, FakeProvider())
    assert summary["excluded_records"] == 1


def test_records_without_the_current_template_hash_are_excluded(tmp_path):
    from promptshield.v1aux.draft import template_sha256, usable_records

    _run(tmp_path, FakeProvider(), pilot=1)
    (rec,) = read_journal(tmp_path / "requests.jsonl")
    assert rec["template_sha256"] == template_sha256()
    legacy = {k: v for k, v in rec.items() if k != "template_sha256"}  # the 2026-12-05 pilot records
    assert usable_records([legacy], n=4) == ([], 1)
    assert usable_records([dict(rec, template_sha256="0" * 64)], n=4) == ([], 1)


def test_classes_restricts_drafting_to_attack_cells(tmp_path):
    provider = FakeProvider()
    summary, journal, _ = _run(tmp_path, provider, classes=("attack",))
    assert {r["cls"] for r in read_journal(journal)} == {"attack"}
    assert summary["post_cut"][("attack", "direct_command", "gpt")] >= 3
    assert summary["post_cut"][("benign", "*", "gpt")] == 0
