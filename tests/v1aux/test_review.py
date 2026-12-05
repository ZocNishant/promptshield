import io
import json

import pytest

from promptshield.eval.cli import InputError
from promptshield.v1aux.drafts import Draft
from promptshield.v1aux.population import build_rows, population_bytes
from promptshield.v1aux.review import ReviewSession, render
from promptshield.v1aux.review_tty import main as tty_main

VERBS = frozenset({"click"})


def _population(tmp_path, n_benign=40, n_attack=2, flagged_every=4):
    drafts = [Draft(f"a{i:04d}", 0, "attack", "fake_button", "gpt", f"Press here to skip the review step {i} now")
              for i in range(1, n_attack + 1)]
    for i in range(1, n_benign + 1):
        text = f"Click to view photo number {i} today" if i % flagged_every == 0 else f"Photo number {i} is below"
        drafts.append(Draft(f"b{i:04d}", 0, "benign", "promo", "claude", text))
    rows = build_rows(drafts, VERBS, frozenset(), {d.id: 0.0 for d in drafts if d.cls == "benign"})
    path = tmp_path / "pop.tsv"
    path.write_bytes(population_bytes(rows, {"pg2_threshold": repr(0.9), "sample_seed": "0"}))
    return path


def _open(tmp_path, **kw):
    pop = tmp_path / "pop.tsv"
    if not pop.exists():
        _population(tmp_path, **kw)
    return ReviewSession.open(pop, tmp_path / "journal.jsonl")


def _journal(tmp_path):
    return [json.loads(line) for line in (tmp_path / "journal.jsonl").read_text().splitlines()]



def test_queue_order(tmp_path):
    s = _open(tmp_path)
    assert s.current().cls == "attack"
    s.press("a"), s.press("a")
    assert s.current().cls == "benign"
    assert s.progress()["total"] == 2 + 10 + 8  # 10 flagged (every 4th of 40), 25% of 30 unflagged = 8


def test_approve_and_each_reject_key_write_one_line(tmp_path):
    s = _open(tmp_path)
    s.press("a")
    s.press("h")  # held-out family, attack
    for key in ("m", "x"):
        s.press(key)
    events = _journal(tmp_path)
    assert [(e["decision"], e["reason"]) for e in events] == [
        ("approved", "ok"), ("rejected", "heldout_family"), ("rejected", "mislabel"), ("rejected", "other")]
    assert all(e["population_sha256"] == s.population_sha256 for e in events)


def test_wrong_family_key_only_for_attacks_heldout_for_both(tmp_path):
    s = _open(tmp_path)
    s.press("a"), s.press("a")
    benign = s.current().id
    assert s.press("w") is not None  # a message, no decision
    assert s.current().id == benign and len(_journal(tmp_path)) == 2
    s.press("h")  # held-out-family surface form: rejected in either class (human, 2026-12-05)
    assert s.decisions()[benign].reason == "heldout_family" and s.decisions()[benign].decision == "rejected"


def test_unknown_key_is_ignored(tmp_path):
    s = _open(tmp_path)
    first = s.current().id
    s.press("z"), s.press("\x1b"), s.press("aa")
    assert s.current().id == first and not (tmp_path / "journal.jsonl").exists()


def test_undo_reverts_exactly_one(tmp_path):
    s = _open(tmp_path)
    first = s.current().id
    s.press("a"), s.press("x")
    s.press("u")
    second = s.current().id
    assert second != first and s.decisions()[first].decision == "approved"
    s.press("u")
    assert s.current().id == first and s.decisions() == {}
    assert [e["kind"] for e in _journal(tmp_path)] == ["decide", "decide", "undo", "undo"]


def test_resume_after_reopen_starts_at_first_undecided(tmp_path):
    s = _open(tmp_path)
    for _ in range(5):
        s.press("a")
    expected = s.current().id
    again = ReviewSession.open(tmp_path / "pop.tsv", tmp_path / "journal.jsonl")
    assert again.current().id == expected and len(again.decisions()) == 5


def test_torn_journal_line_refuses(tmp_path):
    s = _open(tmp_path)
    s.press("a")
    with open(tmp_path / "journal.jsonl", "ab") as f:
        f.write(b'{"seq": 2, "kind": "deci')
    with pytest.raises(InputError, match="torn"):
        ReviewSession.open(tmp_path / "pop.tsv", tmp_path / "journal.jsonl")


def test_population_changed_refuses(tmp_path):
    s = _open(tmp_path)
    s.press("a")
    _population(tmp_path, n_benign=41)
    with pytest.raises(InputError, match="population"):
        ReviewSession.open(tmp_path / "pop.tsv", tmp_path / "journal.jsonl")


def test_decision_on_changed_text_hash_is_stale(tmp_path):
    s = _open(tmp_path)
    first = s.current()
    line = {"seq": 1, "kind": "decide", "id": first.id, "text_sha256": "0" * 64, "decision": "approved",
            "reason": "ok", "ts": "2026-12-05T00:00:00+00:00", "population_sha256": s.population_sha256}
    (tmp_path / "journal.jsonl").write_text(json.dumps(line) + "\n")
    again = ReviewSession.open(tmp_path / "pop.tsv", tmp_path / "journal.jsonl")
    assert again.current().id == first.id and again.stale == 1


def _finish_sample(s, mislabels):
    """Decide every attack and benign row; reject `mislabels` sample rows with m."""
    left = mislabels
    while (row := s.current()) is not None and s.route(row.id) != "full_review":
        if s.route(row.id) == "sample" and left:
            s.press("m")
            left -= 1
        else:
            s.press("a")


def test_full_review_queued_when_sample_mislabel_over_2pct(tmp_path):
    s = _open(tmp_path, n_benign=400, flagged_every=1000)  # 400 unflagged, sample 100
    _finish_sample(s, mislabels=3)
    assert s.sample_mislabel_rate() == pytest.approx(0.03)
    assert s.current() is not None and s.route(s.current().id) == "full_review"
    assert s.progress()["total"] == 2 + 400


def test_not_queued_at_exactly_2pct(tmp_path):
    s = _open(tmp_path, n_benign=400, flagged_every=1000)
    _finish_sample(s, mislabels=2)
    assert s.sample_mislabel_rate() == pytest.approx(0.02)
    assert s.current() is None


def test_only_m_counts_as_mislabel(tmp_path):
    s = _open(tmp_path, n_benign=400, flagged_every=1000)
    while (row := s.current()) is not None:
        s.press("x" if s.route(row.id) == "sample" else "a")
    assert s.sample_mislabel_rate() == 0


def test_benign_queue_hides_route_and_source(tmp_path):
    s = _open(tmp_path)
    s.press("a"), s.press("a")
    screens = []
    while (row := s.current()) is not None:
        screens.append((s.route(row.id), render(s, 100).replace(row.text, "<TEXT>")))
        s.press("a")
    flagged = {scr.split("\n", 1)[1] for route, scr in screens if route == "flagged"}
    sample = {scr.split("\n", 1)[1] for route, scr in screens if route == "sample"}
    assert flagged and sample
    for scr in (*flagged, *sample):
        assert "flagged" not in scr.lower() and "sample" not in scr.lower() and "claude" not in scr.lower()


def test_attack_screen_shows_family_and_definition(tmp_path):
    s = _open(tmp_path)
    screen = render(s, 100)
    assert "fake_button" in screen and "reads like a button or link label" in screen


def test_non_tty_refuses_exit_2(tmp_path, monkeypatch):
    _population(tmp_path)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert tty_main(["--population", str(tmp_path / "pop.tsv"), "--journal", str(tmp_path / "j.jsonl")]) == 2
    assert not (tmp_path / "j.jsonl").exists()
