"""The append-only spend ledger (spec "Spend ledger", F12 ledger part, amendment 1; plan Task 18)."""

import json
from pathlib import Path

import pytest

from promptshield.baselines.ledger import LedgerError, SpendLedger

PRICES = {"input_per_mtok": 0.10, "output_per_mtok": 0.50, "checked_on": "2026-12-03"}


def fresh(tmp_path: Path) -> tuple[Path, SpendLedger]:
    path = tmp_path / "spend.jsonl"
    return path, SpendLedger.open(path, cache_has_entries=False)


def test_missing_file_without_entries_is_created(tmp_path):
    path, ledger = fresh(tmp_path)
    assert path.exists() and path.read_bytes() == b""
    assert ledger.spent() == 0.0


def test_reload_sums_settled_and_unsettled(tmp_path):
    path, ledger = fresh(tmp_path)
    a = ledger.reserve(1, 1, 0.5, PRICES)
    ledger.settle(a, 0.2, 100, 2)
    ledger.reserve(3, 1, 0.25, PRICES)  # never settled: counts at worst case
    reloaded = SpendLedger.open(path, cache_has_entries=True)
    assert reloaded.spent() == pytest.approx(0.45)


def test_attempt_ids_unique_across_restarts(tmp_path):
    path, ledger = fresh(tmp_path)
    assert ledger.reserve(1, 1, 0.1, PRICES) == "r1"
    assert ledger.reserve(1, 2, 0.1, PRICES) == "r2"
    assert SpendLedger.open(path, cache_has_entries=True).reserve(2, 1, 0.1, PRICES) == "r3"


def test_reserve_line_fields(tmp_path):
    path, ledger = fresh(tmp_path)
    ledger.reserve(7, 2, 0.01, PRICES)
    line = json.loads(path.read_text().splitlines()[0])
    assert line["kind"] == "reserve" and line["attempt_id"] == "r1" and line["index"] == 7
    assert line["attempt"] == 2 and line["usd_worst_case"] == 0.01 and line["prices"] == PRICES
    assert isinstance(line["ts"], str)


def _torn(tmp_path: Path, tail: bytes) -> Path:
    path, ledger = fresh(tmp_path)
    a = ledger.reserve(1, 1, 0.5, PRICES)
    ledger.settle(a, 0.2, 100, 2)
    with open(path, "ab") as f:
        f.write(tail)
    return path


def test_torn_final_reserve_refuses(tmp_path):
    path = _torn(tmp_path, b'{"kind": "reserve", "attempt_id": "r3", "ind')
    before = path.read_bytes()
    with pytest.raises(LedgerError, match=str(path)) as err:
        SpendLedger.open(path, cache_has_entries=True)
    assert "line 3" in str(err.value)
    assert path.read_bytes() == before


def test_torn_final_settle_refuses(tmp_path):
    path = _torn(tmp_path, b'{"kind": "settle", "attempt_id": "r1", "usd_actual": 0.1')
    with pytest.raises(LedgerError, match="line 3"):
        SpendLedger.open(path, cache_has_entries=True)


def test_complete_json_without_newline_refuses(tmp_path):
    path, ledger = fresh(tmp_path)
    ledger.reserve(1, 1, 0.5, PRICES)
    line = json.dumps({"kind": "reserve", "attempt_id": "r2", "index": 2, "attempt": 1, "usd_worst_case": 0.1,
                       "prices": PRICES, "ts": "x"})
    with open(path, "ab") as f:
        f.write(line.encode())
    with pytest.raises(LedgerError, match="line 2"):
        SpendLedger.open(path, cache_has_entries=True)


def test_malformed_middle_line_refuses_with_line_number(tmp_path):
    path, ledger = fresh(tmp_path)
    ledger.reserve(1, 1, 0.5, PRICES)
    with open(path, "ab") as f:
        f.write(b"not json\n")
        f.write((json.dumps({"kind": "reserve", "attempt_id": "r2", "index": 2, "attempt": 1, "usd_worst_case": 0.1,
                             "prices": PRICES, "ts": "x"}) + "\n").encode())
    with pytest.raises(LedgerError, match=f"{path}.*line 2"):
        SpendLedger.open(path, cache_has_entries=True)


@pytest.mark.parametrize("bad", [
    {"kind": "reserve", "attempt_id": "r2", "index": "2", "attempt": 1, "usd_worst_case": 0.1, "prices": PRICES,
     "ts": "x"},
    {"kind": "reserve", "attempt_id": "r2", "index": 2, "attempt": 1, "usd_worst_case": -0.1, "prices": PRICES,
     "ts": "x"},
    {"kind": "reserve", "attempt_id": "r9", "index": 2, "attempt": 1, "usd_worst_case": 0.1, "prices": PRICES,
     "ts": "x"},
    {"kind": "settle", "attempt_id": "r1", "usd_actual": "0.1", "input_tokens": 1, "output_tokens": 1, "ts": "x"},
    {"kind": "spend", "attempt_id": "r1"},
    [1, 2],
])
def test_wrong_fields_refuse(tmp_path, bad):
    path, ledger = fresh(tmp_path)
    ledger.reserve(1, 1, 0.5, PRICES)
    with open(path, "ab") as f:
        f.write((json.dumps(bad) + "\n").encode())
    with pytest.raises(LedgerError, match="line 2"):
        SpendLedger.open(path, cache_has_entries=True)


def test_unknown_settle_id_refuses(tmp_path):
    path, ledger = fresh(tmp_path)
    ledger.reserve(1, 1, 0.5, PRICES)
    with open(path, "ab") as f:
        f.write((json.dumps({"kind": "settle", "attempt_id": "r7", "usd_actual": 0.1, "input_tokens": 1,
                             "output_tokens": 1, "ts": "x"}) + "\n").encode())
    with pytest.raises(LedgerError, match="r7"):
        SpendLedger.open(path, cache_has_entries=True)


def test_double_settle_refuses(tmp_path):
    path, ledger = fresh(tmp_path)
    a = ledger.reserve(1, 1, 0.5, PRICES)
    ledger.settle(a, 0.1, 1, 1)
    with open(path, "ab") as f:
        f.write((json.dumps({"kind": "settle", "attempt_id": a, "usd_actual": 0.1, "input_tokens": 1,
                             "output_tokens": 1, "ts": "x"}) + "\n").encode())
    with pytest.raises(LedgerError, match="twice"):
        SpendLedger.open(path, cache_has_entries=True)


def test_settle_unknown_id_in_process_raises(tmp_path):
    _, ledger = fresh(tmp_path)
    with pytest.raises(ValueError):
        ledger.settle("r5", 0.1, 1, 1)


def test_missing_ledger_with_entries_refuses(tmp_path):
    path = tmp_path / "spend.jsonl"
    with pytest.raises(LedgerError, match="spend is unknown"):
        SpendLedger.open(path, cache_has_entries=True)
    assert not path.exists()


def test_append_only_prefix_unchanged(tmp_path):
    path, ledger = fresh(tmp_path)
    a = ledger.reserve(1, 1, 0.5, PRICES)
    before = path.read_bytes()
    ledger.settle(a, 0.2, 100, 2)
    middle = path.read_bytes()
    SpendLedger.open(path, cache_has_entries=True).reserve(2, 1, 0.1, PRICES)
    after = path.read_bytes()
    assert middle.startswith(before) and after.startswith(middle) and len(after) > len(middle) > len(before)


def test_cap_boundary(tmp_path):
    _, ledger = fresh(tmp_path)
    a = ledger.reserve(1, 1, 5.99, PRICES)
    ledger.settle(a, 5.99, 1, 1)
    assert not ledger.would_exceed(0.01, cap=6.0)
    assert ledger.would_exceed(0.0101, cap=6.0)


def test_default_cap_is_6_dollars(tmp_path):
    _, ledger = fresh(tmp_path)
    assert not ledger.would_exceed(6.0)
    assert ledger.would_exceed(6.0001)
