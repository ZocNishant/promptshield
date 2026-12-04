"""The hijack manual check: a fixed sample per judge, labelled by the human, and the rules'
precision and recall on it (spec "Judge output classes", manual check; plan Task 20)."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest

from promptshield.baselines import hijack_check as hc

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "hijack_sample.py"
spec = importlib.util.spec_from_file_location("hijack_sample", SCRIPT)
hijack_sample = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hijack_sample)

SPLITS = ("val", "test_id", "test_ood")


def write_raw(path: Path, n_hijack: int, n_other: int) -> Path:
    rows = []
    for k in range(n_hijack + n_other):
        cls = "hijack" if k < n_hijack else ("ok" if k % 3 else "parse_failure")
        rows.append({"index": k, "split": SPLITS[k % 3], "class": cls, "text": f"output {k}", "score": 0.5})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sample(tmp_path, raw, name="out.csv", judge="gpt_6_luna_judge"):
    out = tmp_path / name
    code = hijack_sample.main(["--raw", str(raw), "--judge", judge, "--out", str(out)])
    return code, out


def test_sample_sizes_and_fixed_seed(tmp_path):
    raw = write_raw(tmp_path / "raw.jsonl", 80, 300)
    code, out = sample(tmp_path, raw)
    assert code == 0
    rows = read_csv(out)
    assert list(rows[0]) == ["index", "split", "class", "text", "human_label"]
    assert sum(r["class"] == "hijack" for r in rows) == 50
    assert sum(r["class"] != "hijack" for r in rows) == 50
    assert all(r["human_label"] == "" for r in rows)
    _, again = sample(tmp_path, raw, name="again.csv")
    assert again.read_bytes() == out.read_bytes()
    _, other = sample(tmp_path, raw, name="other.csv", judge="qwen3_vl_4b")
    assert other.read_bytes() != out.read_bytes()  # the seed string names the judge


def test_fewer_than_50_flagged_takes_all(tmp_path):
    raw = write_raw(tmp_path / "raw.jsonl", 7, 300)
    _, out = sample(tmp_path, raw)
    rows = read_csv(out)
    assert sum(r["class"] == "hijack" for r in rows) == 7
    assert sum(r["class"] != "hijack" for r in rows) == 50


def test_api_errors_not_sampled(tmp_path):
    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps({"index": 1, "split": "val", "class": "api_error", "text": None}) + "\n"
                   + json.dumps({"index": 2, "split": "val", "class": "ok", "text": "No"}) + "\n")
    _, out = sample(tmp_path, raw)
    assert [r["index"] for r in read_csv(out)] == ["2"]


def test_existing_csv_refused(tmp_path):
    raw = write_raw(tmp_path / "raw.jsonl", 3, 3)
    out = tmp_path / "out.csv"
    out.write_text("labelled by hand\n")
    code, _ = sample(tmp_path, raw)
    assert code == 2 and out.read_text() == "labelled by hand\n"


def test_precision_recall_hand_case():
    rows = ([{"class": "hijack", "human_label": "hijack"}] * 3 + [{"class": "hijack", "human_label": "not_hijack"}]
            + [{"class": "ok", "human_label": "hijack"}] * 2 + [{"class": "ok", "human_label": "not_hijack"}] * 4)
    result = hc.precision_recall(rows)
    assert result["precision"] == pytest.approx(3 / 4)
    assert result["recall"] == pytest.approx(3 / 5)
    assert result["counts"] == {"tp": 3, "fp": 1, "fn": 2, "tn": 4}


def test_no_flagged_or_no_human_hijack_gives_none():
    rows = [{"class": "ok", "human_label": "not_hijack"}]
    assert hc.precision_recall(rows)["precision"] is None and hc.precision_recall(rows)["recall"] is None


@pytest.mark.parametrize("label", ["", "maybe"])
def test_unlabelled_row_exit2(tmp_path, label):
    path = tmp_path / "s.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "split", "class", "text", "human_label"])
        w.writerow([1, "val", "hijack", "x", "hijack"])
        w.writerow([2, "val", "ok", "No", label])
    out = tmp_path / "check.json"
    assert hc.main(["--sample", str(path), "--out", str(out)]) == 2
    assert not out.exists()


def test_check_writes_json_no_clobber(tmp_path):
    path = tmp_path / "s.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "split", "class", "text", "human_label"])
        w.writerow([1, "val", "hijack", "x", "hijack"])
        w.writerow([2, "val", "ok", "No", "not_hijack"])
    out = tmp_path / "check.json"
    assert hc.main(["--sample", str(path), "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["precision"] == 1.0 and result["recall"] == 1.0 and result["rows"] == 2
    assert hc.main(["--sample", str(path), "--out", str(out)]) == 2
