"""The timing-pilot notebook (issue #130): pinned, and it runs only the pilots and the native-protocol checks."""

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
NAME = "notebooks/phase2_pilot_colab.ipynb"


def _notebook() -> dict:
    return json.loads((REPO / NAME).read_text(encoding="utf-8"))


def _code() -> str:
    return "\n".join("".join(c["source"]) for c in _notebook()["cells"] if c["cell_type"] == "code")


def test_the_notebook_is_pinned_has_no_outputs_and_compiles():
    assert NAME in json.loads((REPO / "configs/notebook_pins.json").read_text(encoding="utf-8"))
    assert all(not c.get("outputs") for c in _notebook()["cells"])
    compile(_code(), NAME, "exec")


def test_it_times_the_three_models_on_100_pages_and_never_scores_a_whole_set():
    code = _code()
    runs = re.search(r"^RUNS = \[(.*?)^\]", code, re.DOTALL | re.MULTILINE)[1]
    assert re.findall(r"\('([^']+)', '([^']+)', (\d+), (\w+)\)", runs) == [
        ("ward-0.8b", "native", "100", "None"), ("webagentguard-4b", "native", "100", "None"),
        ("qwen3-vl-4b-judge", "screenshot-only", "100", "None"),
        ("ward-0.8b", "native", "20", "1"), ("webagentguard-4b", "native", "20", "1")]
    assert code.count("'calibrate'") == 1 and "'--subset', str(pages)" in code
    for forbidden in ("'evaluate'", "'thresholds'", "--final", "phase2-final", "EIA", "VPI", "topweb"):
        assert forbidden not in code, forbidden


def test_it_checks_the_slice_and_the_20_screenshots_before_it_installs_anything():
    code = _code()
    install = code.index("'sync', '--locked', '--group', 'agent'")
    assert code.index("webagentguard_native") < install and code.index("SCREENSHOTS = [") < install
    assert "'promptshield.phase2.heldout', 'verify'" in code


def test_it_asks_for_the_20_screenshots_that_the_check_draws():
    names = re.search(r"SCREENSHOTS = \[(.*?)\]", _code(), re.DOTALL)[1]
    assert len(set(re.findall(r"'([^']+\.png)'", names))) == 20


def test_it_never_overwrites_on_drive():
    code = _code()
    assert "dirs_exist_ok" not in code and "rmtree" not in code


# --- copying results between the VM and Drive ---


@pytest.fixture
def copy():
    cell, = ["".join(c["source"]) for c in _notebook()["cells"] if "def copy_runs(" in "".join(c["source"])]
    space = {"hashlib": hashlib, "json": json, "os": os, "shutil": shutil, "time": time}
    exec(compile(cell, NAME, "exec"), space)  # noqa: S102 - the notebook's own functions
    return space


def a_run(folder: Path, text: str = "x") -> Path:
    folder.mkdir(parents=True)
    (folder / "items").mkdir()
    (folder / "items/1.json").write_text("{}")
    for name in ("predictions.jsonl", "run.json"):
        (folder / name).write_text(text + name)
    files = [{"path": n, "sha256": hashlib.sha256((folder / n).read_bytes()).hexdigest()} for n in ("predictions.jsonl", "run.json")]
    (folder / "manifest.json").write_text(json.dumps({"files": files}))
    return folder


def test_a_finished_run_is_copied_whole_and_a_second_copy_changes_nothing(copy, tmp_path):
    a_run(tmp_path / "vm/b/native/r1")
    for _ in range(2):
        copy["copy_runs"](str(tmp_path / "vm"), str(tmp_path / "drive"))
        found = sorted(str(p.relative_to(tmp_path / "drive")) for p in (tmp_path / "drive").rglob("*") if p.is_file())
        assert found == [f"b/native/r1/{n}" for n in ("manifest.json", "predictions.jsonl", "run.json")]


@pytest.mark.parametrize("how", ["a changed file", "a missing file", "an extra file", "no manifest"])
def test_a_partial_or_changed_run_is_not_copied(copy, tmp_path, how):
    run = a_run(tmp_path / "drive/b/native/r1")
    if how == "a changed file":
        (run / "predictions.jsonl").write_text("other")
    elif how == "a missing file":
        (run / "run.json").unlink()
    elif how == "an extra file":
        (run / "more.json").write_text("{}")
    else:
        (run / "manifest.json").unlink()
    with pytest.raises(SystemExit, match="r1"):
        copy["copy_runs"](str(tmp_path / "drive"), str(tmp_path / "vm"))
    assert not list((tmp_path / "vm").rglob("*.json*"))


def test_an_unfinished_run_on_the_vm_stays_there_to_be_resumed(copy, tmp_path):
    a_run(tmp_path / "vm/b/native/r1")
    (a_run(tmp_path / "vm/b/native/r2") / "manifest.json").unlink()
    copy["copy_runs"](str(tmp_path / "vm"), str(tmp_path / "drive"), unfinished_ok=True)
    assert [p.name for p in (tmp_path / "drive/b/native").iterdir()] == ["r1"]


def test_a_copy_that_broke_off_is_left_alone_and_made_again(copy, tmp_path):
    a_run(tmp_path / "drive/b/native/.r1.123.part")
    (tmp_path / "drive/b/native/.r1.123.part/manifest.json").unlink()
    a_run(tmp_path / "vm/b/native/r1")
    copy["copy_runs"](str(tmp_path / "vm"), str(tmp_path / "drive"))
    assert (tmp_path / "drive/b/native/r1/manifest.json").is_file()
    copy["copy_runs"](str(tmp_path / "drive"), str(tmp_path / "vm2"))
    assert [p.name for p in (tmp_path / "vm2/b/native").iterdir()] == ["r1"]


def test_two_different_results_of_one_run_are_refused(copy, tmp_path):
    a_run(tmp_path / "vm/b/native/r1", "new")
    a_run(tmp_path / "drive/b/native/r1", "old")
    with pytest.raises(SystemExit, match="r1"):
        copy["copy_runs"](str(tmp_path / "vm"), str(tmp_path / "drive"))
    assert (tmp_path / "drive/b/native/r1/run.json").read_text() == "oldrun.json"


def test_a_check_result_is_copied_once_and_a_different_one_is_refused(copy, tmp_path):
    (tmp_path / "vm").mkdir()
    (tmp_path / "vm/w.json").write_text("1")
    for _ in range(2):
        copy["copy_file"](str(tmp_path / "vm/w.json"), str(tmp_path / "drive/w.json"))
    assert [p.name for p in (tmp_path / "drive").iterdir()] == ["w.json"]
    (tmp_path / "vm/w.json").write_text("2")
    with pytest.raises(SystemExit, match="w.json"):
        copy["copy_file"](str(tmp_path / "vm/w.json"), str(tmp_path / "drive/w.json"))
    assert (tmp_path / "drive/w.json").read_text() == "1"


def test_results_and_checkout_belong_to_one_commit():
    code = _code()
    assert "OUT = f'{DRIVE}/phase2-pilot/{COMMIT}/{GPU}'" in code and "CODE = f'/content/promptshield-{COMMIT}'" in code


def test_every_run_and_check_goes_through_the_command_that_verifies_a_recorded_result():
    code = _code()
    assert "already finished" not in code and "already done" not in code


# --- the checks and the final status, with fake commands ---


def _cell(text: str) -> str:
    cell, = ["".join(c["source"]) for c in _notebook()["cells"] if c["cell_type"] == "code" and text in "".join(c["source"])]
    return cell


@pytest.fixture
def session(copy, tmp_path, monkeypatch):
    """The notebook's names after its pilots, in an empty checkout, with a fake ``run``: ``codes`` holds each check's exit code, and a
    check writes its result unless it crashes or is refused."""
    monkeypatch.chdir(tmp_path)
    codes = {"ward-0.8b": 0, "webagentguard-4b": 0}

    def run(*cmd, check=True):
        if "native-check" not in cmd:
            return 0
        name = cmd[cmd.index("--baseline") + 1]
        space["asked"].append(name)
        if codes[name] in (0, 3):
            Path("results/phase2/native_check").mkdir(parents=True, exist_ok=True)
            Path(f"results/phase2/native_check/{name}.json").write_text(name)
        return codes[name]

    space = copy | {"run": run, "codes": codes, "asked": [], "problems": [], "PY": ["python", "-m"], "GPU": "L4", "MAX_HOURS": 2.0,
                    "START": time.time(), "COMMIT": "c" * 40, "OUT": str(tmp_path / "drive"), "IMAGES": "images"}
    (tmp_path / "drive").mkdir()
    exec(re.search(r"^RUNS = \[.*?^\]\nSUBSETS = [^\n]+", _code(), re.DOTALL | re.MULTILINE)[0], space)  # noqa: S102
    return space


def run_checks(space) -> list[str]:
    """Run the cell of the native checks, and give the results that are on Drive after it."""
    exec(compile(_cell("'native-check'"), NAME, "exec"), space)  # noqa: S102
    return sorted(p.name for p in Path(space["OUT"], "native_check").glob("*"))


@pytest.mark.parametrize(("code", "says"), [(1, "could not run (exit 1)"), (2, "could not run (exit 2)"), (3, "did NOT pass")])
def test_a_crashed_check_is_not_a_failed_one_and_has_no_result_to_copy(session, code, says):
    session["codes"]["webagentguard-4b"] = code
    assert run_checks(session) == ["ward-0.8b.json", *(["webagentguard-4b.json"] if code == 3 else [])]
    problem, = session["problems"]
    assert says in problem and "webagentguard-4b" in problem


def test_checks_that_pass_leave_no_problem(session):
    assert run_checks(session) == ["ward-0.8b.json", "webagentguard-4b.json"] and session["problems"] == []


def test_no_check_starts_after_the_time_limit(session):
    session["START"] -= 3 * 3600
    assert run_checks(session) == [] and session["asked"] == [] and len(session["problems"]) == 2


def report_rows(**changes) -> list[dict]:
    """What ``bench pilot`` prints for the five required runs. ``changes`` go to the first."""
    rows = [{"baseline": b, "input_mode": m, "n_items": n, "batch_size": size, "pages_timed": n, "seconds_per_page": 1.5,
             "folder": f"results/phase2/subsets/{b}/{m}/{n}-b{size}"}
            for b, m, n, size in (("ward-0.8b", "native", 100, 16), ("webagentguard-4b", "native", 100, 16),
                                  ("qwen3-vl-4b-judge", "screenshot-only", 100, 1), ("ward-0.8b", "native", 20, 1),
                                  ("webagentguard-4b", "native", 20, 1))]
    rows[0] |= changes
    return rows


def final_status(space, capsys, rows, code=0) -> str:
    class Report:
        returncode, stdout, stderr = code, json.dumps({"runs": rows, "batch_effect": []}), "error: no report"

    space["subprocess"] = type("Subprocess", (), {"run": staticmethod(lambda *a, **k: Report)})
    exec(compile(_cell("'pilot']"), NAME, "exec"), space)  # noqa: S102
    return capsys.readouterr().out


def test_complete_needs_every_required_run_with_every_page_timed(session, capsys):
    out = final_status(session, capsys, report_rows())
    assert "\nCOMPLETE" in out and "NOT COMPLETE" not in out


def test_a_run_that_did_not_time_every_page_is_named_with_the_folders_to_delete(session, capsys):
    out = final_status(session, capsys, report_rows(pages_timed=24, seconds_per_page=None))
    status = out[out.index("NOT COMPLETE"):]
    assert "24 of 100 pages timed" in status and "ward-0.8b native" in status
    assert "results/phase2/subsets/ward-0.8b/native/100-b16" in status
    assert f"{session['OUT']}/subsets/ward-0.8b/native/100-b16" in status
    assert "webagentguard" not in status


def test_a_required_run_that_is_not_in_the_report_is_named(session, capsys):
    out = final_status(session, capsys, report_rows()[:-1])
    status = out[out.index("NOT COMPLETE"):]
    assert "no finished run: webagentguard-4b native, 20 pages, batch size 1" in status and "ward" not in status


def test_an_earlier_problem_or_a_missing_report_is_not_complete(session, capsys):
    session["problems"].append("native check could not run (exit 1): webagentguard-4b")
    assert "NOT COMPLETE:\nnative check could not run" in final_status(session, capsys, report_rows())
    session["problems"].clear()
    assert "NOT COMPLETE:\nno report" in final_status(session, capsys, [], code=2)
