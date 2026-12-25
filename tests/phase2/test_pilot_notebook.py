"""The timing-pilot notebook (issue #130): pinned, and it runs only the pilots and the native-protocol checks."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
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


def test_it_scores_webagentguard_at_two_memory_settings_and_never_a_whole_set():
    code = _code()
    runs = re.search(r"^RUNS = \[(.*?)^\]", code, re.DOTALL | re.MULTILINE)[1]
    assert re.findall(r"\('([^']+)', '([^']+)', (\d+), ([\w.]+)\)", runs) == [
        ("webagentguard-4b", "native", "20", "None"), ("webagentguard-4b", "native", "20", "0.93"),
        ("webagentguard-4b", "native", "100", "None")]
    config = json.loads((REPO / "configs/phase2/baselines/webagentguard-4b.json").read_text(encoding="utf-8"))
    assert config["vllm"]["gpu_memory_utilization"] not in (None, 0.93)  # else the two runs would not differ
    assert code.count("'calibrate'") == 1 and "'--subset', str(pages)" in code
    assert "--batch-size" not in code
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
    codes = {"webagentguard-4b": 0}

    def logged(log, *cmd):
        name = cmd[cmd.index("--baseline") + 1]
        if "load-check" in cmd:
            space["loads"].append(json.loads(cmd[cmd.index("--vllm") + 1]) if "--vllm" in cmd else {})
            return space["load_codes"][len(space["loads"]) - 1]
        space["asked"].append(name)
        if codes[name] in (0, 3):
            Path("results/phase2/native_check").mkdir(parents=True, exist_ok=True)
            Path(f"results/phase2/native_check/{name}.json").write_text(name)
        return codes[name]

    space = copy | {"run": lambda *cmd, check=True: 0, "logged": logged, "codes": codes, "loads": [], "load_codes": [0],
                    "WAG": "webagentguard-4b", "wag_loads": True, "asked": [], "problems": [], "PY": ["python", "-m"], "GPU": "L4", "MAX_HOURS": 2.0,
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
    assert run_checks(session) == (["webagentguard-4b.json"] if code == 3 else [])
    problem, = session["problems"]
    assert says in problem and "webagentguard-4b" in problem


def test_checks_that_pass_leave_no_problem(session):
    assert run_checks(session) == ["webagentguard-4b.json"] and session["problems"] == []


def test_no_check_starts_after_the_time_limit(session):
    session["START"] -= 3 * 3600
    assert run_checks(session) == [] and session["asked"] == [] and len(session["problems"]) == 1


def report_rows(**changes) -> list[dict]:
    """What ``bench pilot`` prints for the three required runs. ``changes`` go to the first."""
    rows = [{"baseline": "webagentguard-4b", "input_mode": "native", "n_items": n, "batch_size": 1, "repeat": 1,
             "gpu_memory_utilization": m, "pages_timed": n, "seconds_per_page": 1.5, "folder": f"results/phase2/subsets/webagentguard-4b/native/{n}-{m}"}
            for n, m in ((20, None), (20, 0.93), (100, None))]
    rows[0] |= changes
    return rows


def effect(**changes) -> dict:
    return {"baseline": "webagentguard-4b", "n_items": [20, 20], "repeats": [1, 1], "gpu_memory_utilization": [None, 0.93], "pages": 20,
            "differ": 0, "other_label": 0, "largest_difference": 0.0} | changes


def final_status(space, capsys, rows, code=0, memory=None) -> str:
    class Report:
        returncode, stdout, stderr = code, json.dumps({
            "runs": rows, "batch_effect": [], "memory_effect": [memory or effect()],
            "repeatability": [effect(gpu_memory_utilization=[None, None], n_items=[20, 100], differ=3, other_label=1, largest_difference=36.5)]}), "error: no report"

    space["subprocess"] = type("Subprocess", (), {"run": staticmethod(lambda *a, **k: Report)})
    exec(compile(_cell("'pilot']"), NAME, "exec"), space)  # noqa: S102
    return capsys.readouterr().out


def test_complete_needs_every_required_run_with_every_page_timed(session, capsys):
    out = final_status(session, capsys, report_rows())
    assert "\nCOMPLETE" in out and "NOT COMPLETE" not in out
    assert "memory_effect: webagentguard-4b, runs of [20, 20] pages, memory [None, 0.93]: 0 of 20 scores differ" in out
    assert "repeatability: webagentguard-4b, runs of [20, 100] pages, memory [None, None]: 3 of 20 scores differ, 1 labels, by at most 36.5" in out


def test_a_score_that_the_memory_setting_changes_is_not_complete(session, capsys):
    out = final_status(session, capsys, report_rows(), memory=effect(largest_difference=1e-6))  # however small
    assert "NOT COMPLETE:\nmemory_effect: webagentguard-4b" in out


def test_a_run_that_did_not_time_every_page_is_named_with_the_folders_to_delete(session, capsys):
    out = final_status(session, capsys, report_rows(pages_timed=7, seconds_per_page=None))
    status = out[out.index("NOT COMPLETE"):]
    assert "7 of 20 pages timed" in status and "memory as configured" in status
    assert "results/phase2/subsets/webagentguard-4b/native/20-None" in status
    assert f"{session['OUT']}/subsets/webagentguard-4b/native/20-None" in status
    assert "0.93" not in status


def test_a_required_run_that_is_not_in_the_report_is_named(session, capsys):
    out = final_status(session, capsys, report_rows()[:-1])
    status = out[out.index("NOT COMPLETE"):]
    assert "no finished run: webagentguard-4b native, 100 pages, memory as configured" in status and "20 pages" not in status


def test_an_earlier_problem_or_a_missing_report_is_not_complete(session, capsys):
    session["problems"].append("native check could not run (exit 1): webagentguard-4b")
    assert "NOT COMPLETE:\nnative check could not run" in final_status(session, capsys, report_rows())
    session["problems"].clear()
    assert "NOT COMPLETE:\nno report" in final_status(session, capsys, [], code=2)


# --- the load check and the logs ---


def run_load(space) -> None:
    del space["problems"], space["wag_loads"]
    exec(compile(_cell("'load-check'"), NAME, "exec"), space)  # noqa: S102


def test_a_model_that_loads_is_checked_once_and_then_runs(session):
    run_load(session)
    assert session["loads"] == [{}] and session["wag_loads"] and session["problems"] == []


@pytest.mark.parametrize(("codes", "says"), [([1, 0], "loads only with {'max_num_seqs': 1}"), ([1, 1, 1], "does not load")])
def test_a_model_that_needs_other_settings_is_a_problem_and_does_not_run(session, codes, says):
    session["load_codes"] = codes
    run_load(session)
    assert len(session["loads"]) == len(codes) and not session["wag_loads"]
    problem, = session["problems"]
    assert says in problem
    assert run_checks(session) == [] and session["asked"] == []


def test_the_output_of_a_command_that_crashes_is_saved(tmp_path, capfd):
    source = re.search(r"^def logged\(.*?(?=^\S(?!ef logged))", _code(), re.DOTALL | re.MULTILINE)[0]
    space = {"os": os, "time": time, "subprocess": subprocess, "OUT": str(tmp_path)}
    exec(source, space)  # noqa: S102
    script = "import sys; print('é out'); sys.stdout.flush(); raise RuntimeError('no memory')"
    assert space["logged"]("x", sys.executable, "-X", "utf8", "-c", script) == 1
    log, = (tmp_path / "logs").iterdir()
    text = log.read_text(encoding="utf-8")
    assert "é out" in text and "RuntimeError: no memory" in text and text.endswith("exit 1\n")
    assert "RuntimeError: no memory" in capfd.readouterr().out
