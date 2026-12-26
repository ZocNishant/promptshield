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

from promptshield.bench.baselines import REGISTRY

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


RUNS = [("webagentguard-4b", "native", 20, {}), ("webagentguard-4b", "native", 100, {}), ("ward-0.8b", "native", 20, {}),
        ("ward-0.8b", "native", 20, {"max_num_seqs": None}), ("ward-0.8b", "native", 100, {}),
        ("qwen3-vl-4b-judge", "screenshot-only", 20, {}), ("qwen3-vl-4b-judge", "screenshot-only", 100, {})]


def test_it_scores_20_and_100_pages_of_each_generative_row_and_never_a_whole_set(session):
    code = _code()
    assert session["RUNS"] == RUNS and {r[0] for r in RUNS} == {n for n, row in REGISTRY.items() if row.vlm}
    ward = json.loads((REPO / "configs/phase2/baselines/ward-0.8b.json").read_text(encoding="utf-8"))
    assert ward["vllm"]["max_num_seqs"] == 1  # else WARD's two runs would not differ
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
    """The notebook's names before its first check, in an empty checkout, with fake commands: ``codes`` holds each native check's exit
    code, ``run_codes`` that of each pilot (0 if not named), and a check writes its result unless it crashes or is refused."""
    monkeypatch.chdir(tmp_path)

    def logged(log, *cmd):
        name = cmd[cmd.index("--baseline") + 1]
        space["asked"].append(log)
        if "calibrate" in cmd:
            space["given"].append(json.loads(cmd[cmd.index("--vllm") + 1]) if "--vllm" in cmd else {})
            Path("results/phase2/subsets").mkdir(parents=True, exist_ok=True)
            return space["run_codes"].get(log, 0)
        code = space["codes"][name]
        if code in (0, 3):
            Path("results/phase2/native_check").mkdir(parents=True, exist_ok=True)
            Path(f"results/phase2/native_check/{name}.json").write_text(name)
        return code

    space = copy | {"run": lambda *cmd, check=True: 0, "logged": logged, "codes": {"webagentguard-4b": 0, "ward-0.8b": 0},
                    "run_codes": {}, "given": [], "asked": [], "problems": [], "PY": ["python", "-m"], "GPU": "A100",
                    "MAX_HOURS": 1.5, "START": time.time(), "COMMIT": "c" * 40, "OUT": str(tmp_path / "drive"), "IMAGES": "images",
                    "LOCAL": "slice"}
    (tmp_path / "drive").mkdir()
    exec(re.search(r"^BEFORE = .*?^\]\nSUBSETS = [^\n]+", _code(), re.DOTALL | re.MULTILINE)[0], space)  # noqa: S102
    return space


def run_cells(space, *texts: str) -> list[str]:
    """Run the cells that hold these texts, and give the check results that are on Drive after them."""
    for text in texts:
        exec(compile(_cell(text), NAME, "exec"), space)  # noqa: S102
    return sorted(p.name for p in Path(space["OUT"], "native_check").glob("*"))


WAG_CHECK, PILOTS, WARD_CHECK = "def native_check(", "'calibrate'", "native_check('ward-0.8b')"
LOGS = ["webagentguard-4b-20-config", "webagentguard-4b-100-config", "ward-0.8b-20-config", "ward-0.8b-20-default-seqs",
        "ward-0.8b-100-config", "qwen3-vl-4b-judge-20-config", "qwen3-vl-4b-judge-100-config"]


@pytest.mark.parametrize(("code", "says"), [(1, "could not run (exit 1)"), (2, "could not run (exit 2)"), (3, "did NOT pass")])
def test_a_crashed_check_is_not_a_failed_one_and_has_no_result_to_copy(session, code, says):
    session["codes"]["webagentguard-4b"] = code
    assert run_cells(session, WAG_CHECK) == (["webagentguard-4b.json"] if code == 3 else [])
    problem, = session["problems"]
    assert says in problem and "webagentguard-4b" in problem


def test_a_session_without_problems_runs_both_checks_and_every_pilot(session):
    assert run_cells(session, WAG_CHECK, PILOTS, WARD_CHECK) == ["ward-0.8b.json", "webagentguard-4b.json"]
    assert session["asked"] == ["native-check-webagentguard-4b", *LOGS, "native-check-ward-0.8b"] and session["problems"] == []
    assert session["given"] == [changes for *_, changes in RUNS]


def test_a_model_that_does_not_load_has_no_pilots_and_the_others_still_run(session):
    session["codes"]["webagentguard-4b"] = 1
    run_cells(session, WAG_CHECK, PILOTS)
    assert session["asked"] == ["native-check-webagentguard-4b", *LOGS[2:]] and len(session["problems"]) == 3


def test_a_check_that_did_not_pass_does_not_stop_the_pilots(session):
    session["codes"]["webagentguard-4b"] = 3
    run_cells(session, WAG_CHECK, PILOTS)
    assert session["asked"][1:] == LOGS and len(session["problems"]) == 1


def test_a_pilot_that_fails_is_named_and_the_next_one_starts(session):
    session["run_codes"]["ward-0.8b-20-default-seqs"] = 1
    run_cells(session, WAG_CHECK, PILOTS)
    problem, = session["problems"]
    assert session["asked"][1:] == LOGS and "exit 1: ward-0.8b native, 20 pages, vLLM settings {'max_num_seqs': None}" in problem


def test_no_pilot_starts_after_the_time_limit(session):
    session["START"] -= 2 * 3600
    run_cells(session, WAG_CHECK, PILOTS)
    assert session["asked"] == ["native-check-webagentguard-4b"] and len(session["problems"]) == len(RUNS)


def report_rows(**changes) -> list[dict]:
    """What ``bench pilot`` prints for the required runs. ``changes`` go to the first."""
    rows = [{"baseline": b, "input_mode": m, "n_items": n, "batch_size": 1, "repeat": 1, "vllm_changes": v or None, "pages_timed": n,
             "seconds_per_page": 1.5, "folder": f"results/phase2/subsets/{b}/{m}/{n}{'-seqs' if v else ''}"} for b, m, n, v in RUNS]
    rows[0] |= changes
    return rows


def effect(**changes) -> dict:
    return {"baseline": "ward-0.8b", "n_items": [20, 20], "repeats": [1, 1], "vllm_changes": [None, {"max_num_seqs": None}], "pages": 20,
            "differ": 0, "other_label": 0, "largest_difference": 0.0} | changes


def final_status(space, capsys, rows, code=0, settings=None, repeat=None) -> str:
    class Report:
        returncode, stdout, stderr = code, json.dumps({
            "runs": rows, "batch_effect": [], "settings_effect": [effect() | (settings or {})],
            "repeatability": [effect(vllm_changes=[None, None], n_items=[20, 100]) | (repeat or {})]}), "error: no report"

    space["subprocess"] = type("Subprocess", (), {"run": staticmethod(lambda *a, **k: Report)})
    exec(compile(_cell("'pilot']"), NAME, "exec"), space)  # noqa: S102
    return capsys.readouterr().out


def test_complete_needs_every_required_run_with_every_page_timed(session, capsys):
    out = final_status(session, capsys, report_rows())
    assert "\nCOMPLETE" in out and "NOT COMPLETE" not in out and "SCORES DIFFER" not in out
    assert "settings_effect: ward-0.8b, runs of [20, 20] pages, vLLM settings [None, {'max_num_seqs': None}]: 0 of 20 scores differ" in out
    assert "repeatability: ward-0.8b, runs of [20, 100] pages, vLLM settings [None, None]: 0 of 20 scores differ" in out


@pytest.mark.parametrize(("which", "kind"), [("settings", "settings_effect"), ("repeat", "repeatability")])
def test_scores_that_differ_are_listed_after_the_status_however_small(session, capsys, which, kind):
    out = final_status(session, capsys, report_rows(), **{which: {"largest_difference": 1e-6}})
    assert "\nCOMPLETE" in out and out.count(f"SCORES DIFFER (report it):\n{kind}: ward-0.8b") == 1


def test_a_run_that_did_not_time_every_page_is_named_with_the_folders_to_delete(session, capsys):
    out = final_status(session, capsys, report_rows(pages_timed=7, seconds_per_page=None))
    status = out[out.index("NOT COMPLETE"):]
    assert "7 of 20 pages timed" in status and "as configured" in status
    assert "results/phase2/subsets/webagentguard-4b/native/20" in status
    assert f"{session['OUT']}/subsets/webagentguard-4b/native/20" in status
    assert "ward" not in status


def test_a_required_run_that_is_not_in_the_report_is_named(session, capsys):
    rows = [r for r in report_rows() if not r["vllm_changes"]]  # the run with the config's settings does not stand in for it
    out = final_status(session, capsys, rows)
    status = out[out.index("NOT COMPLETE"):]
    assert status.count("no finished run") == 1 and "ward-0.8b native, 20 pages, vLLM settings {'max_num_seqs': None}" in status


def test_an_earlier_problem_or_a_missing_report_is_not_complete(session, capsys):
    session["problems"].append("native check could not run (exit 1): webagentguard-4b")
    assert "NOT COMPLETE:\nnative check could not run" in final_status(session, capsys, report_rows())
    session["problems"].clear()
    assert "NOT COMPLETE:\nno report" in final_status(session, capsys, [], code=2)


# --- the logs ---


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
