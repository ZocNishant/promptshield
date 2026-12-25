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


def test_failed_checks_and_the_time_limit_reach_the_final_status():
    cells = ["".join(c["source"]) for c in _notebook()["cells"] if c["cell_type"] == "code"]
    checks, = [c for c in cells if "'native-check'" in c]
    assert checks.index("MAX_HOURS") < checks.index("'native-check'")
    assert "problems.append(f'native check did NOT pass: " in checks and "problems.append(f'native check could not run" in checks
    assert "NOT COMPLETE" in cells[-1] and "problems" in cells[-1]
