"""The timing-pilot notebook (issue #130): pinned, and it runs only the pilots and the native-protocol checks."""

import json
import re
from pathlib import Path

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
