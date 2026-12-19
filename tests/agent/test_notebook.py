"""The engine-lock notebook: pinned, and it can only run the probe, L1 and the clean F pass."""

import json
import re

from promptshield.agent import pins

NB = pins.REPO / "notebooks/v2_agent_engine_colab.ipynb"


def _code() -> str:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_notebook_is_pinned():
    pinned = json.loads((pins.REPO / "configs/notebook_pins.json").read_text(encoding="utf-8"))
    assert "notebooks/v2_agent_engine_colab.ipynb" in pinned


def test_notebook_runs_only_the_probe_lock_and_set_f():
    code = _code()
    assert re.findall(r"'--set', '(\w+)'", code) == ["F"]
    assert "'--group', 'agent'" in code and "'--group', 'ml'" not in code
    for forbidden in ("test_id", "test_ood", "injected", "guard", "mask"):
        assert forbidden not in code, forbidden
    assert code.count("open(local, 'rb') as src, open(dst, 'xb')") == 1  # Drive copies never overwrite


def test_notebook_has_no_outputs():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")
