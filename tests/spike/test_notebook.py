"""Task 8: the Colab spike notebook's structure (pure JSON checks; nothing is run)."""

import json
import re
from pathlib import Path

from promptshield.spike.configs import CONFIGS

REPO = Path(__file__).resolve().parents[2]
NB = REPO / "notebooks/step4a_spike_colab.ipynb"
V1_SHA = "b8223315c61272d231ead79ddb26aec0f444d0a5cc092cd36dfcb3c61a115d9a"


def _cells():
    return json.loads(NB.read_text(encoding="utf-8"))["cells"]


def _src(cell) -> str:
    return "".join(cell["source"])


def test_notebook_runs_every_config():
    code = [_src(c) for c in _cells() if c["cell_type"] == "code"]
    runs = [m for s in code for m in re.findall(r"promptshield\.spike\.run --config (\S+)", s)]
    assert sorted(runs) == sorted(CONFIGS)
    mamba = next(s for s in code if "--config mambavision_t" in s)
    assert "--mamba-install-log" in mamba


def test_notebook_nr_guard_before_any_run():
    cells = _cells()
    guard = next(i for i, c in enumerate(cells) if "N_UNITS = None" in _src(c))
    clone = next(i for i, c in enumerate(cells) if "git clone" in _src(c))
    first_run = next(i for i, c in enumerate(cells) if "promptshield.spike.run" in _src(c))
    assert guard < clone < first_run
    src = _src(cells[guard])
    assert "SystemExit" in src and "R_GPU = None" in src and "COLAB_TEXT = None" in src


def test_notebook_merges_and_budgets_with_n_r():
    code = "\n".join(_src(c) for c in _cells() if c["cell_type"] == "code")
    assert "promptshield.spike.report" in code and "promptshield.spike.budget" in code
    assert "str(N_UNITS)" in code and "str(R_GPU)" in code and "COLAB_TEXT" in code


def test_notebook_uses_pinned_zip_sha_and_local_disk():
    code = "\n".join(_src(c) for c in _cells())
    assert f"--sha256 {V1_SHA}" in code and "colab_unpack.py" in code
    assert "--dataset data/generated/v1" in code


def test_notebook_installs_mamba_without_stopping():
    src = next(_src(c) for c in _cells() if "mamba-ssm==" in _src(c))
    assert "--no-build-isolation" in src and "EXIT" in src and "KERNEL_CHECK" in src
    assert "configs/step4/spike.json" in src


def test_notebook_has_no_outputs():
    for c in _cells():
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
