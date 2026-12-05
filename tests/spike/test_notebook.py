"""Task 8: the Colab spike notebook's structure (pure JSON checks; nothing is run)."""

import json
import re
from pathlib import Path

from promptshield.spike.configs import CONFIGS

REPO = Path(__file__).resolve().parents[2]
NB = REPO / "notebooks/step4a_spike_colab.ipynb"
RERUN = REPO / "notebooks/step4a_mamba_rerun_colab.ipynb"
V1_SHA = "b8223315c61272d231ead79ddb26aec0f444d0a5cc092cd36dfcb3c61a115d9a"


def _cells(nb: Path = NB):
    return json.loads(nb.read_text(encoding="utf-8"))["cells"]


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


def test_notebook_installs_mamba_into_the_venv_from_the_module():
    """The install runs as a module in the project venv (`uv run --no-sync`), never `uv pip install` in a
    shell, which resolved Colab's system Python in the 2026-12-05 spike; no causal-conv1d."""
    for nb in (NB, RERUN):
        cells = [_src(c) for c in _cells(nb) if c["cell_type"] == "code"]
        src = next(s for s in cells if "promptshield.spike.mamba_install" in s)
        assert "uv run --no-sync python -m promptshield.spike.mamba_install --log " in src and '--drive "$DRIVE"' in src
        code = "\n".join(cells)
        assert "uv pip install" not in code and "causal" not in code and "patch -p1" not in code


def test_rerun_notebook_runs_only_mambavision_after_its_gates():
    cells = _cells(RERUN)
    srcs = [_src(c) for c in cells]
    code = "\n".join(s for s, c in zip(srcs, cells, strict=True) if c["cell_type"] == "code")
    assert re.findall(r"promptshield\.spike\.run --config (\S+)", code) == ["mambavision_t"]
    out = "results/step-4/spike-rerun"
    assert f"--out {out} " in code and f"--mamba-install-log {out}/mamba_install.log" in code

    def at(text):
        return next(i for i, s in enumerate(srcs) if text in s)

    guard, clone, gpu = at("R_GPU_NOW = None"), at("git clone"), at("'promptshield.gpu'")
    install, run, ref = at("spike.mamba_install"), at("spike.run --config"), at("spike.ref_scan_timing")
    merge = at("spike.report")
    assert guard < clone < gpu < install < run < ref < merge
    assert "SystemExit" in srcs[guard] and "COLAB_TEXT_NOW = None" in srcs[guard]
    assert "raise SystemExit" in srcs[gpu]
    assert "FIRST['gpu'] !=" not in code and "!= FIRST" not in code  # any supported GPU, any rate (2026-12-05)
    assert "--r-gpu {R_GPU_NOW}" in srcs[ref]
    assert "cp -n results/step-4/spike/part-$c.json" in code
    for name in ("resnet50", "deit_s16", "resnet50_kan", "resnet50_mlp"):
        assert name in srcs[run]
    assert "'--prior-report', 'results/step-4/spike/spike.json'" in srcs[merge]
    assert "str(FIRST['n_units'])" in srcs[merge] and "'--r-gpu', str(R_GPU_NOW)" in srcs[merge]
    assert "'--colab-text', COLAB_TEXT_NOW" in srcs[merge]
    assert f"--sha256 {V1_SHA}" in code
    assert 'test ! -e "$DRIVE/results/step-4-spike-rerun"' in code


def test_main_notebook_stops_on_an_unsupported_gpu_before_any_run():
    cells = _cells()
    srcs = [_src(c) for c in cells]
    gpu = next(i for i, s in enumerate(srcs) if "'promptshield.gpu'" in s)
    sync = next(i for i, s in enumerate(srcs) if "uv sync --group ml" in s)
    install = next(i for i, s in enumerate(srcs) if "spike.mamba_install" in s)
    assert sync < gpu < install and "raise SystemExit" in srcs[gpu]


def test_notebook_has_no_outputs():
    for c in _cells() + _cells(RERUN):
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
