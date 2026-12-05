"""Task 8: the Colab notebooks' structure (pure JSON checks; nothing is run). Codex P1 (2026-12-05): every
output goes to a new session folder, committed results are read only as explicit prior inputs, every
command is a recorded step, and the export is gated on the steps."""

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


def _code(nb: Path) -> str:
    return "\n".join(_src(c) for c in _cells(nb) if c["cell_type"] == "code")


def _at(nb: Path, text: str) -> int:
    return next(i for i, c in enumerate(_cells(nb)) if text in _src(c))


def test_notebook_runs_every_config_as_a_step_into_the_session():
    code = _code(NB)
    runs = re.findall(r"step\('run-(\w+)', 'python', '-m', 'promptshield\.spike\.run', '--config', '(\w+)'", code)
    assert sorted(a for a, b in runs if a == b) == sorted(CONFIGS) and len(runs) == len(CONFIGS)
    assert code.count("'--session', SESSION") >= len(CONFIGS)


def test_outputs_only_in_the_session_folder_and_prior_inputs_explicit():
    for nb in (NB, RERUN):
        code = _code(nb)
        assert "--out results/step-4" not in code and "cp -n" not in code and "cp -r" not in code
        assert "'--out', SESSION" in code  # the budget writes beside the report, in the session
        assert "results/step-4/spike/" not in code  # the committed first run is never an output or an input
        assert "'--root', 'results/step-4/sessions'" in code


def test_session_starts_after_the_guard_and_before_any_step():
    for nb, guard in ((NB, "N_UNITS = None"), (RERUN, "R_GPU_NOW = None")):
        g, clone, start = _at(nb, guard), _at(nb, "git clone"), _at(nb, "spike.session', 'start'")
        install, first_run = _at(nb, "spike.mamba_install"), _at(nb, "promptshield.spike.run'")
        report, export = _at(nb, "promptshield.spike.report'"), _at(nb, "'export'")
        assert g < clone < start < install < first_run < report < export
        assert "SystemExit" in _src(_cells(nb)[g]) and "raise SystemExit" in _src(_cells(nb)[start])


def test_every_command_is_a_recorded_step():
    for nb in (NB, RERUN):
        code = _code(nb)
        for module in ("spike.mamba_install", "spike.run", "spike.report", "spike.budget"):
            assert re.search(rf"step\('[\w-]+', 'python', '-m', 'promptshield\.{module}'", code), module
        assert "uv pip install" not in code and "causal" not in code and "patch -p1" not in code


def test_export_is_gated_on_the_steps_and_files():
    for nb, runs in ((NB, CONFIGS), (RERUN, ["mambavision_t"])):
        src = _src(_cells(nb)[_at(nb, "'export'")])
        assert "'--require', 'install:0,1'" in src and "'--require', 'report:0'" in src
        assert "'--require', 'budget:0'" in src and "raise SystemExit" in src
        for c in runs:
            assert f"'--require', 'run-{c}:0'" in src and f"'--file', 'part-{c}.json'" in src
        assert "step-4-sessions" in src


def test_rerun_reads_the_committed_report_only_as_prior():
    code = _code(RERUN)
    assert re.findall(r"'--config', '(\w+)'", code) == ["mambavision_t"]
    assert "PRIOR = 'results/step-4/spike-rerun/spike.json'" in code and "'--prior-report', PRIOR" in code
    assert "'--r-gpu', str(R_GPU_NOW)" in code and "'--colab-text', COLAB_TEXT_NOW" in code
    assert "step('ref-scan', 'python', '-m', 'promptshield.spike.ref_scan_timing'" in code
    assert "'--require', 'ref-scan:0'" in code


def test_notebook_uses_pinned_zip_sha_and_local_disk():
    for nb in (NB, RERUN):
        code = _code(nb)
        assert f"--sha256 {V1_SHA}" in code and "colab_unpack.py" in code and "'data/generated/v1'" in code


def test_notebook_has_no_outputs():
    for c in _cells() + _cells(RERUN):
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None


def test_both_notebooks_are_historical():
    """PR #33 review closed after the re-check: the spike notebooks are frozen; their first cell raises and
    names the follow-up issue with the two known gaps."""
    for nb in (NB, RERUN):
        first = _cells(nb)[0]
        assert first["cell_type"] == "code" and "raise RuntimeError(" in _src(first)
        assert "https://github.com/ZocNishant/promptshield/issues/34" in _src(first)
        code = _src(first)
        assert code.lstrip().splitlines()[1].startswith("raise RuntimeError(")  # first statement after a comment
        assert "historical" in code and "prior-report" in code and "same-VM uptime" in code
