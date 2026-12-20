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


def test_notebook_runs_only_set_f2_and_never_reruns_f1():
    # Amendment A1: F1 (set F) is recorded and never re-run; F2 is the only pass.
    code = _code()
    assert re.findall(r"'--set', '(\w+)'", code) == ["F2"]
    assert "F1 is recorded (results/v2-agent/engine/F/) and never" in code
    assert "'--group', 'agent'" in code and "'--group', 'ml'" not in code
    for forbidden in ("test_id", "test_ood", "injected", "guard", "mask"):
        assert forbidden not in code, forbidden
    assert code.count("open(local, 'rb') as src, open(dst, 'xb')") == 1  # Drive copies never overwrite


def test_notebook_has_no_outputs():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")


def test_notebook_passes_the_fixed_l1_digest_and_uses_current_spend():
    # Codex P2 on #81: the F2 runner gets the fixed recorded digest, never a hash computed at run time.
    code = _code()
    assert "'--l1-sha256', L1_RECORDED" in code and "L1_SHA256" not in code
    assert "L1_RECORDED = 'd86250dbca0123c3157303ab24a9bf8c7f95062cac34d1d47239db0ae4d00b4c'" in code
    assert code.count("'--spent', spent_now()") == 1  # the F2 launch only
    assert "str(UNITS_SPENT)" not in code


def test_notebook_never_probes_or_locks_and_stops_without_the_recorded_l1():
    # Codex P2 on #81: no probe or relock branch; a missing or different recorded L1 stops the notebook.
    code = _code()
    for forbidden in ("'promptshield.agent.engine'", "probe(", "'lock'", "'probe-status'", ".attempt"):
        assert forbidden not in code, forbidden
    copy = code.index("shutil.copyfile(L1_DRIVE, L1)")
    assert "except OSError" in code[copy:copy + 200]
    assert "for where, path in (('Drive', L1_DRIVE), ('local', L1)):" in code
    assert "if sha(path) != L1_RECORDED:" in code
    assert "'results/v2-agent/tasks-F2.jsonl', 'configs/agent/suffix_a1.json'" in code


def test_notebook_claims_f2_on_drive_before_launch_and_never_resumes():
    # Codex P2 on #81: a claim marker on Drive before the runner; an existing marker refuses F2.
    code = _code()
    refuse = code.index("if os.path.exists(F2_CLAIM) or os.path.exists(F2_DRIVE) or os.path.exists(F2_VM):")
    claim = code.index("with open(F2_CLAIM, 'x') as f:")
    launch = code.index("'promptshield.agent.episodes', 'run', '--set', 'F2'")
    assert refuse < claim < launch
    assert "os.fsync(f.fileno())" in code[claim:launch]
    assert "copytree" not in code and "resuming" not in code
