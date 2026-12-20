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


def test_notebook_gates_f_on_the_hashed_l1_and_uses_current_spend():
    code = _code()
    assert "'--l1-sha256', L1_SHA256" in code and "L1_SHA256 = sha(os.path.join(OUT, 'l1.json'))" in code
    assert code.count("'--spent', spent_now()") == 2  # the L1 fallback decision and the F2 launch
    assert "str(UNITS_SPENT)" not in code
    assert "'probe-status'" in code and "inconclusive" in code


def test_notebook_writes_the_attempt_marker_to_drive_before_the_probe_child():
    # PR #75 final fixes: the one-probe rule survives a lost runtime.
    code = _code()
    refuse = code.index("elif os.path.exists(marker):")
    write = code.index("with open(marker, 'x') as f:")
    child = code.index("'promptshield.agent.engine', 'probe', '--backend'")
    assert code.index("marker = os.path.join(OUT,") < refuse < write < child
    assert "os.fsync(f.fileno())" in code[write:child]


def test_notebook_costs_the_fallback_at_the_episode_path_rate():
    code = _code()
    assert "probe('transformers', 'rate')" in code and "'--rate-transformers', transformers_rate" in code


def test_notebook_reuses_the_recorded_l1_and_never_probes_again():
    # Amendment A1: F2 reuses L1 d86250db…0b4c; a missing or different L1 on Drive stops the notebook.
    code = _code()
    assert "L1_RECORDED = 'd86250dbca0123c3157303ab24a9bf8c7f95062cac34d1d47239db0ae4d00b4c'" in code
    missing = code.index("if not os.path.exists(os.path.join(OUT, 'l1.json')):")
    assert missing < code.index("vllm_probe, vllm_loaded = probe('vllm')")
    assert "if L1_SHA256 != L1_RECORDED:" in code
    assert "'results/v2-agent/tasks-F2.jsonl', 'configs/agent/suffix_a1.json'" in code
