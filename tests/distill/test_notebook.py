"""The teacher-scoring Colab notebook's structure (pure JSON checks; nothing is run): pilot, then the
1.5 s/image stop, then the bridge and its stop, then the train run with the bridge record."""

import json
from pathlib import Path

from promptshield.baselines import judge_train as jt

REPO = Path(__file__).resolve().parents[2]
NB = REPO / "notebooks" / "v2_distill_teacher_colab.ipynb"
V1_SHA = "b8223315c61272d231ead79ddb26aec0f444d0a5cc092cd36dfcb3c61a115d9a"


def _code() -> list[str]:
    cells = json.loads(NB.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def _at(text: str) -> int:
    return next(i for i, src in enumerate(_code()) if text in src)


def test_order_pilot_then_bridge_then_train():
    pilot = _at("'--limit', str(PILOT_N)")
    bridge = _at("'--bridge-val', 'results/step-3/qwen3_vl_4b/predictions-val.jsonl'")
    train = _at("'--pilot', pilot_path, '--bridge', bridge_path")
    assert pilot < bridge < train


def test_each_gate_stops_the_notebook():
    pilot = _code()[_at("'--limit', str(PILOT_N)")]
    assert "if not pilot['pass']:" in pilot and "raise SystemExit" in pilot
    bridge = _code()[_at("'--bridge-val'")]
    assert "not report['passed']" in bridge and "raise SystemExit" in bridge
    assert jt.PILOT_MAX_S_PER_IMAGE == 1.5


def test_pilot_is_100_images_and_dataset_is_checked():
    code = "\n".join(_code())
    assert "PILOT_N = 100" in code
    assert V1_SHA in code and "colab_unpack.py" in code
    assert "'A100' not in gpu" in code


def test_bridge_uses_its_own_new_cache():
    bridge = _code()[_at("'--bridge-val'")]
    assert "'/content/qwen_bridge_cache'" in bridge and "CACHE," not in bridge


def test_setup_is_checked_and_has_no_shell_magics():
    """Codex round 1 (P3): no `!` or `%` magics, whose exit codes nothing checks; setup uses check=True."""
    for src in _code():
        for line in src.splitlines():
            assert not line.lstrip().startswith(("!", "%")), line
    code = "\n".join(_code())
    assert "subprocess.run(cmd, check=True" in code
    assert "run('uv', 'sync', '--group', 'ml')" in code
    assert "run('uv', 'run', '--no-sync', 'python', 'scripts/colab_unpack.py'" in code


def test_train_ledger_is_written_directly_to_drive():
    code = "\n".join(_code())
    assert "LEDGER = os.path.join(DRIVE, 'judges', 'qwen3_vl_4b-train-ledger.jsonl')" in code
    assert code.count("'--ledger', LEDGER") == 2  # the pilot and the train run
    assert "attempts.jsonl" not in code  # never copied: no stale copy can be restored over it
