"""The 8B teacher-check Colab notebook's structure (pure JSON checks; nothing is run): val only,
8B model, A100 40 GB, checked dataset, memory sampled, then the pre-registered rule."""

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NB = REPO / "notebooks" / "v2_teacher_8b_check_colab.ipynb"
V1_SHA = "b8223315c61272d231ead79ddb26aec0f444d0a5cc092cd36dfcb3c61a115d9a"


def _code() -> list[str]:
    cells = json.loads(NB.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def _at(text: str) -> int:
    return next(i for i, src in enumerate(_code()) if text in src)


def test_scores_8b_then_applies_the_rule():
    score = _at("'--model', 'qwen3_vl_8b'")
    rule = _at("promptshield.distill.teacher_check")
    assert score < rule


def test_val_only_no_test_split_anywhere():
    code = "\n".join(_code())
    assert "'--split'" not in code and "--bridge" not in code and "--ledger" not in code
    assert "must be val only" in code


def test_gpu_dataset_and_memory_checks():
    code = "\n".join(_code())
    assert "'A100' not in gpu" in code and "MIN_GPU_MIB = 40_000" in code
    assert V1_SHA in code and "colab_unpack.py" in code
    assert "memory.used" in code and "gpu_memory.json" in code


def test_setup_is_checked_and_has_no_shell_magics():
    for src in _code():
        for line in src.splitlines():
            assert not line.lstrip().startswith(("!", "%")), line
    code = "\n".join(_code())
    assert "subprocess.run(cmd, check=True" in code
    assert "BRANCH = 'teacher-8b-check'" in code
