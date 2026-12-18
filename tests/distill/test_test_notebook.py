"""The Stage A test-scoring Colab notebook's structure (pure JSON checks; nothing is run): the lock check
first, each run scored at most once and published with a verified DONE, latency once, no metric."""

import ast
import json
from pathlib import Path

from promptshield.distill import test_lock

REPO = Path(__file__).resolve().parents[2]
NB = REPO / "notebooks" / "v2_distill_test_colab.ipynb"
V1_SHA = "b8223315c61272d231ead79ddb26aec0f444d0a5cc092cd36dfcb3c61a115d9a"


def _code() -> list[str]:
    cells = json.loads(NB.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def _at(text: str) -> int:
    return next(i for i, src in enumerate(_code()) if text in src)


def test_runs_are_the_locked_nine_in_order():
    first = _code()[0]
    runs = next(ast.literal_eval(n.value) for n in ast.walk(ast.parse(first))
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "RUNS")
    assert tuple(runs) == test_lock.RUNS


def test_order_lock_check_then_score_then_latency():
    lock = _at("'promptshield.distill.test_lock', 'check', '--commit', COMMIT")
    score = _at("'promptshield.distill.score_test', 'score'")
    latency = _at("'promptshield.distill.latency'")
    assert lock < score < latency
    loop = _code()[score]
    assert loop.index("'status'") < loop.index("'score'") < loop.index("'publish'")
    assert "if state == 'done':" in loop and "continue" in loop  # a scored run is never scored again
    assert "elif state != 'absent':" in loop


def test_scoring_and_latency_pass_commit_and_no_dest():
    loop = _code()[_at("'promptshield.distill.score_test', 'score'")]
    assert "'--commit', COMMIT" in loop and "--dest" not in loop  # the Drive root is fixed in code
    cell = _code()[_at("'promptshield.distill.latency'")]
    assert "'--commit', COMMIT" in cell


def test_claimed_or_partial_runs_are_recovered_before_any_rescore():
    loop = _code()[_at("'promptshield.distill.score_test', 'score'")]
    recover = loop.index("'recover'")
    assert loop.index("if state in ('claimed', 'partial'):") < recover < loop.index("if state == 'claimed':")
    assert recover < loop.index("'score', '--run'")
    assert "if got == 'published':" in loop and "if got != 'none':" in loop


def test_markdown_states_one_session_and_the_mac_cpu_commit():
    cells = json.loads(NB.read_text(encoding="utf-8"))["cells"]
    md = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    assert "one scoring session at a time" in md.lower()
    assert "--device cpu --threads 2 --commit <COMMIT>" in md


def test_a_claimed_run_stops_unless_listed_for_retry():
    first = _code()[0]
    assert "RETRY_AFTER_CRASH = []" in first and "set(RETRY_AFTER_CRASH) <= set(RUNS)" in first
    loop = _code()[_at("'promptshield.distill.score_test', 'score'")]
    claimed = loop[loop.index("if state == 'claimed':"):loop.index("elif state != 'absent':")]
    assert "if RUN not in RETRY_AFTER_CRASH:" in claimed and "raise SystemExit" in claimed
    assert "retry = ['--retry-after-crash']" in claimed and "*retry)" in loop


def test_commit_gpu_and_dataset_are_checked():
    code = "\n".join(_code())
    assert "COMMIT = ''" in code and "re.fullmatch(r'[0-9a-f]{40}', COMMIT)" in code
    assert "'A100' not in gpu" in code
    assert V1_SHA in code and "colab_unpack.py" in code
    assert "git', 'status', '--porcelain'" in code


def test_latency_is_once_and_never_overwritten():
    cell = _code()[_at("'promptshield.distill.latency'")]
    assert "'--teacher'" in cell and "ATTEMPTS['hard-s0']" in cell
    assert "if os.path.exists(DRIVE_LAT):" in cell and "'xb'" in cell
    assert "/content/latency" in cell  # local disk first: no-clobber publishing needs hard links


def test_no_metric_and_no_verdict_in_the_notebook():
    code = "\n".join(_code()).lower()
    for word in ("auroc", "distill.verdict", "eval.evaluate", "roc_", "sklearn"):
        assert word not in code, word


def test_setup_is_checked_and_has_no_shell_magics():
    for src in _code():
        for line in src.splitlines():
            assert not line.lstrip().startswith(("!", "%")), line
    code = "\n".join(_code())
    assert "subprocess.run(cmd, check=True" in code
    assert "run('uv', 'sync', '--group', 'ml')" in code
