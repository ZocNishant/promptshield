"""The mamba-ssm kernel check (DECISIONS 2026-12-05): its tolerances, and that it passes a correct scan and
fails a wrong one. Run on CPU with the reference scan standing in for the kernel."""

import pytest

pytestmark = pytest.mark.ml


def test_tolerances_follow_upstream_test():
    """mamba-ssm 2.3.2.post1 tests/ops/test_selective_scan.py, has_z False, variable B and C."""
    from promptshield.spike.mamba_check import tolerances

    expected = {"out": (6e-4, 2e-3), "du": (1.2e-3, 4e-3), "ddelta": (3e-3, 2e-2), "dA": (1e-3, 5e-3),
                "dB": (6e-4, 2e-3), "dC": (6e-4, 2e-3), "dD": (1e-3, 1e-3), "ddelta_bias": (1e-3, 1e-3)}
    fp32 = tolerances("float32")
    assert fp32.keys() == expected.keys()
    assert all(fp32[k] == pytest.approx(v) for k, v in expected.items())
    bf16 = tolerances("bfloat16")
    assert bf16["out"] == (3e-2, 5e-2) and bf16["dA"] == (3e-2, 2.5e-1) and bf16["dD"] == (3e-2, 5e-2)
    assert bf16["ddelta"] == pytest.approx((1.5e-1, 5e-1)) and bf16["du"] == (6e-2, 1e-1)


def test_check_passes_the_reference_against_itself():
    from promptshield.models.mamba_reference import selective_scan_ref
    from promptshield.spike.mamba_check import CASES, compare

    ok, lines = compare(selective_scan_ref, selective_scan_ref, "cpu")
    assert ok and len(lines) == 2 * len(CASES) * 8
    assert all(line.endswith(" ok") and "max_abs_diff 0 " in line for line in lines)


def test_check_fails_a_wrong_backward():
    """A scan with the right forward but a wrong gradient must not pass: the backward is checked too."""
    import torch

    from promptshield.models.mamba_reference import selective_scan_ref
    from promptshield.spike.mamba_check import compare

    class ScaleGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, g):
            return g * 1.5

    def wrong(u, *args, **kwargs):
        return selective_scan_ref(ScaleGrad.apply(u), *args, **kwargs)

    ok, lines = compare(wrong, selective_scan_ref, "cpu")
    failing = [line for line in lines if line.endswith("FAIL")]
    assert not ok and failing and all(" du:" in line for line in failing)
    assert all(" out:" not in line for line in failing)


def test_main_without_mamba_ssm_reports_failure(capsys):
    from promptshield.spike import mamba_check

    pytest.importorskip("torch")
    try:
        import mamba_ssm  # noqa: F401
        pytest.skip("mamba_ssm is installed here")
    except ImportError:
        pass
    assert mamba_check.main(["--device", "cpu"]) == 1
    assert capsys.readouterr().out.strip().startswith("KERNEL_CHECK failed: ModuleNotFoundError")
