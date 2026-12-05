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
    assert ok and len(lines) == 2 * len(CASES) * 8 == 64
    assert all(line.endswith(" ok") and "max_abs_diff 0 worst_ratio 0 " in line for line in lines)
    assert sum(" stage3_pair " in line for line in lines) == 16  # the 48-window batch, both dtypes


def test_cases_include_a_representative_window_batch():
    """Codex P3: one native image pair gives 48 windows per stage (2 images x 24 windows)."""
    from promptshield.spike.mamba_check import CASES, N_COMPARISONS

    assert ("stage3_pair", 48, 320, 196) in CASES and ("stage4_pair", 48, 640, 49) in CASES
    assert N_COMPARISONS == 64


def test_worst_ratio_is_the_allclose_bound():
    import torch

    from promptshield.spike.mamba_check import worst_ratio

    b = torch.tensor([339.0, 1.0])
    a = b + torch.tensor([0.25, 0.0])
    assert worst_ratio(a, b, 1e-3, 5e-3) == pytest.approx(0.25 / (5e-3 + 1e-3 * 339.0), rel=1e-4)
    assert worst_ratio(a, b, 1e-3, 5e-3) <= 1 and torch.allclose(a, b, rtol=1e-3, atol=5e-3)
    assert worst_ratio(b + 1, b, 1e-3, 5e-3) > 1


def test_check_fails_a_wrong_output_dtype():
    """Codex P3: a kernel returning fp32 for bf16 inputs fails on dtype, before any cast."""
    from promptshield.models.mamba_reference import selective_scan_ref
    from promptshield.spike.mamba_check import compare

    def upcast(u, *args, **kwargs):
        return selective_scan_ref(u, *args, **kwargs).float()

    ok, lines = compare(upcast, selective_scan_ref, "cpu")
    failing = [line for line in lines if line.endswith("FAIL")]
    assert not ok and failing and all("bfloat16 out: dtype kernel/reference torch.float32/torch.bfloat16" in line
                                      for line in failing)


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
    out = capsys.readouterr().out.strip().splitlines()
    assert out[0] == "KERNEL_CHECK_DEVICE cpu cpu -" and out[-1].startswith("KERNEL_CHECK failed: ModuleNotFoundError")
