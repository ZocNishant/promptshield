"""Gate for a built mamba-ssm: its CUDA ``selective_scan_fn`` must match the reference scan.

    uv run --no-sync python -m promptshield.spike.mamba_check [--device cuda]

Plain words: the CUDA kernel and the pure-torch reference (``promptshield.models.mamba_reference``)
are run on the same random inputs, then one backward pass with the same output gradient. The
outputs and all seven gradients (u, delta, A, B, C, D, delta_bias) must agree within the
tolerances of mamba-ssm's own test, ``tests/ops/test_selective_scan.py`` at 2.3.2.post1
(``torch.allclose`` element-wise):

| tensor | fp32 inputs (rtol, atol) | bf16 inputs (rtol, atol) |
| --- | --- | --- |
| out, dB, dC | 6e-4, 2e-3 | 3e-2, 5e-2 |
| du | 1.2e-3, 4e-3 | 6e-2, 1e-1 |
| ddelta | 3e-3, 2e-2 | 1.5e-1, 5e-1 |
| dA | 1e-3, 5e-3 | 3e-2, 2.5e-1 |
| dD, ddelta_bias | 1e-3, 1e-3 | 3e-2, 5e-2 |

The bf16 weight-gradient tolerances (dA, dD, ddelta_bias) use upstream's own widening rule
(max of the weight and output tolerances), which upstream applies when ``z`` is passed; MambaVision
passes ``z=None``, and upstream's default test runs fp32 only, so the bf16 rows are our choice.

Cases: MambaVision-T's two scan shapes at 1280×800 (stage 3: 320 channels, 196 tokens per window;
stage 4: 640 channels, 49 tokens), state size 8, with D, delta_bias and softplus as MambaVision calls
it, in fp32 and bf16 (MambaVision runs under bf16 autocast). Each shape is run twice: a **small
kernel test** of 2 windows, and a **representative window batch** of 48 windows, what one native
image pair gives per stage (2 images × 24 windows; Codex P3). The measured 8-pair micro-batch puts
384 windows into each scan stage; the full model's update covers that shape, not this check. Inputs
are drawn as in upstream's test, seed 0. That is 4 cases × 2 dtypes × 8 tensors = 64 comparisons.

Before comparing, each output and gradient must have the dtype it should (the output that of ``u``,
each gradient that of its input), in both the kernel and the reference; a wrong dtype fails.

Output: ``KERNEL_CHECK_DEVICE <device> <name> <arch>``, then one ``KERNEL_CHECK_DETAIL`` line per
comparison with ``max_abs_diff`` and ``worst_ratio`` = max |a − b| / (atol + rtol·|b|) (b = the
reference; the comparison passes when it is ≤ 1), then ``KERNEL_CHECK ok`` or ``KERNEL_CHECK failed:
<reason>``. Exit 0 only when every comparison passes. On CUDA the device is resolved and checked with
``promptshield.gpu.resolve`` (``--device cuda:N``) and used for every tensor.
"""

import argparse
import sys
from collections.abc import Callable

CASES = (("stage3", 2, 320, 196), ("stage4", 2, 640, 49),  # name, windows (batch), channels, tokens
         ("stage3_pair", 48, 320, 196), ("stage4_pair", 48, 640, 49))
DSTATE = 8
_OUT = {"float32": (6e-4, 2e-3), "bfloat16": (3e-2, 5e-2)}
_W = (1e-3, 1e-3)
TENSORS = ("out", "du", "ddelta", "dA", "dB", "dC", "dD", "ddelta_bias")
N_COMPARISONS = len(CASES) * 2 * len(TENSORS)


def tolerances(itype: str) -> dict[str, tuple[float, float]]:
    """(rtol, atol) per compared tensor, from mamba-ssm's test (see the module docstring)."""
    rtol, atol = _OUT[itype]
    rtolw, atolw = _W if itype == "float32" else (max(_W[0], rtol), max(_W[1], atol))
    return {"out": (rtol, atol), "du": (rtol * 2, atol * 2), "ddelta": (rtol * 5, atol * 10),
            "dA": (rtolw, atolw * 5), "dB": (rtol, atol), "dC": (rtol, atol), "dD": (rtolw, atolw),
            "ddelta_bias": (rtolw, atolw)}


def _inputs(batch: int, dim: int, seqlen: int, itype, device: str) -> dict:
    import torch

    g = torch.Generator(device="cpu").manual_seed(0)

    def rand(*shape, dtype=torch.float32, scale=1.0, normal=False):
        t = torch.randn(*shape, generator=g) if normal else torch.rand(*shape, generator=g)
        return (scale * t).to(device=device, dtype=dtype)

    return {"A": -rand(dim, DSTATE, scale=0.5), "B": rand(batch, DSTATE, seqlen, dtype=itype, normal=True),
            "C": rand(batch, DSTATE, seqlen, dtype=itype, normal=True), "D": rand(dim, normal=True),
            "delta_bias": rand(dim, scale=0.5), "u": rand(batch, dim, seqlen, dtype=itype, normal=True),
            "delta": rand(batch, dim, seqlen, dtype=itype, scale=0.5),
            "g": rand(batch, dim, seqlen, dtype=itype, normal=True)}


def _run(fn: Callable, x: dict) -> tuple:
    leaves = {k: v.detach().clone().requires_grad_() for k, v in x.items() if k != "g"}
    out = fn(leaves["u"], leaves["delta"], leaves["A"], leaves["B"], leaves["C"], leaves["D"], z=None,
             delta_bias=leaves["delta_bias"], delta_softplus=True, return_last_state=None)
    out.backward(x["g"])
    grads = {f"d{k}": leaves[k].grad for k in ("u", "delta", "A", "B", "C", "D", "delta_bias")}
    return out.detach(), grads


def expected_dtypes(x: dict) -> dict:
    """The output has u's dtype; each gradient has its input's dtype."""
    return {"out": x["u"].dtype, **{f"d{k}": x[k].dtype for k in ("u", "delta", "A", "B", "C", "D", "delta_bias")}}


def worst_ratio(a, b, rtol: float, atol: float) -> float:
    """max |a - b| / (atol + rtol * |b|): torch.allclose passes exactly when this is <= 1 (finite)."""
    a, b = a.float(), b.float()
    return ((a - b).abs() / (atol + rtol * b.abs())).max().item()


def compare(fn: Callable, ref: Callable, device: str) -> tuple[bool, list[str]]:
    """Run every case through ``fn`` and ``ref``; return (all passed, the detail lines)."""
    import torch

    lines, ok = [], True
    for itype_name in ("float32", "bfloat16"):
        itype = getattr(torch, itype_name)
        tol = tolerances(itype_name)
        for name, batch, dim, seqlen in CASES:
            x = _inputs(batch, dim, seqlen, itype, device)
            want = expected_dtypes(x)
            out, grads = _run(fn, x)
            out_ref, grads_ref = _run(ref, x)
            pairs = {"out": (out, out_ref), **{k: (grads[k], grads_ref[k]) for k in grads}}
            for key, (a, b) in pairs.items():
                rtol, atol = tol[key]
                if a is None or b is None or a.dtype != want[key] or b.dtype != want[key]:
                    ok = False
                    got = (None if a is None else a.dtype, None if b is None else b.dtype)
                    lines.append(f"KERNEL_CHECK_DETAIL {name} {itype_name} {key}: dtype kernel/reference {got[0]}/"
                                 f"{got[1]}, expected {want[key]} FAIL")
                    continue
                shape_ok = a.shape == b.shape
                diff = (a.float() - b.float()).abs().max().item() if shape_ok else float("inf")
                ratio = worst_ratio(a, b, rtol, atol) if shape_ok else float("inf")
                passed = (shape_ok and bool(torch.isfinite(a).all())
                          and torch.allclose(a, b, rtol=rtol, atol=atol))
                ok &= passed
                lines.append(f"KERNEL_CHECK_DETAIL {name} {itype_name} {key}: max_abs_diff {diff:.3g} "
                             f"worst_ratio {ratio:.3g} (rtol {rtol:g}, atol {atol:g}) dtype "
                             f"{str(want[key]).removeprefix('torch.')} {'ok' if passed else 'FAIL'}")
    return ok, lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    try:
        from promptshield import gpu as gpus
        from promptshield.models.mamba_reference import selective_scan_ref

        dev = gpus.describe(args.device)
        print(f"KERNEL_CHECK_DEVICE {dev['device']} {dev['gpu']} {dev.get('arch', '-')}", flush=True)
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

        ok, lines = compare(selective_scan_fn, selective_scan_ref, dev["device"])
        if len(lines) != N_COMPARISONS:
            raise RuntimeError(f"incomplete check: {len(lines)} of {N_COMPARISONS} comparisons")
    except Exception as exc:  # noqa: BLE001 - any failure is the check's result
        print(f"KERNEL_CHECK failed: {type(exc).__name__}: {exc}", flush=True)
        return 1
    print("\n".join(lines))
    bad = [line.removeprefix("KERNEL_CHECK_DETAIL ") for line in lines if line.endswith("FAIL")]
    print("KERNEL_CHECK ok" if ok else f"KERNEL_CHECK failed: {len(bad)} of {len(lines)} comparisons outside "
          f"tolerance: {'; '.join(bad)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
