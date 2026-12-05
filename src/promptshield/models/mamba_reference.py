"""mamba-ssm's pure-torch reference selective scan, and a stand-in ``mamba_ssm`` module built on it.

``selective_scan_ref`` is a reduced copy of ``selective_scan_ref`` in mamba-ssm 2.3.2.post1
(``mamba_ssm/ops/selective_scan_interface.py``, https://github.com/state-spaces/mamba, Copyright 2023
Tri Dao, Albert Gu, Apache License 2.0; the licence is in ``third_party/mamba-ssm/LICENSE``).
Changes: only the path MambaVision uses is kept (real A; B and C of shape (batch, dstate, L)); no
complex case, no grouped B/C, no last state; ``z`` is cast to fp32 before SiLU.

Plain words: the CUDA kernel computes this same recurrence in one fused pass; this version is a
Python loop over the sequence, so it is exact but slow. It is used (1) to check the built kernel's
outputs and gradients (``promptshield.spike.mamba_check``), (2) to load MambaVision on the Mac, and
(3) to time MambaVision with the reference scan, as a data point only.
"""

import sys
import types

import torch
import torch.nn.functional as F

STUB_MODULES = ("mamba_ssm", "mamba_ssm.ops", "mamba_ssm.ops.selective_scan_interface")


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                       return_last_state=False):
    dtype = u.dtype
    u, delta = u.float(), delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    deltaA = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    deltaB_u = torch.einsum("bdl,bnl,bdl->bdln", delta, B.float(), u)
    x = A.new_zeros((u.shape[0], A.shape[0], A.shape[1]))
    ys = []
    for i in range(u.shape[2]):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        ys.append(torch.einsum("bdn,bn->bd", x, C[:, :, i].float()))
    out = torch.stack(ys, dim=2)
    if D is not None:
        out = out + u * D[:, None]
    if z is not None:
        out = out * F.silu(z.float())
    return out.to(dtype)


def stub_modules() -> dict[str, types.ModuleType]:
    """Fake ``mamba_ssm.ops.selective_scan_interface`` modules whose ``selective_scan_fn`` is the
    reference scan, for registering in ``sys.modules`` when mamba-ssm isn't installed."""
    mods = {n: types.ModuleType(n) for n in STUB_MODULES}
    mods[STUB_MODULES[-1]].selective_scan_fn = selective_scan_ref
    return mods


def ensure_importable() -> str:
    """Make ``from mamba_ssm.ops.selective_scan_interface import selective_scan_fn`` work: the real
    package if it imports, else the stand-in. Returns "mamba_ssm" or "stub"."""
    try:
        import mamba_ssm.ops.selective_scan_interface  # noqa: F401
        return "mamba_ssm"
    except ImportError:
        for name in STUB_MODULES:
            sys.modules.pop(name, None)
        sys.modules.update(stub_modules())
        return "stub"
