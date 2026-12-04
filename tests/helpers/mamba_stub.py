"""A CPU stand-in for mamba-ssm's ``selective_scan_fn`` (its pure-torch reference algorithm), so the
MambaVision remote code can be loaded and shape-checked on the Mac. Never used for timing."""

import sys
import types

import torch
import torch.nn.functional as F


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


def install(monkeypatch) -> None:
    """Register fake ``mamba_ssm.ops.selective_scan_interface`` modules for one test."""
    names = ("mamba_ssm", "mamba_ssm.ops", "mamba_ssm.ops.selective_scan_interface")
    mods = {n: types.ModuleType(n) for n in names}
    mods[names[-1]].selective_scan_fn = selective_scan_ref
    for n, m in mods.items():
        monkeypatch.setitem(sys.modules, n, m)
