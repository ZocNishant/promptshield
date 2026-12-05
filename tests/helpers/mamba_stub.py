"""Register the reference-scan stand-in for ``mamba_ssm`` for one test (``monkeypatch`` undoes it),
so the MambaVision remote code loads on the Mac. Never used for timing."""

import sys

from promptshield.models.mamba_reference import selective_scan_ref, stub_modules

__all__ = ["install", "selective_scan_ref"]


def install(monkeypatch) -> None:
    """Register fake ``mamba_ssm.ops.selective_scan_interface`` modules for one test."""
    for n, m in stub_modules().items():
        monkeypatch.setitem(sys.modules, n, m)
