"""The supported Colab GPUs (DECISIONS 2026-12-05, any supported Colab GPU): G4, A100, H100 and L4;
T4, TPUs and other GPUs are refused with a reason. Pure Python, except the last test."""

import pytest

from promptshield import gpu


@pytest.mark.parametrize(("name", "cap", "colab", "arch"), [
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", (12, 0), "G4", "sm_120"),
    ("NVIDIA A100-SXM4-40GB", (8, 0), "A100", "sm_80"),
    ("NVIDIA H100 80GB HBM3", (9, 0), "H100", "sm_90"),
    ("NVIDIA L4", (8, 9), "L4", "sm_89"),
])
def test_supported(name, cap, colab, arch):
    assert gpu.classify(name, cap) == {"gpu": name, "colab": colab, "arch": arch, "capability": f"{cap[0]}.{cap[1]}"}


def test_archs_are_the_supported_gpus():
    assert gpu.ARCHS == ("sm_120", "sm_80", "sm_90", "sm_89")


def test_t4_refused_for_bf16():
    with pytest.raises(gpu.UnsupportedGPU, match=r"Tesla T4 \(sm_75\) has no native bf16.*T4 is not supported"):
        gpu.classify("Tesla T4", (7, 5))


@pytest.mark.parametrize(("name", "cap"), [("NVIDIA B200", (10, 0)), ("NVIDIA A10G", (8, 6))])
def test_other_gpus_refused(name, cap):
    with pytest.raises(gpu.UnsupportedGPU, match="is not a supported GPU: use a Colab G4"):
        gpu.classify(name, cap)


@pytest.mark.ml
def test_no_cuda_is_refused_as_not_cuda(monkeypatch, capsys):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(gpu.UnsupportedGPU, match="TPU or CPU runtime is not CUDA"):
        gpu.current()
    assert gpu.main([]) == 2 and "unsupported runtime" in capsys.readouterr().err


def _two_devices(monkeypatch, current=0):
    """A fake VM with a supported L4 at index 0 and a T4 at index 1."""
    import types

    import torch

    names = {0: "NVIDIA L4", 1: "Tesla T4"}
    caps = {0: (8, 9), 1: (7, 5)}
    chosen = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=None: names[i])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=None: caps[i])
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda i: types.SimpleNamespace(total_memory=24 << 30, uuid=f"GPU-{i}"))
    monkeypatch.setattr(torch.cuda, "set_device", chosen.append)
    return chosen


@pytest.mark.ml
def test_resolve_checks_the_device_actually_used(monkeypatch):
    """Codex P2: with a supported device 0 and an unsupported device 1, cuda:1 is refused and cuda:0 is
    resolved, made current, and reported by index and UUID."""
    chosen = _two_devices(monkeypatch)
    rec = gpu.resolve("cuda:0")
    assert rec["device"] == "cuda:0" and rec["index"] == 0 and rec["arch"] == "sm_89" and rec["uuid"] == "GPU-0"
    assert chosen == [0]
    with pytest.raises(gpu.UnsupportedGPU, match=r"Tesla T4 \(sm_75\)"):
        gpu.resolve("cuda:1")
    assert chosen == [0]  # an unsupported device is never made current
    with pytest.raises(gpu.UnsupportedGPU, match="no CUDA device 5"):
        gpu.resolve("cuda:5")


@pytest.mark.ml
def test_plain_cuda_resolves_the_current_device(monkeypatch):
    _two_devices(monkeypatch, current=1)
    with pytest.raises(gpu.UnsupportedGPU, match="Tesla T4"):
        gpu.resolve("cuda")
    assert gpu.describe("cpu") == {"device": "cpu", "gpu": "cpu"}


@pytest.mark.parametrize("device", ["xpu:0", "xpu", "tpu", "meta", "cpu:0", "CUDA", " cuda", "cuda:x", "cuda:-1",
                                    "cuda:01", "cuda:0:1", "cuda:", "", None])
def test_only_the_allowed_devices_are_described(device):
    """Codex re-check P2: unknown accelerators and malformed CUDA strings get the controlled refusal
    (no torch needed: they are refused before torch is imported)."""
    with pytest.raises(gpu.UnsupportedGPU):
        gpu.describe(device)


def test_cpu_and_mps_are_the_test_devices():
    assert gpu.describe("cpu") == {"device": "cpu", "gpu": "cpu"}
    assert gpu.describe("mps") == {"device": "mps", "gpu": "mps"}
