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
