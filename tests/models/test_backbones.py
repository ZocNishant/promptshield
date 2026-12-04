"""Task 3: backbones at native 1280x800 -> (B, C, 25, 40); a wrong grid is a failure, never adapted."""

from pathlib import Path

import pytest

from promptshield.models.geometry import mambavision_window_padding, stage_resolutions


def test_stage_resolutions_native():
    assert stage_resolutions(800, 1280) == [(200, 320), (100, 160), (50, 80), (25, 40)]


def test_mambavision_window_padding_native():
    """MambaVision-T-1K windows [8, 8, 14, 7]; stages 2 and 3 are its attention stages."""
    pads = mambavision_window_padding(800, 1280, [8, 8, 14, 7], transformer_stages=(2, 3))
    assert pads == [
        {"stage": 2, "hw": [50, 80], "window": 14, "pad_bottom": 6, "pad_right": 4},
        {"stage": 3, "hw": [25, 40], "window": 7, "pad_bottom": 3, "pad_right": 2},
    ]
    assert mambavision_window_padding(224, 224, [8, 8, 14, 7], (2, 3))[0]["pad_bottom"] == 0


def _cfg():
    from promptshield.spike.configs import load_spike_config

    return load_spike_config()


@pytest.mark.ml
def test_resnet50_native_grid():
    import torch

    from promptshield.models.backbones import build_backbone

    model, c, info = build_backbone("resnet50", pretrained=False, cfg=_cfg())
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 800, 1280)).shape == (1, 2048, 25, 40)
    assert c == 2048 and info["frozen_bn"] == 53


@pytest.mark.ml
def test_deit_native_grid_and_sdpa():
    import torch

    from promptshield.models.backbones import build_backbone

    model, c, info = build_backbone("deit_s16", pretrained=False, cfg=_cfg())
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 800, 1280)).shape == (1, 384, 25, 40)
    assert c == 384 and info["fused_attn"] is True and info["tokens"] == 4000
    assert all(blk.attn.fused_attn for blk in model.vit.blocks)


@pytest.mark.ml
def test_wrong_input_size_is_failure_not_adapted():
    import torch

    from promptshield.models.backbones import BackboneFailure, build_backbone

    model, _, _ = build_backbone("resnet50", pretrained=False, cfg=_cfg())
    with torch.no_grad(), pytest.raises(BackboneFailure, match=r"\(7, 7\)"):
        model(torch.zeros(1, 3, 224, 224))


@pytest.mark.ml
def test_unknown_backbone_refused():
    from promptshield.models.backbones import build_backbone
    from promptshield.spike.configs import SpikeInputError

    with pytest.raises(SpikeInputError):
        build_backbone("vgg", pretrained=False, cfg=_cfg())


@pytest.mark.slow
@pytest.mark.ml
def test_deit_pretrained_pinned_loads_with_interpolated_pos_embed():
    """Downloads the pinned DeiT-S weights (~90 MB) once."""
    import torch

    from promptshield.models.backbones import build_backbone

    model, _, info = build_backbone("deit_s16", pretrained=True, cfg=_cfg())
    assert model.vit.pos_embed.shape == (1, 4001, 384)
    assert len(info["weights_sha256"]) == 64 and info["pos_embed_interpolated_from"] == [14, 14]
    with torch.no_grad():
        assert torch.isfinite(model(torch.zeros(1, 3, 800, 1280))).all()


@pytest.mark.ml
def test_mambavision_native_grid():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("MambaVision needs CUDA (mamba-ssm)")
    pytest.importorskip("mamba_ssm")
    from promptshield.models.backbones import build_backbone

    model, c, info = build_backbone("mambavision_t", pretrained=True, cfg=_cfg())
    model = model.cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert model(torch.zeros(1, 3, 800, 1280, device="cuda")).shape == (1, 640, 25, 40)
    assert c == 640 and info["remote_code_sha256"]


@pytest.mark.slow
@pytest.mark.ml
@pytest.mark.xfail(strict=True, raises=Exception,
                   reason="2026-12-04: the pinned MambaVision remote code fails under transformers 5.x "
                          "(AttributeError: 'MambaVisionModel' object has no attribute 'all_tied_weights_keys'); "
                          "reported as a spike failure, workaround pending the human (DECISIONS)")
def test_mambavision_pinned_loads_on_cpu_with_reference_scan(monkeypatch):
    """Downloads the pinned MambaVision-T-1K (~130 MB) and runs it on CPU with mamba-ssm's reference
    scan in place of the CUDA kernel: checks the remote code loads under our transformers and gives
    (1, 640, 25, 40) at 1280x800, with its own window padding recorded. Shape only, never timing."""
    import torch

    from promptshield.models.backbones import build_backbone

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "helpers"))
    from mamba_stub import install

    install(monkeypatch)
    model, c, info = build_backbone("mambavision_t", pretrained=True, cfg=_cfg())
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 800, 1280)).shape == (1, 640, 25, 40)
    assert c == 640 and set(info["remote_code_sha256"]) == {"configuration_mambavision.py",
                                                            "modeling_mambavision.py"}
    assert [p["pad_bottom"] for p in info["internal_window_padding"]] == [6, 3]
    assert info["frozen_bn"] > 0
