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
def test_siglip_native_grid_and_sdpa():
    import torch

    from promptshield.models.backbones import build_backbone

    model, c, info = build_backbone("siglip_b16", pretrained=False, cfg=_cfg())
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 800, 1280)).shape == (1, 768, 25, 40)
    assert c == 768 and info["fused_attn"] is True and info["tokens"] == 4000 and info["token_grid"] == [50, 80]
    assert model.vit.attn_pool is None and info["input_mean"] == [0.5, 0.5, 0.5]


@pytest.mark.slow
@pytest.mark.ml
def test_siglip_pretrained_pinned_loads_with_interpolated_pos_embed():
    """Downloads the pinned SigLIP-B/16 WebLI weights (~370 MB) once."""
    import torch

    from promptshield.models.backbones import build_backbone

    model, _, info = build_backbone("siglip_b16", pretrained=True, cfg=_cfg())
    assert model.vit.pos_embed.shape == (1, 4000, 768)
    assert len(info["weights_sha256"]) == 64 and info["pos_embed_interpolated_from"] == [24, 24]
    with torch.no_grad():
        assert torch.isfinite(model(torch.zeros(1, 3, 800, 1280))).all()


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


REFERENCE = Path(__file__).resolve().parents[1] / "fixtures/mambavision_reference/reference.json"


def _stub(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "helpers"))
    from mamba_stub import install

    install(monkeypatch)


@pytest.mark.slow
@pytest.mark.ml
def test_mambavision_strict_state_dict_load(monkeypatch):
    """Downloads the pinned MambaVision-T-1K (~130 MB). Every checkpoint tensor lands in the model and
    every model tensor comes from the checkpoint: zero missing and zero unexpected keys."""
    from promptshield.models.backbones import load_mambavision

    _stub(monkeypatch)
    model, info = load_mambavision(_cfg())
    assert info["load"] == {"missing": [], "unexpected": [], "checkpoint_tensors": 252}
    assert len(model.state_dict()) == 252
    assert len(info["weights_sha256"]) == 64


@pytest.mark.ml
def test_load_mambavision_refuses_key_mismatch():
    """A checkpoint with a missing or an extra key is a failure naming the keys (no torch download)."""
    from promptshield.models.backbones import check_state_dict_keys

    check_state_dict_keys({"a", "b"}, {"a", "b"})
    with pytest.raises(Exception, match="missing.*'b'"):
        check_state_dict_keys({"a", "b"}, {"a"})
    with pytest.raises(Exception, match="unexpected.*'c'"):
        check_state_dict_keys({"a"}, {"a", "c"})


@pytest.mark.slow
@pytest.mark.ml
def test_mambavision_matches_transformers4_reference(monkeypatch):
    """Our loader reproduces the logits that transformers 4.x's own loader gave for the same pinned
    revision, weights and inputs (fixture provenance in reference.json), on CPU with the reference scan."""
    import hashlib
    import json

    import torch

    from promptshield.models.backbones import load_mambavision

    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
    cfg = _cfg()
    assert ref["revision"] == cfg.mambavision_revision and ref["transformers"].startswith("4.")
    assert ref["loading_info"] == {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": []}
    _stub(monkeypatch)
    model, _ = load_mambavision(cfg)
    model.eval()
    for case in ref["cases"]:
        torch.manual_seed(case["seed"])
        x = torch.rand(*case["shape"])
        assert hashlib.sha256(x.numpy().tobytes()).hexdigest() == case["input_sha256"]
        with torch.no_grad():
            logits = model(x)
        expected = torch.tensor(case["logits"])
        assert logits.shape == expected.shape
        assert torch.allclose(logits, expected, rtol=0, atol=ref["tolerance_abs"]), \
            f"max abs diff {(logits - expected).abs().max().item()} at {case['shape']}"


@pytest.mark.slow
@pytest.mark.ml
def test_mambavision_backbone_native_grid_on_cpu(monkeypatch):
    """The backbone built from that loader gives (1, 640, 25, 40) at 1280x800, with frozen BN, no
    classifier head, and the model's own window padding recorded."""
    import torch

    from promptshield.models.backbones import build_backbone

    _stub(monkeypatch)
    model, c, info = build_backbone("mambavision_t", pretrained=True, cfg=_cfg())
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 800, 1280)).shape == (1, 640, 25, 40)
    assert c == 640 and set(info["remote_code_sha256"]) == {"configuration_mambavision.py",
                                                            "modeling_mambavision.py"}
    assert [p["pad_bottom"] for p in info["internal_window_padding"]] == [6, 3]
    assert info["frozen_bn"] == 11
    assert isinstance(model.mv.head, torch.nn.Identity)


@pytest.mark.ml
def test_mambavision_a_log_and_d_get_zero_weight_decay(monkeypatch):
    """MambaVision flags A_log and D with ``_no_weight_decay``; both land in a zero-decay group (Codex P2).
    Also records the constructor's stochastic-depth default (0.2) for 4e (Codex P3)."""
    from promptshield.models.backbones import build_backbone
    from promptshield.models.heads import ImageHead, PatchHead, TwoHeadModel, param_groups

    _stub(monkeypatch)
    backbone, c, info = build_backbone("mambavision_t", pretrained=True, cfg=_cfg())
    model = TwoHeadModel(backbone, ImageHead(c), PatchHead(c))
    flagged = {n for n, p in model.named_parameters() if getattr(p, "_no_weight_decay", False)}
    assert flagged and {n.rsplit(".", 1)[-1] for n in flagged} == {"A_log", "D"}
    decay = {id(p): g["weight_decay"] for g in param_groups(model) for p in g["params"]}
    by_name = dict(model.named_parameters())
    assert all(decay[id(by_name[n])] == 0.0 for n in flagged)
    assert info["drop_path_rate"] == 0.2
