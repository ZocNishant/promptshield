"""Task 2: image, MLP, KAN and patch heads; the fp32 head rule; AdamW parameter groups."""

import pytest

pytestmark = pytest.mark.ml


class _Stub:
    """A backbone stand-in: (B, 3, H, W) -> (B, 2048, 25, 40) through one conv and a resize-free pool."""

    @staticmethod
    def make(channels=2048):
        import torch
        from torch import nn

        class Stub(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, channels, 1)
                self.bn = nn.BatchNorm2d(channels)

            def forward(self, x):
                return self.bn(self.conv(torch.nn.functional.adaptive_avg_pool2d(x, (25, 40))))

        return Stub()


def test_heads_shapes_and_fp32():
    import torch

    from promptshield.models.heads import ImageHead, KANHead, MLPHead, PatchHead, TwoHeadModel

    feat = torch.randn(2, 2048, 25, 40, dtype=torch.bfloat16)
    for head in (ImageHead(2048), MLPHead(2048), KANHead(2048)):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            model = TwoHeadModel(torch.nn.Identity(), head, PatchHead(2048))
            img, patch = model(feat)
        assert img.shape == (2,) and patch.shape == (2, 25, 40)
        assert img.dtype == torch.float32 and patch.dtype == torch.float32


def test_backbone_runs_under_autocast_heads_do_not():
    import torch

    from promptshield.models.heads import ImageHead, PatchHead, TwoHeadModel

    seen = {}
    backbone = _Stub.make(8)
    backbone.register_forward_hook(lambda m, i, o: seen.__setitem__("backbone", o.dtype))
    image_head = ImageHead(8)
    image_head.fc.register_forward_hook(lambda m, i, o: seen.__setitem__("head", o.dtype))
    model = TwoHeadModel(backbone, image_head, PatchHead(8))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model(torch.randn(1, 3, 50, 80))
    assert seen == {"backbone": torch.bfloat16, "head": torch.float32}


def test_mlp_and_kan_param_counts():
    from promptshield.models.heads import ImageHead, KANHead, MLPHead

    def count(m):
        return sum(p.numel() for p in m.parameters())

    assert count(ImageHead(2048)) == 4096 + 1
    assert count(MLPHead(2048)) == 4096 * 64 + 64 + 64 + 1
    # efficient-kan KANLinear: base (o*i) + spline (o*i*(grid 5 + order 3)) + scaler (o*i) = 10*o*i
    assert count(KANHead(2048)) == 10 * 4096 * 64 + 10 * 64 * 1 == 2_622_080


def _check_groups(model, no_decay_names):
    from promptshield.models.heads import param_groups

    groups = param_groups(model)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == sum(1 for p in model.parameters() if p.requires_grad)
    by_id = {id(p): g for g in groups for p in g["params"]}
    for name, p in model.named_parameters():
        g = by_id[id(p)]
        head = name.startswith(("image_head.", "patch_head."))
        assert g["lr"] == (1e-3 if head else 1e-4), name
        assert g["weight_decay"] == (0.0 if name in no_decay_names else 0.05), name


def test_param_groups_no_decay_set():
    """No decay on every bias, every norm weight (frozen BN and LayerNorm) and timm's no_weight_decay
    names; decay 0.05 on everything else (DECISIONS 2026-12-04, 4a weight-decay correction)."""
    import torch
    from torch import nn

    from promptshield.models.frozen_bn import freeze_batchnorm
    from promptshield.models.heads import ImageHead, PatchHead, TwoHeadModel

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 1)
            self.bn = nn.BatchNorm2d(8)
            self.ln = nn.LayerNorm(40)
            self.pos_embed = nn.Parameter(torch.zeros(1, 8, 1, 1))

        def no_weight_decay(self):
            return {"pos_embed"}

        def forward(self, x):
            return self.ln(self.bn(self.conv(x))) + self.pos_embed

    backbone = Net()
    freeze_batchnorm(backbone)
    model = TwoHeadModel(backbone, ImageHead(8), PatchHead(8))
    _check_groups(model, {"backbone.conv.bias", "backbone.bn.weight", "backbone.bn.bias", "backbone.ln.weight",
                          "backbone.ln.bias", "backbone.pos_embed", "image_head.fc.bias", "patch_head.conv.bias"})


def test_param_groups_deit_excludes_pos_embed_cls_token_and_layernorm():
    from promptshield.models.backbones import build_backbone
    from promptshield.models.heads import ImageHead, PatchHead, TwoHeadModel
    from promptshield.spike.configs import load_spike_config

    backbone, c, _ = build_backbone("deit_s16", pretrained=False, cfg=load_spike_config())
    model = TwoHeadModel(backbone, ImageHead(c), PatchHead(c))
    no_decay = {n for n, _ in model.named_parameters()
                if n.endswith((".bias", "vit.pos_embed", "vit.cls_token")) or ".norm" in n}
    assert {"backbone.vit.pos_embed", "backbone.vit.cls_token", "backbone.vit.norm.weight",
            "backbone.vit.blocks.0.norm1.weight"} <= no_decay
    _check_groups(model, no_decay)


def test_param_groups_honour_parameter_no_weight_decay_flag():
    """A parameter flagged ``_no_weight_decay`` (as MambaVision flags A_log and D) gets no decay."""
    import torch
    from torch import nn

    from promptshield.models.heads import ImageHead, PatchHead, TwoHeadModel

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 1, bias=False)
            self.A_log = nn.Parameter(torch.zeros(8))
            self.A_log._no_weight_decay = True

        def forward(self, x):
            return self.conv(x) + self.A_log[None, :, None, None]

    model = TwoHeadModel(Net(), ImageHead(8), PatchHead(8))
    _check_groups(model, {"backbone.A_log", "image_head.fc.bias", "patch_head.conv.bias"})
