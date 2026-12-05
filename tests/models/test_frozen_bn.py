"""Task 2: frozen-statistics BN (spec "Model -> Normalisation")."""

import pytest

pytestmark = pytest.mark.ml


def _net():
    import torch
    from torch import nn

    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(), nn.Conv2d(4, 2, 1))
    bn = net[1]
    bn.running_mean.uniform_(-0.5, 0.5)
    bn.running_var.uniform_(0.5, 2.0)
    return net


def test_frozen_bn_buffers_bit_identical_after_step():
    import torch

    from promptshield.models.frozen_bn import FrozenStatsBatchNorm2d, freeze_batchnorm

    net = _net()
    assert freeze_batchnorm(net) == 1
    bn = net[1]
    assert isinstance(bn, FrozenStatsBatchNorm2d)
    mean, var = bn.running_mean.clone(), bn.running_var.clone()
    gamma, beta = bn.weight.detach().clone(), bn.bias.detach().clone()
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    net(torch.randn(4, 3, 8, 8)).square().mean().backward()
    opt.step()
    assert torch.equal(bn.running_mean, mean) and torch.equal(bn.running_var, var)
    assert not torch.equal(bn.weight.detach(), gamma) and not torch.equal(bn.bias.detach(), beta)
    assert bn.weight.requires_grad and bn.bias.requires_grad


def test_frozen_bn_matches_eval_bn():
    import torch

    from promptshield.models.frozen_bn import freeze_batchnorm

    net = _net().eval()
    x = torch.randn(2, 3, 8, 8)
    expected = net(x)
    freeze_batchnorm(net)
    net.train()
    assert torch.allclose(net(x), expected, atol=1e-6)


def test_frozen_bn_output_independent_of_batchmates():
    import torch

    from promptshield.models.frozen_bn import freeze_batchnorm

    net = _net()
    freeze_batchnorm(net)
    net.train()
    x = torch.randn(1, 3, 8, 8)
    alone = net(x)
    together = net(torch.cat([x, 10 * torch.randn(1, 3, 8, 8)]))[:1]
    assert torch.allclose(alone, together, atol=1e-6)


def test_freeze_batchnorm_counts_resnet50():
    from torch import nn
    from torchvision.models import resnet50

    from promptshield.models.frozen_bn import freeze_batchnorm

    model = resnet50(weights=None)
    assert freeze_batchnorm(model) == 53
    assert not any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
