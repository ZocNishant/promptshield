"""Task 4: one complete accumulated AdamW update, micro-batch choice, update and inference timing."""

import pytest

pytestmark = pytest.mark.ml

HW = (50, 80)


def _tiny(seed=0):
    import torch
    from torch import nn

    from promptshield.models.frozen_bn import freeze_batchnorm
    from promptshield.models.heads import ImageHead, PatchHead, TwoHeadModel

    torch.manual_seed(seed)
    backbone = nn.Sequential(nn.Conv2d(3, 6, 3, stride=2, padding=1), nn.BatchNorm2d(6), nn.ReLU())
    freeze_batchnorm(backbone)
    return TwoHeadModel(backbone, ImageHead(6), PatchHead(6))


def _opt(model):
    import torch

    from promptshield.models.heads import param_groups

    return torch.optim.AdamW(param_groups(model))


def _run(micro, monkeypatch):
    import torch

    from promptshield.spike import update

    model = _tiny()
    opt = _opt(model)
    batch = update.synthetic_update_batch(pairs=8, seed=1, device="cpu", hw=HW)
    grads = {}

    def record(params, max_norm):
        params = list(params)
        grads["g"] = [p.grad.detach().clone() for p in params]
        grads["calls"] = grads.get("calls", 0) + 1
        return torch.nn.utils.clip_grad_norm_(params, max_norm)

    monkeypatch.setattr(update, "_clip", record)
    loss = update.accumulated_update(model, opt, batch, micro, device="cpu", amp_dtype=None)
    return loss, grads, [p.detach().clone() for p in model.parameters()]


def _diff(a, b) -> str:
    """Max abs and max rel difference, for the assertion message (CI float-order diagnosis)."""
    d = (a - b).abs()
    return f"max abs {d.max().item():.3e}, max rel {(d / b.abs().clamp(min=1e-12)).max().item():.3e}"


def test_accumulation_matches_unsplit(monkeypatch):
    import torch

    ref_loss, ref_grads, ref_params = _run(8, monkeypatch)
    for micro in (4, 2, 1, [3, 5]):  # every fallback a smaller GPU may need keeps the 8-pair update
        loss, grads, params = _run(micro, monkeypatch)
        assert loss == pytest.approx(ref_loss, rel=1e-5, abs=1e-6)
        for a, b in zip(grads["g"], ref_grads["g"], strict=True):
            assert torch.allclose(a, b, rtol=1e-5, atol=1e-6), f"grad, micro {micro}: {_diff(a, b)}"
        for a, b in zip(params, ref_params, strict=True):
            assert torch.allclose(a, b, rtol=1e-5, atol=1e-6), f"param, micro {micro}: {_diff(a, b)}"


def test_accumulation_mean_of_means_would_fail(monkeypatch):
    """Guard: for the uneven 3+5 split, averaging micro-batch means gives a different gradient."""
    import torch

    from promptshield.spike import update

    batch = update.synthetic_update_batch(pairs=8, seed=1, device="cpu", hw=HW)
    _, ref, _ = _run(8, monkeypatch)
    model = _tiny()
    total = 0
    for sl in (slice(0, 6), slice(6, 16)):
        img, patch = model(batch.x[sl])
        i, p, r = update.proxy_loss_sum(img, patch, batch.y_img[sl], batch.y_patch[sl])
        n = img.shape[0]
        total = total + 0.5 * ((i + p) / n + 0.5 * r / (n // 2))
    total.backward()
    wrong = [p.grad for p in model.parameters()]
    assert not all(torch.allclose(a, b, atol=1e-6) for a, b in zip(wrong, ref["g"], strict=True))


def test_clip_called_once_per_update(monkeypatch):
    _, grads, _ = _run(2, monkeypatch)
    assert grads["calls"] == 1


def test_short_update_4_pairs(monkeypatch):
    import torch

    from promptshield.spike import update

    out = []
    for micro in (4, 2):
        model = _tiny()
        batch = update.synthetic_update_batch(pairs=4, seed=2, device="cpu", hw=HW)
        update.accumulated_update(model, _opt(model), batch, micro, device="cpu", amp_dtype=None)
        out.append([p.detach().clone() for p in model.parameters()])
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(*out, strict=True))


def test_twins_adjacent_and_labels():
    from promptshield.spike import update

    batch = update.synthetic_update_batch(pairs=8, seed=0, device="cpu", hw=HW)
    assert batch.x.shape == (16, 3, *HW) and batch.y_patch.shape == (16, 25, 40)
    assert batch.y_img.tolist() == [0.0, 1.0] * 8
    assert batch.y_patch[0::2].sum() == 0  # clean twins: every cell negative


def test_choose_micro_pairs_falls_back_on_oom(monkeypatch):
    import torch

    from promptshield.models.backbones import BackboneFailure
    from promptshield.spike import update

    real = update.accumulated_update

    def fake(model, opt, batch, micro, device, amp_dtype=torch.bfloat16):
        if micro > 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (fake)")
        return real(model, opt, batch, micro, device, amp_dtype=None)

    monkeypatch.setattr(update, "accumulated_update", fake)
    model = _tiny()
    batch = update.synthetic_update_batch(pairs=8, seed=0, device="cpu", hw=HW)
    assert update.choose_micro_pairs(model, _opt, batch, (8, 4, 2, 1), "cpu") == 2

    def always(*a, **k):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (fake)")

    monkeypatch.setattr(update, "accumulated_update", always)
    with pytest.raises(BackboneFailure, match="OOM at 1 pair"):
        update.choose_micro_pairs(model, _opt, batch, (8, 4, 2, 1), "cpu")


def test_sizing_probe_leaves_the_run_state_untouched(monkeypatch):
    """Codex P2: the probe's AdamW steps (and a partial step before an OOM) never reach the run's weights
    or optimizer; each candidate gets a fresh optimizer."""
    import torch

    from promptshield.spike import update

    model = _tiny()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    run_opt = _opt(model)
    made = []
    real = update.accumulated_update

    def partial_then_oom(model, opt, batch, micro, device, amp_dtype=None):
        real(model, opt, batch, micro, device, amp_dtype=None)  # the step happens, then OOM
        if micro > 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (fake)")
        return 0.0

    def make(m):
        made.append(_opt(m))
        return made[-1]

    monkeypatch.setattr(update, "accumulated_update", partial_then_oom)
    batch = update.synthetic_update_batch(pairs=8, seed=0, device="cpu", hw=HW)
    assert update.choose_micro_pairs(model, make, batch, (8, 4, 2, 1), "cpu") == 2
    assert len(made) == 3 and len({id(o) for o in made}) == 3
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert run_opt.state == {} and all(p.grad is None for p in model.parameters())


def test_sizing_probe_restores_rng_and_module_modes(monkeypatch):
    """Codex re-check P2: stochastic layers advance the RNG and the update switches to train mode. After
    the probe, success or partial OOM alike, the CPU RNG and every module's mode are the caller's, so the
    first scheduled update for a seed doesn't depend on which candidates were tried."""
    import torch
    from torch import nn

    from promptshield.spike import update

    model = _tiny()
    model.backbone.append(nn.Dropout(0.5))  # stochastic: draws from the CPU RNG in train mode
    model.eval()
    model.image_head.train()  # mixed modes, restored exactly
    modes = {n: m.training for n, m in model.named_modules()}
    real = update.accumulated_update

    def draws_then_oom(model, opt, batch, micro, device, amp_dtype=None):
        real(model, opt, batch, micro, device, amp_dtype=None)  # train mode, dropout draws, a step
        torch.rand(100)
        if micro > 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (fake)")
        return 0.0

    monkeypatch.setattr(update, "accumulated_update", draws_then_oom)
    batch = update.synthetic_update_batch(pairs=8, seed=0, device="cpu", hw=HW)
    for candidates in ((1,), (8, 4, 2, 1)):  # success at once, and after three partial OOMs
        torch.manual_seed(123)
        want = torch.rand(5)
        torch.manual_seed(123)
        assert update.choose_micro_pairs(model, _opt, batch, candidates, "cpu") == 1
        assert torch.equal(torch.rand(5), want)
        assert {n: m.training for n, m in model.named_modules()} == modes


def test_sizing_probe_restores_state_when_a_candidate_raises(monkeypatch):
    import torch

    from promptshield.spike import update

    model = _tiny()
    model.eval()

    def boom(model, opt, batch, micro, device, amp_dtype=None):
        model.train()
        torch.rand(10)
        raise FloatingPointError("non-finite (fake)")

    monkeypatch.setattr(update, "accumulated_update", boom)
    torch.manual_seed(7)
    want = torch.rand(3)
    torch.manual_seed(7)
    with pytest.raises(FloatingPointError):
        update.choose_micro_pairs(model, _opt, update.synthetic_update_batch(pairs=8, seed=0, device="cpu", hw=HW),
                                  (8,), "cpu")
    assert torch.equal(torch.rand(3), want) and not any(m.training for m in model.modules())


def test_nonfinite_gradient_with_finite_loss_stops_before_the_step():
    """Codex P2: a finite loss can still give a non-finite gradient; no AdamW step is taken."""
    import torch

    from promptshield.spike import update

    model = _tiny()

    def poison(grad):
        return torch.full_like(grad, float("nan"))

    model.image_head.fc.weight.register_hook(poison)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    opt = _opt(model)
    batch = update.synthetic_update_batch(pairs=8, seed=0, device="cpu", hw=HW)
    with pytest.raises(FloatingPointError, match="non-finite global gradient norm"):
        update.accumulated_update(model, opt, batch, 4, device="cpu", amp_dtype=None)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert opt.state == {} and all(p.grad is None for p in model.parameters())


def test_nonfinite_loss_stops_before_backward_and_step():
    import torch

    from promptshield.spike import update

    model = _tiny()
    opt = _opt(model)
    batch = update.synthetic_update_batch(pairs=8, seed=0, device="cpu", hw=HW)
    batch.x[0, 0, 0, 0] = float("inf")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(FloatingPointError, match="non-finite update loss"):
        update.accumulated_update(model, opt, batch, 8, device="cpu", amp_dtype=None)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items()) and opt.state == {}


def test_time_updates_excludes_warmup(monkeypatch):
    from promptshield.spike import update

    calls = []
    real = update.accumulated_update
    monkeypatch.setattr(update, "accumulated_update", lambda *a, **k: calls.append(1) or real(*a, **k))
    model = _tiny()
    batch = update.synthetic_update_batch(pairs=8, seed=0, device="cpu", hw=HW)
    out = update.time_updates(model, _opt(model), lambda i: batch, 4, warmup=5, timed=20, device="cpu",
                              amp_dtype=None)
    assert len(out["times_s"]) == 20 and len(calls) == 25
    assert out["mean_s"] > 0 and out["max_s"] >= out["mean_s"]
    assert out["peak_alloc_bytes"] is None and out["peak_reserved_bytes"] is None
    assert len(out["losses"]) == 20


def test_time_inference_images_per_s():
    from promptshield.spike import update

    model = _tiny()
    batch = update.synthetic_update_batch(pairs=2, seed=0, device="cpu", hw=HW)
    out = update.time_inference(model, batch, warmup=1, timed=3, device="cpu", amp_dtype=None)
    assert out["images_per_s"] > 0 and out["batch_images"] == 4 and model.training


def test_configs_param_counts():
    from promptshield.spike.configs import CONFIGS, build_model, load_spike_config

    assert set(CONFIGS) == {"resnet50", "deit_s16", "mambavision_t", "resnet50_kan", "resnet50_mlp"}
    cfg = load_spike_config()
    infos = {n: build_model(n, pretrained=False, cfg=cfg)[1] for n in ("resnet50", "resnet50_kan", "resnet50_mlp")}
    assert infos["resnet50_kan"]["params_image_head"] > infos["resnet50_mlp"]["params_image_head"] \
        > infos["resnet50"]["params_image_head"] == 4097
    assert infos["resnet50_mlp"]["params_image_head"] == 262_273
