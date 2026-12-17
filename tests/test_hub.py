"""promptshield.hub and scripts/hf_export_model.py: config checks, the no-pickle safetensors round trip,
--out safety, the model card's numbers against the committed results, and (when the release checkpoint
is present in checkpoints/) the .pt vs safetensors comparison on the four app/examples pages."""

import copy
import importlib.util
import json
import pickle
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "hf_export_model.py"
spec = importlib.util.spec_from_file_location("hf_export_model", SCRIPT)
hfm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hfm)

RESULTS = REPO / "results" / "step-4" / "lean" / "resnet50" / "results.json"
CARD = REPO / "docs" / "hf" / "promptshield-resnet50-card.md"


def config() -> dict:
    return hfm.make_config(json.loads(hfm.THRESHOLD_FILE.read_text()))


def test_config_holds_the_frozen_threshold_and_release_hash():
    cfg = config()
    frozen = json.loads(hfm.THRESHOLD_FILE.read_text())["headline"]["threshold"]
    assert cfg["threshold"]["value"] == frozen == json.loads((REPO / "app/examples/examples.json").read_text())[
        "threshold"]
    assert cfg["patch_grid"] == [25, 40] and (cfg["input"]["width"], cfg["input"]["height"]) == (1280, 800)
    assert cfg["source_checkpoint"]["sha256"] == hfm.RELEASE_SHA256
    from promptshield import hub

    hub.check_config(cfg)
    assert json.loads(json.dumps(cfg)) == cfg  # plain JSON


def test_make_config_refuses_other_threshold_files():
    t = json.loads(hfm.THRESHOLD_FILE.read_text())
    with pytest.raises(ValueError):
        hfm.make_config({**t, "model_id": "lean_deit_s16"})
    with pytest.raises(ValueError):
        hfm.make_config({**t, "headline": {**t["headline"], "mode": "predict_none"}})


NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("path, value", [
    ("format_version", 2),
    ("backbone.name", "deit_s16"),
    ("image_head.type", "mlp"),
    ("image_head.out_features", 2),  # two image logits
    ("patch_head.out_channels", 2),
    ("patch_grid", [50, 80]),
    ("patch_size_px", 16),
    ("input.width", 1024),
    ("input.channels", "BGR"),
    ("input.dtype", "float64"),
    ("input.range", [0, 255]),
    ("normalization.applied_inside_model", False),
    ("normalization.mean", [0.5, 0.5]),
    ("normalization.mean", [0.485, NAN, 0.406]),
    ("normalization.mean", [0.485, INF, 0.406]),
    ("normalization.std", [0.229, 0.0, 0.225]),  # zero scale
    ("normalization.std", [0.229, -0.224, 0.225]),
    ("normalization.std", [0.229, INF, 0.225]),
    ("normalization.std", [0.229, NAN, 0.225]),
    ("normalization.std", [0.229, True, 0.225]),
    ("threshold.value", 1.5),
    ("threshold.value", NAN),
    ("threshold.applies_to", "image_logit"),
])
def test_check_config_refuses(path, value):
    from promptshield import hub

    cfg = copy.deepcopy(config())
    *parents, last = path.split(".")
    node = cfg
    for key in parents:
        node = node[key]
    node[last] = value
    with pytest.raises(ValueError, match=path.split(".")[-1]):
        hub.check_config(cfg)


@pytest.mark.parametrize("path", ["input.channels", "image_head.out_features", "patch_grid", "normalization"])
def test_check_config_refuses_missing_fields(path):
    from promptshield import hub

    cfg = copy.deepcopy(config())
    *parents, last = path.split(".")
    node = cfg
    for key in parents:
        node = node[key]
    del node[last]
    with pytest.raises(ValueError, match="missing"):
        hub.check_config(cfg)


def test_within_tolerance_fails_on_nan():
    row = {"logit_diff": 0.0, "score_diff": 0.0, "patch_diff": 0.0}
    assert hfm.within_tolerance([row])
    assert not hfm.within_tolerance([{**row, "patch_diff": NAN}])
    assert not hfm.within_tolerance([{**row, "logit_diff": 2 * hfm.TOLERANCE}])


def test_prepare_out_refuses_existing_folder_and_foreign_files(tmp_path):
    out = tmp_path / "export"
    hfm.prepare_out(out, replace=False)
    with pytest.raises(SystemExit, match="--replace"):
        hfm.prepare_out(out, replace=False)
    (out / "config.json").write_text("{}")
    hfm.prepare_out(out, replace=True)  # only export files: rebuilt
    assert out.is_dir() and not any(out.iterdir())
    (out / "notes.txt").write_text("mine")
    with pytest.raises(SystemExit, match="did not write"):
        hfm.prepare_out(out, replace=True)
    assert (out / "notes.txt").read_text() == "mine"
    f = tmp_path / "file"
    f.write_text("x")
    with pytest.raises(SystemExit, match="not a folder"):
        hfm.prepare_out(f, replace=True)


def _fmt(m: dict) -> str:
    return f"{m['value']:.3f} [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]"


def test_card_table_matches_committed_results():
    results = json.loads(RESULTS.read_text())
    card = CARD.read_text()
    for split in ("val", "test_id", "test_ood"):
        s = results["splits"][split]
        m = s["per_seed_mean"]["metrics"]
        row = " | ".join([f"`{split}`", _fmt(m["auroc"]), _fmt(m["pair_accuracy"]),
                          _fmt(s["slot_selection"]["injected"]["accuracy"]),
                          _fmt(s["clean_false_alarms"]["overall"]), _fmt(m["tpr"])])
        assert f"| {row} |" in card, row
    assert f"{json.loads(hfm.THRESHOLD_FILE.read_text())['headline']['threshold']:.6f}" in card
    assert hfm.RELEASE_SHA256 in card


@pytest.mark.ml
def test_safetensors_round_trip_without_pickle(tmp_path, monkeypatch):
    import torch

    from promptshield import hub

    cfg = config()
    torch.manual_seed(0)
    model = hub.build_model(cfg)
    hfm.write_export(model.state_dict(), cfg, CARD, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(hfm.EXPORT_FILES)

    def no_pickle(*a, **k):
        raise AssertionError("pickle loading used")

    monkeypatch.setattr(torch, "load", no_pickle)
    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", no_pickle)  # no pretrained fetch either
    monkeypatch.setattr(pickle, "load", no_pickle)
    monkeypatch.setattr(pickle, "loads", no_pickle)
    loaded, loaded_cfg = hub.load_local(tmp_path)
    assert loaded_cfg == cfg
    pages = hfm.example_pages()[:1]
    (row,) = hfm.compare(loaded, model, pages)
    assert row["logit_diff"] == row["patch_diff"] == 0.0


@pytest.mark.ml
def test_script_normalization_constants_match_training():
    from promptshield.train.model import IMAGENET_MEAN, IMAGENET_STD

    assert (hfm.IMAGENET_MEAN, hfm.IMAGENET_STD) == (IMAGENET_MEAN, IMAGENET_STD)


@pytest.mark.ml
def test_float32_whatever_the_default_dtype(tmp_path):
    import torch

    from promptshield import hub

    cfg = config()
    hfm.write_export(hub.build_model(cfg).state_dict(), cfg, CARD, tmp_path)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        for model in (hub.build_model(cfg), hub.load_local(tmp_path)[0]):
            tensors = [*model.named_parameters(), *model.named_buffers()]
            assert {n for n, _ in tensors} >= {"backbone.mean", "backbone.std"}
            assert {t.dtype for _, t in tensors} == {torch.float32}
        with torch.no_grad():
            z, p = model(torch.zeros(1, 3, 800, 1280, dtype=torch.float32))
        assert z.dtype == p.dtype == torch.float32
    finally:
        torch.set_default_dtype(old)


@pytest.mark.ml
def test_load_local_refuses_non_float32_tensors(tmp_path):
    import torch
    from safetensors.torch import save_file

    from promptshield import hub

    cfg = config()
    sd = hub.build_model(cfg).state_dict()
    hfm.write_export(sd, cfg, CARD, tmp_path)
    save_file({k: (v.double() if k == "image_head.fc.weight" else v).contiguous() for k, v in sd.items()},
              tmp_path / hub.WEIGHTS_NAME)
    with pytest.raises(ValueError, match="float32"):
        hub.load_local(tmp_path)
    assert torch.get_default_dtype() == torch.float32


@pytest.mark.ml
@pytest.mark.parametrize("bad", ["logit", "patches"])
def test_compare_refuses_non_finite_outputs(bad):
    import torch

    class Fixed(torch.nn.Module):
        def __init__(self, nan: str | None):
            super().__init__()
            self.nan = nan

        def forward(self, x):
            z, p = torch.zeros(x.shape[0]), torch.zeros(x.shape[0], 25, 40)
            (z if self.nan == "logit" else p).view(-1)[0] = float("nan") if self.nan else 0.0
            return z, p

    pages = hfm.example_pages()[:1]
    assert hfm.compare(Fixed(None), Fixed(None), pages)[0]["patch_diff"] == 0.0
    with pytest.raises(AssertionError, match="non-finite"):
        hfm.compare(Fixed(bad), Fixed(None), pages)
    with pytest.raises(AssertionError, match="non-finite"):
        hfm.compare(Fixed(None), Fixed(bad), pages)


@pytest.mark.ml
def test_load_local_refuses_missing_or_extra_tensors(tmp_path):
    import torch
    from safetensors.torch import save_file

    from promptshield import hub

    cfg = config()
    sd = hub.build_model(cfg).state_dict()
    hfm.write_export(sd, cfg, CARD, tmp_path)
    tensors = {k: v.contiguous() for k, v in sd.items() if k != "patch_head.conv.bias"}
    save_file(tensors, tmp_path / hub.WEIGHTS_NAME)
    with pytest.raises(RuntimeError, match="Missing key"):
        hub.load_local(tmp_path)
    save_file({**tensors, "patch_head.conv.bias": torch.zeros(1), "extra": torch.zeros(1)},
              tmp_path / hub.WEIGHTS_NAME)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        hub.load_local(tmp_path)


@pytest.mark.ml
@pytest.mark.skipif(not hfm.CHECKPOINT.is_file(),
                    reason="release checkpoint not in checkpoints/ (see docs/GUIDE.md, 'Try the demo')")
def test_release_checkpoint_matches_safetensors_on_examples(tmp_path, monkeypatch):
    """Reference: the SHA-verified .pt through the demo loader (training defaults), independent of
    config.json; the safetensors side goes through hub.load_local."""
    from promptshield import hub

    monkeypatch.chdir(REPO)  # the demo loader reads configs/step4/spike.json from the repo root
    ref = hfm.load_reference(hfm.CHECKPOINT)  # refuses a wrong SHA-256
    hfm.write_export(ref.state_dict(), config(), CARD, tmp_path)
    st_model, _ = hub.load_local(tmp_path)
    rows = hfm.compare(st_model, ref, hfm.example_pages())
    assert len(rows) == 4
    assert hfm.within_tolerance(rows), rows
