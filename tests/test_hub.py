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


@pytest.mark.parametrize("path, value", [
    ("format_version", 2),
    ("backbone.name", "deit_s16"),
    ("image_head.type", "mlp"),
    ("patch_grid", [50, 80]),
    ("input.width", 1024),
    ("normalization.mean", [0.5, 0.5]),
    ("threshold.value", 1.5),
])
def test_check_config_refuses(path, value):
    from promptshield import hub

    cfg = copy.deepcopy(config())
    *parents, last = path.split(".")
    node = cfg
    for key in parents:
        node = node[key]
    node[last] = value
    with pytest.raises(ValueError):
        hub.check_config(cfg)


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
    monkeypatch.setattr(pickle, "load", no_pickle)
    monkeypatch.setattr(pickle, "loads", no_pickle)
    loaded, loaded_cfg = hub.load_local(tmp_path)
    assert loaded_cfg == cfg
    pages = hfm.example_pages()[:1]
    (row,) = hfm.compare(loaded, model, pages)
    assert row["logit_diff"] == row["patch_diff"] == 0.0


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
@pytest.mark.skipif(not hfm.CHECKPOINT.is_file(), reason="release checkpoint not in checkpoints/ (see README)")
def test_release_checkpoint_matches_safetensors_on_examples(tmp_path):
    from promptshield import hub
    from promptshield.demo.core import sha256_file

    assert sha256_file(hfm.CHECKPOINT) == hfm.RELEASE_SHA256
    cfg = config()
    pt_model = hfm.load_pt_model(hfm.CHECKPOINT, cfg)
    hfm.write_export(pt_model.state_dict(), cfg, CARD, tmp_path)
    st_model, _ = hub.load_local(tmp_path)
    rows = hfm.compare(st_model, pt_model, hfm.example_pages())
    assert len(rows) == 4
    for r in rows:
        assert max(r["logit_diff"], r["score_diff"], r["patch_diff"]) <= hfm.TOLERANCE, r
