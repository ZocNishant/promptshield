"""``python -m promptshield.eval.compare`` (spec "Harness interface", F4, F5; plan Task 6; Review Focus 3)."""

import json
from pathlib import Path

import pytest
from PIL import Image

from promptshield.eval import compare, evaluate
from promptshield.eval.dataset import load_eval_dataset

N = "30"


def other_rule(image, seed=None):
    return (0.55 if image.has_injection else 0.45) + ((image.index * 104729) % 11 - 5) / 25


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def common(fx):
    return ["--dataset", str(fx.root), "--split-file", str(fx.split_file), "--repo", str(fx.repo),
            "--resamples", N]


def evaluated(fx, data, write_model, root: Path, name: str, **kw) -> Path:
    folder = write_model(data, root / name, model_id=name, **kw)
    assert evaluate.main(["--predictions", str(folder), "--out", str(folder), *common(fx)]) == 0
    return folder


def run(fx, root, models, out, reference=None, pairs=()):
    args = [*common(fx), "--results-root", str(root), "--models", ",".join(models), "--out", str(out),
            "--reference", reference or models[0]]
    for a, b in pairs:
        args += ["--pair", f"{a}:{b}"]
    return compare.main(args)


def test_compare_self_pair_zero(fx, data, write_model, tmp_path):
    root = tmp_path / "results"
    evaluated(fx, data, write_model, root, "a")
    out = tmp_path / "summary"
    assert run(fx, root, ["a"], out, pairs=[("a", "a")]) == 0
    summary = json.loads((out / "summary.json").read_text())
    (pair,) = summary["pairs"]
    assert (pair["a"], pair["b"]) == ("a", "a")
    for split, block in pair["splits"].items():
        for name, m in block["metrics"].items():
            assert m["value"] == 0.0, (split, name)
            if block["status"] == "ok":
                assert m["ci"] == [0.0, 0.0]
    assert sorted(p.name for p in out.iterdir()) == ["summary.json", "summary.md"]


def test_compare_default_pairs_against_reference(fx, data, write_model, tmp_path):
    root = tmp_path / "results"
    evaluated(fx, data, write_model, root, "a")
    evaluated(fx, data, write_model, root, "b", rule=other_rule)
    out = tmp_path / "summary"
    assert run(fx, root, ["a", "b"], out, reference="a") == 0
    summary = json.loads((out / "summary.json").read_text())
    assert [(p["a"], p["b"]) for p in summary["pairs"]] == [("b", "a")]
    assert set(summary["models"]) == {"a", "b"}
    stored = json.loads((root / "b" / "results.json").read_text())
    assert summary["models"]["b"]["splits"]["val"]["overall"] == stored["splits"]["val"]["overall"]
    assert summary["dataset_fingerprint"] == data.fingerprint
    assert "b − a" in (out / "summary.md").read_text()


def test_compare_refuses_mixed_fingerprints(fx, data, write_model, tmp_path, capsys):
    root = tmp_path / "results"
    evaluated(fx, data, write_model, root, "a")
    # change one image's bytes, re-record the inventory, and score model b on the new dataset
    Image.new("RGB", (8, 8), (9, 9, 9)).save(fx.image_path(30))
    for path in sorted(fx.inventory_root.rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    changed = load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)
    assert changed.fingerprint != data.fingerprint
    evaluated(fx, changed, write_model, root, "b")
    out = tmp_path / "summary"
    capsys.readouterr()
    assert run(fx, root, ["a", "b"], out) == 2
    err = capsys.readouterr().err
    assert data.fingerprint in err and changed.fingerprint in err
    assert not out.exists() or not list(out.iterdir())
    # a single model scored on another dataset version than the current one
    assert run(fx, root, ["a"], out) == 2
    err = capsys.readouterr().err
    assert data.fingerprint in err and changed.fingerprint in err


def test_compare_refuses_results_json_that_differs(fx, data, write_model, tmp_path, capsys):
    root = tmp_path / "results"
    folder = evaluated(fx, data, write_model, root, "a")
    path = folder / "results.json"
    results = json.loads(path.read_text())
    results["splits"]["test_id"]["overall"]["metrics"]["auroc"]["value"] += 1e-12
    path.write_text(json.dumps(results))
    out = tmp_path / "summary"
    capsys.readouterr()
    assert run(fx, root, ["a"], out) == 2
    err = capsys.readouterr().err
    assert "a" in err and "splits.test_id.overall.metrics.auroc.value" in err
    assert not out.exists() or not list(out.iterdir())


def test_compare_refuses_missing_results_and_bad_args(fx, data, write_model, tmp_path):
    root = tmp_path / "results"
    write_model(data, root / "a", model_id="a")  # predictions only, never evaluated
    out = tmp_path / "summary"
    assert run(fx, root, ["a"], out) == 2
    evaluated(fx, data, write_model, root, "b")
    assert run(fx, root, ["b"], out, reference="zzz") == 2  # reference not among the models
    assert run(fx, root, ["b"], out, pairs=[("b", "nope")]) == 2  # unknown model in a pair
    assert run(fx, root, ["nope"], out) == 2  # no such model folder
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text("{}")
    assert run(fx, root, ["b"], out) == 2  # never overwritten
    assert (out / "summary.json").read_text() == "{}"
