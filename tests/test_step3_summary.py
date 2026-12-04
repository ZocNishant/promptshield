"""scripts/step3_summary.py: the Step 3 summary table built only from committed results.json and
predictions files, with the official pair accuracy re-checked (PR 3e)."""

import importlib.util
import json
from pathlib import Path

import pytest

from promptshield.eval import evaluate

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "step3_summary.py"
spec = importlib.util.spec_from_file_location("step3_summary", SCRIPT)
step3_summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step3_summary)

REAL = REPO / "data" / "generated" / "v1"


def _rule_with_ties(image, seed):
    # pairs with pair_id % 3 == 0 tie (both images at exactly 1.0); the rest rank injected higher
    if image.pair_id % 3 == 0:
        return 1.0
    base = 0.8 if image.has_injection else 0.3
    return base + (0.01 * seed if seed is not None else 0.0) + image.pair_id * 1e-4


def build(fx, data, write_model, root: Path, models: dict) -> None:
    for model, seeds in models.items():
        folder = write_model(data, root / model, seeds=seeds, rule=_rule_with_ties, model_id=model)
        assert evaluate.main(["--dataset", str(fx.root), "--predictions", str(folder), "--out", str(folder),
                              "--resamples", "20", "--split-file", str(fx.split_file), "--repo", str(fx.repo)]) == 0


def run(fx, root: Path, out: Path, models: str) -> int:
    return step3_summary.main(["--dataset", str(fx.root), "--results-root", str(root), "--models", models,
                               "--out", str(out), "--split-file", str(fx.split_file), "--repo", str(fx.repo)])


@pytest.fixture
def data(fx):
    from promptshield.eval.dataset import load_eval_dataset
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def test_summary_ties_seed_mean_and_always_positive(fx, data, write_model, tmp_path):
    root = tmp_path / "results"
    build(fx, data, write_model, root, {"plain": None, "seeded": [0, 1]})
    assert run(fx, root, tmp_path / "out", "plain,seeded") == 0
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    for split in ("val", "test_id", "test_ood"):
        images = data.split(split)
        pair_ids = {i.pair_id for i in images}
        ties = sum(1 for p in pair_ids if p % 3 == 0)
        block = summary["models"]["plain"]["splits"][split]
        assert block["pairs"] == {"n": len(pair_ids), "wins": len(pair_ids) - ties, "ties": ties, "losses": 0,
                                  "ties_at_0": 0, "ties_at_1": ties}
        assert block["pair_accuracy_ties_wrong"] == pytest.approx((len(pair_ids) - ties) / len(pair_ids))
        assert block["pair_accuracy"]["value"] == pytest.approx((len(pair_ids) - ties / 2) / len(pair_ids))
        seeded = summary["models"]["seeded"]
        assert set(seeded["seeds"]) == {"0", "1"}
        assert seeded["seeds"]["0"]["splits"][split]["pairs"]["ties"] == ties
        assert seeded["splits"][split]["pairs"]["ties"] == ties  # seed mean: computed on seed-mean scores
        n_inj = sum(i.has_injection for i in images)
        n_clean = len(images) - n_inj
        assert summary["always_positive"][split]["f1"] == pytest.approx(2 * n_inj / (2 * n_inj + n_clean))
    md = (tmp_path / "out" / "summary.md").read_text()
    assert "Always positive" in md and md.index("AUROC") < md.index("F1")


def test_summary_refuses_when_official_pair_accuracy_disagrees(fx, data, write_model, tmp_path, capsys):
    root = tmp_path / "results"
    build(fx, data, write_model, root, {"plain": None})
    path = root / "plain" / "results.json"
    results = json.loads(path.read_text())
    results["splits"]["test_ood"]["overall"]["metrics"]["pair_accuracy"]["value"] += 1e-12
    path.write_text(json.dumps(results))
    out = tmp_path / "out"
    assert run(fx, root, out, "plain") == 2
    assert "pair accuracy" in capsys.readouterr().err
    assert not (out / "summary.json").exists() and not (out / "summary.md").exists()


def test_summary_refuses_existing_output(fx, data, write_model, tmp_path):
    root = tmp_path / "results"
    build(fx, data, write_model, root, {"plain": None})
    out = tmp_path / "out"
    out.mkdir()
    (out / "summary.json").write_text("{}")
    assert run(fx, root, out, "plain") == 2
    assert (out / "summary.json").read_text() == "{}"


@pytest.mark.skipif(not (REAL / "manifest.jsonl").exists(), reason="real v1 dataset absent")
def test_committed_summary_reproduced_exactly(tmp_path):
    out = tmp_path / "out"
    assert step3_summary.main(["--dataset", str(REAL), "--results-root", str(REPO / "results" / "step-3"),
                               "--out", str(out), "--repo", str(REPO)]) == 0
    for name in ("summary.json", "summary.md"):
        assert (out / name).read_bytes() == (REPO / "results" / "step-3" / name).read_bytes()


def test_ocr_pilot_engine_size_and_split_read_from_the_file(fx, data, write_model, tmp_path):
    root = tmp_path / "results"
    build(fx, data, write_model, root, {"plain": None})
    pilot = {"n": 7, "split": "test_id", "recommendation": "tesseract",
             "engines": {"tesseract": {"slot_text_cer": 0.0125}, "rapidocr": {"slot_text_cer": 0.5}}}
    (root / "ocr_pilot.json").write_text(json.dumps(pilot))
    assert run(fx, root, tmp_path / "out", "plain") == 0
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert {k: summary["ocr_pilot"][k] for k in ("engine", "n", "split", "slot_text_cer")} == {
        "engine": "tesseract", "n": 7, "split": "test_id", "slot_text_cer": 0.0125}
    assert "tesseract, slot-text CER 1.2500% on the 7-image test_id pilot" in (tmp_path / "out" / "summary.md").read_text()
