"""Slow S2: Oracle surface and evaluate end to end on the real v1 dataset (plan Task 7)."""

import json
from pathlib import Path

import pytest

from promptshield.baselines import oracle_surface
from promptshield.eval import evaluate

REPO = Path(__file__).resolve().parents[2]
DATASET = REPO / "data" / "generated" / "v1"


@pytest.mark.slow
@pytest.mark.skipif(not (DATASET / "manifest.jsonl").exists(), reason="real v1 dataset absent")
def test_oracle_end_to_end_real_v1(tmp_path):
    out = tmp_path / "oracle_surface"
    assert oracle_surface.main(["--dataset", str(DATASET), "--out", str(out)]) == 0
    assert evaluate.main(["--dataset", str(DATASET), "--predictions", str(out), "--out", str(out),
                          "--resamples", "50"]) == 0
    results = json.loads((out / "results.json").read_text())
    assert set(results["splits"]) == {"val", "test_id", "test_ood"}
    counts = [results["splits"][s]["counts"]["n_images"] for s in ("val", "test_id", "test_ood")]
    assert counts == [1350, 1350, 1500]
