"""The committed Step 3 summary (plan Task 21): the seven models, one dataset, paired differences
against oracle_surface (``compare`` output in results/step-3/compare/)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "results" / "step-3"
MODELS = {"oracle_surface", "ocr_surface", "keyword_rules", "distilbert", "prompt_guard_2", "qwen3_vl_4b",
          "gpt_6_luna_judge"}


def test_compare_summary_lists_seven_models_one_fingerprint_paired_with_oracle():
    summary = json.loads((ROOT / "compare" / "summary.json").read_text())
    assert set(summary["models"]) == MODELS and summary["reference"] == "oracle_surface"
    fingerprints = {json.loads((ROOT / m / "results.json").read_text())["dataset_fingerprint"] for m in MODELS}
    assert fingerprints == {summary["dataset_fingerprint"]}
    paired = {p["a"] for p in summary["pairs"] if p["b"] == "oracle_surface"}
    assert paired == MODELS - {"oracle_surface"}


def test_step3_summary_lists_seven_models_from_the_same_results():
    summary = json.loads((ROOT / "summary.json").read_text())
    assert list(summary["models"]) == ["oracle_surface", "ocr_surface", "keyword_rules", "prompt_guard_2",
                                       "distilbert", "qwen3_vl_4b", "gpt_6_luna_judge"]
    for model, sha in summary["source"]["results_sha256"].items():
        import hashlib
        assert hashlib.sha256((ROOT / model / "results.json").read_bytes()).hexdigest() == sha
    assert set(summary["models"]["distilbert"]["seeds"]) and not summary["models"]["qwen3_vl_4b"].get("seeds")


def test_recorded_prediction_hashes_match_the_committed_files():
    import hashlib
    summary = json.loads((ROOT / "summary.json").read_text())
    for model, splits in summary["source"]["predictions_sha256"].items():
        for split, sha in splits.items():
            path = ROOT / model / f"predictions-{split}.jsonl"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, path


def test_paired_differences_equal_the_two_source_results():
    compare = json.loads((ROOT / "compare" / "summary.json").read_text())
    results = {m: json.loads((ROOT / m / "results.json").read_text()) for m in compare["models"]}
    checked = 0
    for pair in compare["pairs"]:
        for split, block in pair["splits"].items():
            for metric, diff in block["metrics"].items():
                a = results[pair["a"]]["splits"][split]["overall"]["metrics"][metric]["value"]
                b = results[pair["b"]]["splits"][split]["overall"]["metrics"][metric]["value"]
                assert diff["value"] == a - b, (pair["a"], pair["b"], split, metric)
                checked += 1
    assert checked == 6 * 3 * 7  # six models against the oracle, three splits, seven metrics
