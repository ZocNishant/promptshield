"""The 7 Step 3 rows recomputed under val_clean_fpr<=0.05, labelled post hoc (plan Task 11)."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from promptshield.eval.arm import load_model
from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.step4_results import POST_HOC_NOTE, compute_step4_results
from promptshield.eval.threshold_rule import RULE

REPO = Path(__file__).resolve().parents[1]
REAL = REPO / "data" / "generated" / "v1"
spec = importlib.util.spec_from_file_location("step4_step3_rows", REPO / "scripts" / "step4_step3_rows.py")
rows_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rows_script)
PROVENANCE = ("created_at", "evaluated_at_commit", "evaluated_dirty")


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def tree_hashes(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def step3(data, write_model, tmp_path):
    root = tmp_path / "step-3"
    write_model(data, root / "single", model_id="single")
    write_model(data, root / "seeded", seeds=[0, 1, 2], model_id="seeded")
    return root


def run(fx, step3, out_root, models="single,seeded"):
    return rows_script.main(["--dataset", str(fx.root), "--step3-root", str(step3), "--out-root", str(out_root),
                             "--models", models, "--resamples", "40", "--split-file", str(fx.split_file),
                             "--repo", str(fx.repo)])


def test_fixture_run_writes_only_step4(fx, step3, tmp_path):
    before = tree_hashes(step3)
    assert run(fx, step3, tmp_path / "rows") == 0
    assert tree_hashes(step3) == before  # the Step 3 folders are never written
    for name in ("single", "seeded"):
        out = tmp_path / "rows" / name
        assert {p.name for p in out.iterdir()} == {"val_threshold.json", "results.json", "results.md"}
        assert json.loads((out / "val_threshold.json").read_text())["rule"] == RULE


def test_post_hoc_label_present(fx, step3, tmp_path):
    assert run(fx, step3, tmp_path / "rows") == 0
    r = json.loads((tmp_path / "rows" / "seeded" / "results.json").read_text())
    assert r["post_hoc_note"] == POST_HOC_NOTE == "threshold rule chosen post hoc for baselines"
    assert POST_HOC_NOTE in (tmp_path / "rows" / "seeded" / "results.md").read_text()
    assert set(r["splits"]["test_ood"]) >= {"per_seed_mean", "ensemble"}  # DistilBERT form: both ways


def test_refuses_existing_output(fx, step3, tmp_path):
    (tmp_path / "rows" / "seeded").mkdir(parents=True)
    assert run(fx, step3, tmp_path / "rows") == 2
    assert not (tmp_path / "rows" / "single").exists()  # refused before anything was written


def test_refuses_unknown_model(fx, step3, tmp_path):
    assert run(fx, step3, tmp_path / "rows", models="single,nope") == 2


@pytest.mark.slow
@pytest.mark.skipif(not (REAL / "manifest.jsonl").exists(), reason="real v1 dataset absent")
def test_committed_rows_recompute():
    rows = REPO / "results" / "step-4" / "step3-rows"
    data = load_eval_dataset(REAL, repo=REPO)
    for name in rows_script.MODELS:
        stored = json.loads((rows / name / "results.json").read_text())
        model = load_model(REPO / "results" / "step-3" / name, data, rows / name)
        recomputed = json.loads(json.dumps(compute_step4_results(data, model, stored["resamples"], oracle=None,
                                                                 post_hoc=True)))
        assert {k: v for k, v in stored.items() if k not in PROVENANCE and k not in (
            "dataset_fingerprint", "split_file_sha256")} == recomputed, name


@pytest.mark.skipif(not REAL.exists(), reason="needs the real v1 dataset")
def test_compare_loads_committed_rows(tmp_path):
    """Codex review of PR #35, P2: compare loads the committed post-hoc rows with predictions left under
    results/step-3, and computes a paired contrast."""
    from promptshield.eval import compare
    out = tmp_path / "cmp"
    code = compare.main(["--dataset", str(REAL), "--results-root", str(REPO / "results" / "step-4" / "step3-rows"),
                         "--predictions-root", str(REPO / "results" / "step-3"), "--models",
                         "oracle_surface,qwen3_vl_4b", "--pair", "qwen3_vl_4b:oracle_surface", "--out", str(out),
                         "--threshold-rule", "val_clean_fpr<=0.05"])
    assert code == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["pairs"][0]["splits"]["test_ood"]["status"] == "ok"
    assert all(m["post_hoc_note"] for m in s["models"].values())
