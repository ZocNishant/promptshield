"""``python -m promptshield.eval.evaluate`` (spec "Harness interface", F5, F6, F18; plan Task 6)."""

import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pytest

from promptshield.eval import evaluate, publish
from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.metrics import best_f1_threshold, thresholded

HELPERS = Path(__file__).resolve().parents[1] / "helpers"
N = "40"  # resamples in tests


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def argv(fx, preds, out, resamples=N, extra=()):
    return ["--dataset", str(fx.root), "--predictions", str(preds), "--out", str(out), "--resamples", resamples,
            "--split-file", str(fx.split_file), "--repo", str(fx.repo), *extra]


def files(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def test_end_to_end_on_fixture(fx, data, write_model, tmp_path, monkeypatch):
    preds = write_model(data, tmp_path / "m")
    published = []
    real = publish.publish_no_clobber

    def spy(path, payload):
        published.append(Path(path).name)
        return real(path, payload)

    def no_replace(*a, **k):
        raise AssertionError("os.replace must never publish a result")

    monkeypatch.setattr(evaluate, "publish_no_clobber", spy)
    monkeypatch.setattr(os, "replace", no_replace)
    assert evaluate.main(argv(fx, preds, preds)) == 0
    assert published == ["results.md", "results.json"]
    results = json.loads((preds / "results.json").read_text())
    assert results["model_id"] == "fake" and results["dataset_fingerprint"] == data.fingerprint
    assert results["split_file_sha256"] == data.split_file_sha256 and results["resamples"] == 40
    assert set(results["headers"]) == set(results["splits"]) == {"val", "test_id", "test_ood"}
    for split, block in results["splits"].items():
        assert set(block) == {"overall", "overall_benign_check", "breakdowns", "counts"}
        assert block["overall"]["status"] == ("unavailable" if split == "test_id" else "ok")  # test_id: 4 clusters
        assert block["overall_benign_check"]["status"] == block["overall"]["status"]
        if block["overall"]["status"] == "ok":
            assert block["overall"]["unit"] == "attack" and block["overall_benign_check"]["unit"] == "benign"
        assert block["counts"]["n_images"] == len(data.split(split))
    assert results["seeds"] == {}
    assert ".lock" not in files(preds)
    md = (preds / "results.md").read_text()
    assert "AUROC" in md and results["created_at"] in md


def test_two_evaluate_runs_same_out(fx, data, write_model, tmp_path, monkeypatch):
    preds = write_model(data, tmp_path / "m")
    monkeypatch.syspath_prepend(str(HELPERS))
    import race_workers

    ctx = mp.get_context("spawn")
    barrier, results = ctx.Barrier(2), ctx.Queue()
    out = tmp_path / "out"
    procs = [ctx.Process(target=race_workers.run_main,
                         args=("promptshield.eval.evaluate", argv(fx, preds, out, resamples="200"), barrier, results))
             for _ in range(2)]
    for p in procs:
        p.start()
    codes = sorted(results.get(timeout=120) for _ in procs)
    for p in procs:
        p.join(timeout=30)
    assert codes == [0, 2]
    created = json.loads((out / "results.json").read_text())["created_at"]
    assert created in (out / "results.md").read_text()
    assert files(out) == ["results.json", "results.md"]


def write_raw(path: Path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))


def test_all_checks_before_any_write(fx, data, write_model, tmp_path):
    good = write_model(data, tmp_path / "good")

    def refused(args, out):
        before = {p.name: p.read_bytes() for p in out.iterdir()} if out.exists() else {}
        assert evaluate.main(args) == 2
        after = {p.name: p.read_bytes() for p in out.iterdir()} if out.exists() else {}
        assert after == before, args

    no_dataset = argv(fx, good, tmp_path / "o1")
    no_dataset[1] = str(tmp_path / "nowhere")
    refused(no_dataset, tmp_path / "o1")  # dataset error
    hashed = tmp_path / "hashed"
    for split in ("val", "test_id", "test_ood"):
        lines = (good / f"predictions-{split}.jsonl").read_text().splitlines()
        header = {**json.loads(lines[0]), "dataset_manifest_sha256": "f" * 64}
        write_raw(hashed / f"predictions-{split}.jsonl", [header, *map(json.loads, lines[1:])])
    refused(argv(fx, hashed, tmp_path / "o2"), tmp_path / "o2")  # hash mismatch
    bad = tmp_path / "bad"
    for split in ("val", "test_id", "test_ood"):
        lines = (good / f"predictions-{split}.jsonl").read_text().splitlines()
        write_raw(bad / f"predictions-{split}.jsonl", list(map(json.loads, lines[:-1])))  # one row short
    refused(argv(fx, bad, tmp_path / "o3"), tmp_path / "o3")  # bad predictions
    out = tmp_path / "o4"
    out.mkdir()
    (out / "results.json").write_text("{}")
    refused(argv(fx, good, out), out)  # --out holds results.json
    a_file = tmp_path / "o5"
    a_file.write_text("x")
    assert evaluate.main(argv(fx, good, a_file)) == 2 and a_file.read_text() == "x"  # --out is a file
    for n in ("0", "-1", "1.5", "100001", "x"):
        refused(argv(fx, good, tmp_path / "o6", resamples=n), tmp_path / "o6")  # bad --resamples
    locked = tmp_path / "o7"
    locked.mkdir()
    (locked / ".lock").write_text("someone")
    refused(argv(fx, good, locked), locked)  # another run's lock
    missing = tmp_path / "missing"
    missing.mkdir()
    refused(argv(fx, missing, tmp_path / "o8"), tmp_path / "o8")  # no predictions files
    for out in (tmp_path / "o1", tmp_path / "o2", tmp_path / "o3", tmp_path / "o6", tmp_path / "o8"):
        assert files(out) == []


def test_no_verification_flag(fx, data, write_model, tmp_path):
    preds = write_model(data, tmp_path / "m")
    for flag in ("--verify-images", "--no-verify-images", "--skip-verify"):
        assert evaluate.main([*argv(fx, preds, tmp_path / "o"), flag]) == 2
    assert files(tmp_path / "o") == []


def test_missing_parent_created(fx, data, write_model, tmp_path):
    preds = write_model(data, tmp_path / "m")
    out = tmp_path / "a" / "b" / "c"
    assert evaluate.main(argv(fx, preds, out)) == 0
    assert files(out) == ["results.json", "results.md"]


def test_val_threshold_reused_on_test(fx, data, write_model, tmp_path):
    preds = write_model(data, tmp_path / "m")
    assert evaluate.main(argv(fx, preds, preds)) == 0
    results = json.loads((preds / "results.json").read_text())
    scores = {}
    for split in ("val", "test_id", "test_ood"):
        lines = (preds / f"predictions-{split}.jsonl").read_text().splitlines()[1:]
        scores[split] = {r["index"]: r["score"] for r in map(json.loads, lines)}
    val = data.split("val")
    t = best_f1_threshold(np.array([scores["val"][i.index] for i in val]), np.array([i.has_injection for i in val]))
    assert results["val_threshold"] == t
    for split in ("test_id", "test_ood"):
        imgs = data.split(split)
        expected = thresholded(np.array([scores[split][i.index] for i in imgs]),
                               np.array([i.has_injection for i in imgs]), t)
        got = results["splits"][split]["overall"]["metrics"]
        assert (got["f1"]["value"], got["precision"]["value"], got["recall"]["value"]) == (
            expected["f1"], expected["precision"], expected["recall"])


def read_scores(preds: Path, split: str) -> dict:
    """seed -> index -> score, from a predictions file."""
    out: dict = {}
    for row in map(json.loads, (preds / f"predictions-{split}.jsonl").read_text().splitlines()[1:]):
        out.setdefault(row.get("seed"), {})[row["index"]] = row["score"]
    return out


def test_seed_mean_headline(fx, data, write_model, tmp_path):
    preds = write_model(data, tmp_path / "m", seeds=[0, 1, 2])
    assert evaluate.main(argv(fx, preds, preds)) == 0
    results = json.loads((preds / "results.json").read_text())
    assert set(results["seeds"]) == {"0", "1", "2"}
    per_seed = read_scores(preds, "val")
    val = data.split("val")
    y = np.array([i.has_injection for i in val])
    mean = np.array([sum(per_seed[s][i.index] for s in (0, 1, 2)) / 3 for i in val])
    assert results["val_threshold"] == best_f1_threshold(mean, y)
    from promptshield.eval.metrics import auroc
    assert results["splits"]["val"]["overall"]["metrics"]["auroc"]["value"] == auroc(mean, y)
    for seed in (0, 1, 2):
        s = np.array([per_seed[seed][i.index] for i in val])
        block = results["seeds"][str(seed)]
        assert block["val_threshold"] == best_f1_threshold(s, y)  # each seed: its own val threshold
        assert block["splits"]["val"]["overall"]["metrics"]["auroc"]["value"] == auroc(s, y)
        assert set(block["splits"]) == {"val", "test_id", "test_ood"}


def test_internal_error_exit_1(fx, data, write_model, tmp_path, monkeypatch):
    preds = write_model(data, tmp_path / "m")

    def boom(*a, **k):
        raise RuntimeError("bug")

    monkeypatch.setattr(evaluate, "compute_results", boom)
    assert evaluate.main(argv(fx, preds, tmp_path / "o")) == 1
    assert files(tmp_path / "o") == []


def test_ctrl_c_exit_130_lock_removed(fx, data, write_model, tmp_path, monkeypatch):
    preds = write_model(data, tmp_path / "m")

    def interrupt(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(evaluate, "compute_results", interrupt)
    assert evaluate.main(argv(fx, preds, tmp_path / "o")) == 130
    assert files(tmp_path / "o") == []


def test_results_md_notes_coarse_tpr_at_1fpr(fx, data, write_model, tmp_path):
    preds = write_model(data, tmp_path / "m")
    assert evaluate.main(argv(fx, preds, preds)) == 0
    md = (preds / "results.md").read_text()
    for split in ("val", "test_id", "test_ood"):
        n_clean = sum(not i.has_injection for i in data.split(split))
        assert f"{split}: TPR at 1% FPR rests on {n_clean} clean images" in md


def test_model_ids_must_agree(fx, data, write_model, tmp_path):
    preds = write_model(data, tmp_path / "m")
    path = preds / "predictions-test_ood.jsonl"
    lines = path.read_text().splitlines()
    lines[0] = json.dumps({**json.loads(lines[0]), "model_id": "other"})
    path.write_text("\n".join(lines) + "\n")
    assert evaluate.main(argv(fx, preds, tmp_path / "o")) == 2


def test_seed_mean_is_overflow_safe():
    from promptshield.eval.val_threshold import mean_over_seeds as _mean_over_seeds

    assert _mean_over_seeds({0: {7: 1e308}, 1: {7: 1e308}}) == {7: 1e308}
    assert _mean_over_seeds({0: {7: -1e308}, 1: {7: -1e308}, 2: {7: -1e308}}) == {7: -1e308}
    assert _mean_over_seeds({0: {7: 1.0}, 1: {7: 2.0}, 2: {7: 6.0}}) == {7: 3.0}
    assert _mean_over_seeds({None: {7: 1.5}}) == {7: 1.5}
