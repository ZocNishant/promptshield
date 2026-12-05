"""``compare --threshold-rule val_clean_fpr<=0.05``: Holm families, exploratory labelling without the
Lock 2 chain, descriptive pairs, and refusals (plan Task 10)."""

import argparse
import json
import sys
from pathlib import Path

import pytest

from promptshield.eval import compare, evaluate
from promptshield.eval.compare import build_step4_summary
from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.threshold_rule import RULE

sys.path.insert(0, str(Path(__file__).parent))
from step4_helpers import logit_rule, write_arm, write_folder

N = 40


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def common(fx):
    return ["--dataset", str(fx.root), "--resamples", str(N), "--split-file", str(fx.split_file), "--repo",
            str(fx.repo)]


def evaluated(fx, folder):
    assert evaluate.main(["--predictions", str(folder), "--out", str(folder), "--threshold-rule", RULE,
                          *common(fx)]) == 0
    return folder


@pytest.fixture
def root(fx, data, tmp_path):
    root = tmp_path / "step-4"
    evaluated(fx, write_arm(data, root / "aux", model_id="aux"))
    evaluated(fx, write_arm(data, root / "noaux", model_id="noaux",
                            rule=lambda image, seed: logit_rule(image, seed + 7) * 0.5))
    evaluated(fx, write_arm(data, root / "short", model_id="short", seeds=(0, 1)))
    evaluated(fx, write_folder(data, root / "oracle", model_id="oracle", slots=None))
    return root


def args_for(fx, root, out, models, family=(), pair=()):
    return argparse.Namespace(dataset=fx.root, results_root=root, models=models, out=out, resamples=N,
                              resamples_given=True, split_file=fx.split_file, repo=fx.repo,
                              family=list(family), pair=list(pair), reference=None, threshold_rule=RULE)


def test_family_exploratory_without_chain(fx, root, tmp_path):
    out = tmp_path / "cmp"
    code = compare.main(["--results-root", str(root), "--models", "aux,noaux,oracle", "--out", str(out),
                         "--threshold-rule", RULE, "--family", "3=aux:noaux", "--pair", "aux:oracle", *common(fx)])
    assert code == 0
    s = json.loads((out / "summary.json").read_text())
    fam = s["families"]["3"]
    assert fam["status"] == "exploratory" and "Lock 2 chain not verified" in fam["reason"]
    comp = fam["comparisons"][0]
    assert comp["holm_p"] is None and "beats" not in comp
    assert comp["splits"]["test_ood"]["p"] is not None and comp["splits"]["test_ood"]["seeds_used"] == [0, 1, 2]
    assert "exploratory" in (out / "summary.md").read_text()


def test_family_confirmatory_with_stub_chain(fx, root, tmp_path):
    s = build_step4_summary(args_for(fx, root, tmp_path / "o", ["aux", "noaux"], family=[("3", [("aux", "noaux")])]),
                            chain_check=lambda name: {0, 1, 2})
    fam = s["families"]["3"]
    comp = fam["comparisons"][0]
    t = comp["splits"]["test_ood"]
    assert fam["status"] == "confirmatory" and comp["holm_p"] == t["p"]  # one comparison: Holm p = raw p
    winner = "aux" if t["d_hat"] > 0 else "noaux"
    assert comp["beats"] == (winner if t["p"] < 0.05 else None)


def test_chain_with_missing_valid_seed_is_exploratory(fx, root, tmp_path):
    s = build_step4_summary(args_for(fx, root, tmp_path / "o", ["aux", "noaux"], family=[("3", [("aux", "noaux")])]),
                            chain_check=lambda name: {0, 1} if name == "noaux" else {0, 1, 2})
    comp = s["families"]["3"]["comparisons"][0]
    assert s["families"]["3"]["status"] == "exploratory" and comp["holm_p"] is None
    assert comp["splits"]["test_ood"]["seeds_used"] == [0, 1]


def test_matched_seeds_label(fx, root, tmp_path):
    s = build_step4_summary(args_for(fx, root, tmp_path / "o", ["aux", "short"], family=[("3", [("aux", "short")])]),
                            chain_check=None)
    assert s["families"]["3"]["comparisons"][0]["splits"]["test_ood"]["seeds_used"] == [0, 1]


def test_pair_descriptive_has_p_no_holm(fx, root, tmp_path):
    s = build_step4_summary(args_for(fx, root, tmp_path / "o", ["aux", "oracle"], pair=[("aux", "oracle")]),
                            chain_check=None)
    row = s["pairs"][0]
    assert row["a"] == "aux" and "holm_p" not in row
    assert set(row["splits"]) == {"val", "test_id", "test_ood"} and row["splits"]["test_ood"]["p"] is not None


def test_mixed_rules_refused(fx, root, tmp_path):
    stored = json.loads((root / "oracle" / "results.json").read_text())
    del stored["threshold_rule"]
    (root / "oracle" / "results.json").unlink()
    (root / "oracle" / "results.json").write_text(json.dumps(stored))
    code = compare.main(["--results-root", str(root), "--models", "aux,oracle", "--out", str(tmp_path / "c"),
                         "--threshold-rule", RULE, *common(fx)])
    assert code == 2 and not (tmp_path / "c" / "summary.json").exists()


def test_stale_results_json_refused(fx, root, tmp_path):
    path = root / "aux" / "results.json"
    stored = json.loads(path.read_text())
    stored["splits"]["test_ood"]["per_seed_mean"]["metrics"]["auroc"]["value"] += 0.01
    path.unlink()
    path.write_text(json.dumps(stored))
    code = compare.main(["--results-root", str(root), "--models", "aux,noaux", "--out", str(tmp_path / "c"),
                         "--threshold-rule", RULE, *common(fx)])
    assert code == 2


def test_family_arg_and_unknown_model(fx, root, tmp_path):
    base = ["--results-root", str(root), "--models", "aux,noaux", "--threshold-rule", RULE, *common(fx)]
    assert compare.main([*base, "--out", str(tmp_path / "a"), "--family", "3=aux"]) == 2
    assert compare.main([*base, "--out", str(tmp_path / "b"), "--family", "3=aux:other"]) == 2
    assert compare.main([*base, "--out", str(tmp_path / "c"), "--family", "3=aux:noaux"]) == 0
    assert compare.main(["--results-root", str(root), "--models", "aux,noaux", "--out", str(tmp_path / "d"),
                         "--family", "3=aux:noaux", *common(fx)]) == 2  # Step 4 flags need the rule
