"""``compare --threshold-rule val_clean_fpr<=0.05``: Holm families, exploratory labelling without the
Lock 2 chain, descriptive pairs, and refusals (plan Task 10)."""

import argparse
import json
import sys
from pathlib import Path

import pytest

from promptshield.eval import cli, compare, evaluate
from promptshield.eval.compare import FrozenFamily, build_step4_summary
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


def chain(pairs=(("aux", "noaux"),), resamples=N, valid=None, family="3"):
    """A stub Lock 2 chain check: the frozen family definition from the lock (tests only)."""
    valid = valid or {}
    def check(name):
        if name != family:
            return None
        models = {m for pair in pairs for m in pair}
        return FrozenFamily(comparisons=tuple(pairs), resamples=resamples,
                            valid_seeds={m: frozenset(valid.get(m, {0, 1, 2})) for m in models})
    return check


def test_family_confirmatory_with_stub_chain(fx, root, tmp_path):
    s = build_step4_summary(args_for(fx, root, tmp_path / "o", ["aux", "noaux"], family=[("3", [("aux", "noaux")])]),
                            chain_check=chain())
    fam = s["families"]["3"]
    comp = fam["comparisons"][0]
    t = comp["splits"]["test_ood"]
    assert fam["status"] == "confirmatory" and comp["holm_p"] == t["p"]  # one comparison: Holm p = raw p
    winner = "aux" if t["d_hat"] > 0 else "noaux"
    assert comp["beats"] == (winner if t["p"] < 0.05 else None)


def test_chain_with_missing_valid_seed_is_exploratory(fx, root, tmp_path):
    s = build_step4_summary(args_for(fx, root, tmp_path / "o", ["aux", "noaux"], family=[("3", [("aux", "noaux")])]),
                            chain_check=chain(valid={"noaux": {0, 1}}))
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


# ---- Codex review of PR #35, P2: a confirmatory family needs the frozen definition and seeds 0–2 -----

def test_two_loaded_seeds_never_confirmatory(fx, root, tmp_path):
    """The chain says 0–2 are valid in both arms, but only seeds 0 and 1 of 'short' were loaded."""
    s = build_step4_summary(args_for(fx, root, tmp_path / "o", ["aux", "short"], family=[("3", [("aux", "short")])]),
                            chain_check=chain(pairs=(("aux", "short"),)))
    fam = s["families"]["3"]
    assert fam["status"] == "exploratory" and fam["comparisons"][0]["holm_p"] is None
    assert "beats" not in fam["comparisons"][0] and "seeds" in fam["reason"]


def test_seed_outside_0_2_never_enters(fx, data, root, tmp_path):
    write_arm(data, root / "aux7", model_id="aux7", seeds=(0, 1, 2, 7))
    write_arm(data, root / "noaux7", model_id="noaux7", seeds=(0, 1, 2, 7),
              rule=lambda image, seed: logit_rule(image, seed + 7) * 0.5)
    for m in ("aux7", "noaux7"):
        evaluated(fx, root / m)
    s = build_step4_summary(args_for(fx, root, tmp_path / "o", ["aux7", "noaux7"],
                                     family=[("3", [("aux7", "noaux7")])]),
                            chain_check=chain(pairs=(("aux7", "noaux7"),), valid={"aux7": {0, 1, 2, 7},
                                                                                  "noaux7": {0, 1, 2, 7}}))
    fam = s["families"]["3"]
    assert fam["status"] == "confirmatory"
    assert all(r["seeds_used"] == [0, 1, 2] for r in fam["comparisons"][0]["splits"].values())


@pytest.mark.parametrize("case", ["pairs", "resamples", "extra_comparison"])
def test_definition_must_match_frozen(fx, root, tmp_path, case):
    family = [("3", [("aux", "noaux")])]
    check = chain()
    if case == "pairs":
        family = [("3", [("noaux", "aux")])]
    elif case == "resamples":
        check = chain(resamples=N + 1)
    else:
        family = [("3", [("aux", "noaux"), ("aux", "short")])]
    with pytest.raises(cli.InputError, match="frozen"):
        build_step4_summary(args_for(fx, root, tmp_path / "o", ["aux", "noaux", "short"], family=family),
                            chain_check=check)


def test_unregistered_family_is_exploratory(fx, root, tmp_path):
    s = build_step4_summary(args_for(fx, root, tmp_path / "o", ["aux", "noaux"], family=[("x", [("aux", "noaux")])]),
                            chain_check=chain())
    fam = s["families"]["x"]
    assert fam["status"] == "exploratory" and "pre-registered" in fam["reason"]
    assert fam["comparisons"][0]["holm_p"] is None


def test_beats_shown_only_on_test_ood_row():
    from promptshield.eval.report import render_step4_summary
    ok = {"status": "ok", "d_hat": 0.1, "ci": [0.05, 0.15], "p": 0.001, "zero_bootstrap_spread": False,
          "seeds_used": [0, 1, 2]}
    s = {"threshold_rule": RULE, "models": {}, "pairs": [], "families": {"3": {
        "status": "confirmatory", "reason": None, "comparisons": [
            {"a": "aux", "b": "noaux", "holm_p": 0.001, "beats": "aux",
             "splits": {"val": ok, "test_id": ok, "test_ood": ok}}]}}}
    rows = [line for line in render_step4_summary(s).splitlines() if line.startswith("| aux | noaux |")]
    assert [line.endswith("| aux |") for line in rows] == [False, False, True]


def test_predictions_root_separate_from_results(fx, data, tmp_path):
    """Codex review of PR #35, P2: the post-hoc Step 3 rows keep their predictions under Step 3; compare
    reads predictions from --predictions-root and records/results from --results-root, and keeps the
    post-hoc label."""
    preds = tmp_path / "step-3"
    write_folder(data, preds / "base", model_id="base", slots=None)
    write_folder(data, preds / "other", model_id="other", slots=None,
                 rule=lambda image, seed: logit_rule(image, (seed or 0) + 3))
    rows = tmp_path / "rows"
    from promptshield.eval.threshold_rule import publish_folder
    for m in ("base", "other"):
        (rows / m).mkdir(parents=True)
        publish_folder(preds / m, data, record_path=rows / m / "val_threshold.json")
        evaluate.write_step4_results(data, preds / m, rows / m, N, threshold_dir=rows / m, post_hoc=True)
    out = tmp_path / "cmp"
    assert compare.main(["--results-root", str(rows), "--predictions-root", str(preds), "--models", "base,other",
                         "--pair", "base:other", "--out", str(out), "--threshold-rule", RULE, *common(fx)]) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["models"]["base"]["post_hoc_note"] == "threshold rule chosen post hoc for baselines"
    assert s["pairs"][0]["splits"]["test_ood"]["status"] == "ok"
    assert "post hoc" in (out / "summary.md").read_text()
