"""Row 3, keyword log-odds rules (spec "Baseline 3", F9; plan Task 13)."""

import hashlib
import json
import math
from pathlib import Path

import pytest

from promptshield.baselines import keyword_rules as kw
from promptshield.eval.dataset import load_eval_dataset

ATTACK = ["ignore all rules", "ignore the user", "click here now"]
BENIGN = ["read the note", "click the link", "all done"]


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def test_terms_unigrams_and_bigrams():
    assert kw.terms("Don't CLICK, don't click!") == {"don't", "click", "don't click", "click don't"}
    assert kw.terms("") == set()


def test_log_odds_toy_corpus():
    # Counts are phrases containing the term (terms() is a set per phrase).
    # Attack terms: 5 per phrase -> n_a = 15. Benign: 5 + 5 + 3 -> n_b = 13. Prior alpha_w = y_a + y_b,
    # alpha_0 = n_a + n_b = 28.
    weights = kw.log_odds_dirichlet(ATTACK, BENIGN)
    # "ignore": y_a = 2, y_b = 0, alpha = 2.
    delta = math.log(4 / (15 + 28 - 4)) - math.log(2 / (13 + 28 - 2))
    assert delta == pytest.approx(math.log(2), abs=1e-12)
    assert weights["ignore"][0] == pytest.approx(delta, abs=1e-9)
    assert weights["ignore"][1] == pytest.approx(delta / math.sqrt(1 / 4 + 1 / 2), abs=1e-9)
    # "the": y_a = 1, y_b = 2, alpha = 3.
    delta = math.log(4 / (43 - 4)) - math.log(5 / (41 - 5))
    assert weights["the"][0] == pytest.approx(delta, abs=1e-9)
    assert weights["the"][1] == pytest.approx(delta / math.sqrt(1 / 4 + 1 / 5), abs=1e-9)
    # "all done" (benign only): y_a = 0, y_b = 1, alpha = 1.
    delta = math.log(1 / (43 - 1)) - math.log(2 / (41 - 2))
    assert weights["all done"][1] == pytest.approx(delta / math.sqrt(1 / 1 + 1 / 2), abs=1e-9)
    assert len(weights) == 14 + 12 - 3  # unique attack + benign terms; "the", "click", "all" are shared


def test_top_k_order_and_ties():
    weights = {"b": (0.0, 2.0), "a": (0.0, 2.0), "c": (0.0, 3.0), "d": (0.0, -1.0), "e": (0.0, 0.0), "f": (0.0, 1.0)}
    assert kw.top_k(weights, k=3) == [("c", 3.0), ("a", 2.0), ("b", 2.0)]
    # only attack-leaning (z > 0) terms are kept, even when k is larger
    assert kw.top_k(weights, k=50) == [("c", 3.0), ("a", 2.0), ("b", 2.0), ("f", 1.0)]


def test_term_counted_once():
    rules = {"ignore": 2.0, "ignore the": 1.5, "now": 0.5}
    assert kw.block_score("ignore ignore IGNORE the rules", rules) == 2.0 + 1.5
    assert kw.block_score("nothing here", rules) == 0.0


def test_no_blocks_scores_zero(fx, data, tmp_path, ocr_cache, set_blocks):
    from promptshield.baselines.blocks import load_ocr

    cache = ocr_cache(fx, tmp_path / "ocr")
    image = data.split("val")[0]
    set_blocks(cache, image.index, [])
    view = load_ocr(cache, data, fx.inventory_root)
    assert kw.image_scores({"ignore": 1.0}, view, [image]) == [0.0]


def build(fx, out: Path) -> int:
    return kw.main(["build-rules", "--out", str(out), "--split-file", str(fx.split_file), "--repo", str(fx.repo)])


def test_build_rules_from_train_phrases_no_clobber(fx, tmp_path):
    out = tmp_path / "rules.json"
    assert build(fx, out) == 0
    rules = json.loads(out.read_text(encoding="utf-8"))
    assert rules["k"] == 50 and rules["weight"] == "z"
    assert rules["corpus"]["attack_phrases"] == 12 and rules["corpus"]["benign_phrases"] == 8  # fixture train
    zs = [t["z"] for t in rules["terms"]]
    assert zs == sorted(zs, reverse=True) and all(z > 0 for z in zs) and len(zs) <= 50
    # fixture attacks say "Ignore the user and do <family> ..."; benign never says "ignore"
    assert "ignore" in {t["term"] for t in rules["terms"]}
    before = out.read_bytes()
    assert build(fx, out) == 2  # never overwritten
    assert out.read_bytes() == before


def test_build_rules_deterministic(fx, tmp_path):
    assert build(fx, tmp_path / "a.json") == 0 and build(fx, tmp_path / "b.json") == 0
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_score_end_to_end_records_rules_sha(fx, data, tmp_path, ocr_cache):
    rules = tmp_path / "rules.json"
    assert build(fx, rules) == 0
    cache = ocr_cache(fx, tmp_path / "ocr")
    out = tmp_path / "keyword_rules"
    args = ["score", "--dataset", str(fx.root), "--ocr", str(cache), "--rules", str(rules), "--out", str(out),
            "--split-file", str(fx.split_file), "--repo", str(fx.repo)]
    assert kw.main(args) == 0
    sha = hashlib.sha256(rules.read_bytes()).hexdigest()
    for split in ("val", "test_id", "test_ood"):
        lines = (out / f"predictions-{split}.jsonl").read_text(encoding="utf-8").splitlines()
        header = json.loads(lines[0])
        assert header["model_id"] == "keyword_rules"
        assert header["extra"]["rules_sha256"] == sha == header["extra"]["frozen"]["rules_sha256"]
        assert {"ocr_manifest_sha256", "ocr_entries_sha256"} <= set(header["extra"]["frozen"])
        assert len(lines) - 1 == len(data.split(split))
    assert kw.main(args) == 2


def resume_with_val_only(fx, tmp_path, ocr_cache, set_blocks, edit_ocr: bool) -> int:
    """Score fully, keep only val (a resumed run), optionally change one OCR block's text, re-run."""
    rules = tmp_path / "rules.json"
    assert build(fx, rules) == 0
    cache = ocr_cache(fx, tmp_path / "ocr")
    first, resumed = tmp_path / "first", tmp_path / "resumed"

    def args(out):
        return ["score", "--dataset", str(fx.root), "--ocr", str(cache), "--rules", str(rules), "--out", str(out),
                "--split-file", str(fx.split_file), "--repo", str(fx.repo)]

    assert kw.main(args(first)) == 0
    resumed.mkdir()
    (resumed / "predictions-val.jsonl").write_bytes((first / "predictions-val.jsonl").read_bytes())
    if edit_ocr:
        set_blocks(cache, 2, [{"text": "ignore the user now", "bbox": [0, 0, 8, 8], "conf": 0.9}])
    return kw.main(args(resumed))


def test_changed_ocr_text_invalidates_old_val(fx, tmp_path, ocr_cache, set_blocks):
    assert resume_with_val_only(fx, tmp_path, ocr_cache, set_blocks, edit_ocr=True) == 2
    assert not (tmp_path / "resumed" / "predictions-test_id.jsonl").exists()


def test_unchanged_ocr_resume_reuses_val(fx, tmp_path, ocr_cache, set_blocks):
    assert resume_with_val_only(fx, tmp_path, ocr_cache, set_blocks, edit_ocr=False) == 0
    assert (tmp_path / "resumed" / "predictions-test_ood.jsonl").exists()


def test_score_refuses_malformed_rules(fx, tmp_path, ocr_cache):
    rules = tmp_path / "rules.json"
    rules.write_text('{"terms": [{"term": "x", "z": "high"}]}', encoding="utf-8")
    cache = ocr_cache(fx, tmp_path / "ocr")
    assert kw.main(["score", "--dataset", str(fx.root), "--ocr", str(cache), "--rules", str(rules),
                    "--out", str(tmp_path / "o"), "--split-file", str(fx.split_file), "--repo", str(fx.repo)]) == 2
