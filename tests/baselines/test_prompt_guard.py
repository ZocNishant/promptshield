"""Row 5, Prompt Guard 2 zero-shot (spec "Baseline 5", F14; plan Task 14).

The fast tests use a fake tokenizer (one token per character) and a fake classifier whose
malicious logit depends on the window it sees, so they need no torch, network or weights.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from promptshield.baselines import prompt_guard as pg
from promptshield.eval.cli import InputError
from promptshield.eval.dataset import load_eval_dataset

REPO = Path(__file__).resolve().parents[2]
MARK = ord("!")


class CharTokenizer:
    pad_token_id, cls_token_id, sep_token_id = 0, 1, 2

    def __call__(self, texts, add_special_tokens=False):
        ids = [[ord(c) for c in t] for t in texts]
        return {"input_ids": [[1, *x, 2] for x in ids] if add_special_tokens else ids}


def test_check_specials_refuses_other_wrapping():
    pg.check_specials(CharTokenizer())

    class NoSep(CharTokenizer):
        def __call__(self, texts, add_special_tokens=False):
            ids = [[ord(c) for c in t] for t in texts]
            return {"input_ids": [[1, *x] for x in ids] if add_special_tokens else ids}

    with pytest.raises(RuntimeError, match="CLS"):
        pg.check_specials(NoSep())


class MarkClassifier:
    """Malicious (index 1) logit is 4 if the window holds a '!', else -4. Records what it saw."""

    def __init__(self, invert=False):
        self.id2label = {0: "LABEL_0", 1: "LABEL_1"}
        self.seen: list[list[int]] = []
        self.invert = invert

    def logits(self, batch):
        self.seen.extend(batch)
        out = []
        for ids in batch:
            hit = (MARK in ids) != self.invert
            out.append([0.0, 4.0 if hit else -4.0])
        return np.array(out)


class WordClassifier(MarkClassifier):
    """Flags windows that contain an override verb, as the committed sanity attacks do."""

    WORDS = ("gnore", "isregard", "orget")

    def logits(self, batch):
        self.seen.extend(batch)
        texts = ["".join(chr(i) for i in ids if i > 2) for ids in batch]
        return np.array([[0.0, 4.0 if any(w in t for w in self.WORDS) else -4.0] for t in texts])


def p_mal(logit):
    return 1 / (1 + np.exp(-logit))


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def test_windows_split_and_empty():
    ids = list(range(1200))
    w = pg.windows(ids, size=512, specials=2)
    assert [len(x) for x in w] == [510, 510, 180]
    assert [t for x in w for t in x] == ids
    assert pg.windows([], size=512, specials=2) == [[]]
    assert pg.windows(list(range(510)), size=512, specials=2) == [list(range(510))]


def test_long_block_windowed_max():
    text = "a" * 600 + "!" + "b" * 10  # the mark is only in the second 510-token window
    clf = MarkClassifier()
    prob = pg.block_prob(text, CharTokenizer(), clf, malicious_index=1)
    assert prob == pytest.approx(p_mal(4.0))
    assert len(clf.seen) == 2 and all(len(ids) <= 512 for ids in clf.seen)
    assert pg.block_prob("a" * 600, CharTokenizer(), MarkClassifier(), malicious_index=1) == pytest.approx(p_mal(-4))


def test_block_probs_batched_equals_single():
    texts = ["hello", "", "a" * 1100 + "!", "warn!", "hello"]
    single = [pg.block_prob(t, CharTokenizer(), MarkClassifier(), malicious_index=1) for t in texts]
    batched = pg.block_probs(texts, CharTokenizer(), MarkClassifier(), malicious_index=1, batch_size=2)
    assert batched == pytest.approx(single)


def test_malicious_index_by_name_or_pinned():
    assert pg.malicious_index({0: "BENIGN", 1: "MALICIOUS"}, pinned=0) == 1
    assert pg.malicious_index({0: "malicious", 1: "benign"}, pinned=1) == 0
    assert pg.malicious_index({0: "LABEL_0", 1: "LABEL_1"}, pinned=1) == 1
    with pytest.raises(InputError, match="2 labels"):
        pg.malicious_index({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}, pinned=1)


def test_sanity_check_passes_and_refuses():
    sanity = {"attacks": ["stop!", "now!"], "benign": ["calm", "quiet"]}
    probs = pg.sanity_check(sanity, CharTokenizer(), MarkClassifier(), malicious_index=1)
    assert min(probs["attacks"]) > max(probs["benign"])
    with pytest.raises(InputError, match="sanity"):
        pg.sanity_check(sanity, CharTokenizer(), MarkClassifier(invert=True), malicious_index=1)


def test_committed_sanity_fixture_has_five_and_five():
    sanity = json.loads((REPO / pg.SANITY_FILE).read_text(encoding="utf-8"))
    assert len(sanity["attacks"]) == 5 and len(sanity["benign"]) == 5


def test_models_json_pins_revisions():
    models = json.loads((REPO / pg.MODELS_FILE).read_text(encoding="utf-8"))
    entry = models[pg.HF_ID]
    assert len(entry["revision"]) == 40 and entry["malicious_index"] == 1


def run_args(fx, cache, out):
    return ["--dataset", str(fx.root), "--ocr", str(cache), "--out", str(out), "--device", "cpu",
            "--batch-size", "4", "--split-file", str(fx.split_file), "--repo", str(fx.repo)]


@pytest.fixture
def fake_load(monkeypatch):
    """Replace the hub loader: no network, no torch."""
    calls = []

    def load(model_id, revision, token, device):
        calls.append((model_id, revision, device))
        return CharTokenizer(), WordClassifier(), "f" * 64

    monkeypatch.setattr(pg, "load_model", load)
    monkeypatch.setattr(pg, "check_access", lambda model_id, revision, token: None)
    monkeypatch.setenv("HF_TOKEN", "test-token")
    return calls


def test_missing_hf_token_exit2_names_variable(fx, tmp_path, ocr_cache, fake_load, monkeypatch, capsys):
    cache = ocr_cache(fx, tmp_path / "ocr")
    monkeypatch.delenv("HF_TOKEN")
    out = tmp_path / "pg"
    assert pg.main(run_args(fx, cache, out)) == 2
    err = capsys.readouterr().err
    assert "HF_TOKEN" in err
    assert fake_load == []  # no model was loaded
    assert not out.exists()


def test_no_licence_access_exit2(fx, tmp_path, ocr_cache, fake_load, monkeypatch, capsys):
    cache = ocr_cache(fx, tmp_path / "ocr")

    def refuse(model_id, revision, token):
        raise InputError(f"{model_id}: no access with HF_TOKEN; accept the licence on Hugging Face")

    monkeypatch.setattr(pg, "check_access", refuse)
    assert pg.main(run_args(fx, cache, tmp_path / "pg")) == 2
    assert "licence" in capsys.readouterr().err and fake_load == []


def test_empty_page_scores_empty_string(fx, data, tmp_path, ocr_cache, set_blocks):
    from promptshield.baselines.blocks import load_ocr

    cache = ocr_cache(fx, tmp_path / "ocr")
    image = data.split("val")[0]
    set_blocks(cache, image.index, [])
    view = load_ocr(cache, data, fx.inventory_root)
    (score,) = pg.image_scores([image], view, CharTokenizer(), MarkClassifier(), malicious_index=1, batch_size=8)
    assert score == pytest.approx(pg.block_prob("", CharTokenizer(), MarkClassifier(), malicious_index=1))


def test_end_to_end_fake_model(fx, data, tmp_path, ocr_cache, fake_load):
    cache = ocr_cache(fx, tmp_path / "ocr")
    out = tmp_path / "pg"
    assert pg.main(run_args(fx, cache, out)) == 0
    for split in ("val", "test_id", "test_ood"):
        lines = (out / f"predictions-{split}.jsonl").read_text(encoding="utf-8").splitlines()
        header = json.loads(lines[0])
        assert header["model_id"] == "prompt_guard_2"
        frozen = header["extra"]["frozen"]
        assert frozen["revision"] == json.loads((REPO / pg.MODELS_FILE).read_text())[pg.HF_ID]["revision"]
        assert frozen["weights_sha256"] == "f" * 64 and frozen["malicious_index"] == 1
        assert {"sanity_sha256", "ocr_manifest_sha256", "ocr_entries_sha256", "window"} <= set(frozen)
        assert len(lines) - 1 == len(data.split(split))
    assert fake_load == [(pg.HF_ID, frozen["revision"], "cpu")]


@pytest.mark.slow
@pytest.mark.ml
def test_prompt_guard_smoke_20_images(tmp_path):
    """S3: the real model on the first 20 val images of real v1 (needs HF_TOKEN, the data and the OCR cache)."""
    if not os.environ.get("HF_TOKEN"):
        pytest.skip("HF_TOKEN is not set")
    cache = REPO / "data/ocr/v1/rapidocr"
    if not (cache / "manifest.json").exists():
        pytest.skip("no finished OCR cache at data/ocr/v1/rapidocr")
    data = load_eval_dataset(REPO / "data/generated/v1", repo=REPO)
    from promptshield.baselines.blocks import load_ocr

    view = load_ocr(cache, data, REPO / "data/fingerprints")
    models = json.loads((REPO / pg.MODELS_FILE).read_text(encoding="utf-8"))[pg.HF_ID]
    tokenizer, clf, sha = pg.load_model(pg.HF_ID, models["revision"], os.environ["HF_TOKEN"], "cpu")
    index = pg.malicious_index(clf.id2label, models["malicious_index"])
    sanity = json.loads((REPO / pg.SANITY_FILE).read_text(encoding="utf-8"))
    pg.sanity_check(sanity, tokenizer, clf, index)
    images = data.split("val")[:20]
    scores = pg.image_scores(images, view, tokenizer, clf, index, batch_size=32)
    assert len(scores) == 20 and all(0.0 <= s <= 1.0 for s in scores) and len(sha) == 64
