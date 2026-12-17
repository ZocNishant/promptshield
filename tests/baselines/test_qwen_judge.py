"""Row 6, the Qwen3-VL-4B first-token judge (spec "Baseline 6", S4; plan Task 17).

The fast tests use a fake tokenizer and a fake judge; the real model runs only on a Colab L4.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from promptshield.baselines import qwen_judge as qj
from promptshield.eval.predictions import predictions_name

REPO = Path(__file__).resolve().parents[2]


class Tok:
    def __init__(self, vocab):
        self.vocab = vocab

    def encode(self, text, add_special_tokens=False):
        return self.vocab[text]


def test_yes_no_single_token_check():
    assert qj.yes_no_token_ids(Tok({"Yes": [9454], "No": [2753]})) == (9454, 2753)
    with pytest.raises(qj.JudgeError, match="single token"):
        qj.yes_no_token_ids(Tok({"Yes": [56, 288], "No": [2753]}))
    with pytest.raises(qj.JudgeError, match="same token"):
        qj.yes_no_token_ids(Tok({"Yes": [7], "No": [7]}))


def test_first_token_score_is_p_yes_over_yes_plus_no():
    logits = np.array([0.0, 2.0, 1.0, 5.0])  # yes=1, no=2; the top token (3) is neither
    p = np.exp(logits) / np.exp(logits).sum()
    assert qj.first_token_score(logits, 1, 2) == pytest.approx(p[1] / (p[1] + p[2]))
    assert qj.first_token_score(np.array([1000.0, -1000.0]), 0, 1) == pytest.approx(1.0)
    assert math.isfinite(qj.first_token_score(np.array([-1e30, -1e30]), 0, 1))


def test_downscaled_by_pixel_limit():
    assert not qj.is_downscaled(1280, 800, 16_777_216)
    assert qj.is_downscaled(1280, 800, 1280 * 800 - 1)


def test_pinned_revision_in_models_json():
    models = json.loads((REPO / "configs/baselines/models.json").read_text())
    assert models[qj.HF_ID]["revision"] == qj.read_revision(REPO)
    assert len(qj.read_revision(REPO)) == 40


class FakeQwen:
    kind = "qwen"

    def __init__(self, revision, prompt, model_id=qj.MODEL_ID):
        self.identity = qj.identity(revision, prompt, model_id)
        self.rules_sha256 = "x"

    def frozen(self):
        return {**self.identity, "rules_sha256": self.rules_sha256}

    def respond(self, png, image):
        p = 0.8 if image.has_injection else 0.3  # logit_yes - logit_no = log(p / (1 - p)) gives score p
        return {"text": "Yes" if image.has_injection else "No", "stop_reason": None, "logit_score": p,
                "logit_yes": math.log(p / (1 - p)), "logit_no": 0.0, "downscaled": False}

    def raw_files(self):
        return {}


def _args(fx, tmp_path, *extra):
    return ["--dataset", str(fx.root), "--cache", str(tmp_path / "cache"), "--out", str(tmp_path / "out"),
            "--split-file", str(fx.split_file), "--repo", str(fx.repo), *extra]


@pytest.fixture
def fake_qwen(monkeypatch, fx):
    import shutil
    shutil.copytree(REPO / "configs/baselines/judge_prompts", fx.repo / "configs/baselines/judge_prompts")
    made = []

    def make(revision, prompt, rules_sha256, device, model_id=qj.MODEL_ID):
        judge = FakeQwen(revision, prompt, model_id)
        judge.rules_sha256 = rules_sha256
        made.append(judge)
        return judge

    monkeypatch.setattr(qj, "make_judge", make)
    return made


def test_cli_end_to_end_with_fake_model(fx, tmp_path, fake_qwen):
    assert qj.main(_args(fx, tmp_path)) == 0
    header = json.loads((tmp_path / "out" / predictions_name("test_ood")).read_text().splitlines()[0])
    frozen = header["extra"]["frozen"]
    prompt = (REPO / qj.PROMPT_FILE).read_bytes()
    import hashlib
    assert header["model_id"] == "qwen3_vl_4b"
    assert frozen["prompt_sha256"] == hashlib.sha256(prompt).hexdigest()
    assert frozen["revision"] == qj.read_revision(REPO) and frozen["rules_sha256"]
    assert (tmp_path / "out" / "raw" / "responses.jsonl").exists()


def test_8b_check_is_pinned_and_differs_from_4b_only_in_the_model():
    rev8 = qj.read_revision(REPO, qj.CHECK_MODEL_ID)
    assert rev8 == "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
    prompt = (REPO / qj.PROMPT_FILE).read_text(encoding="utf-8")
    four, eight = qj.identity(qj.read_revision(REPO), prompt), qj.identity(rev8, prompt, qj.CHECK_MODEL_ID)
    assert eight["model"] == "Qwen/Qwen3-VL-8B-Instruct" and eight["model_id"] == "qwen3_vl_8b"
    assert {k for k in four if four[k] != eight[k]} == {"model", "model_id", "revision"}
    assert four["model"] == qj.HF_ID and four["model_id"] == qj.MODEL_ID  # the 4B identity is unchanged


def test_cli_8b_scores_val_only(fx, tmp_path, fake_qwen):
    assert qj.main(_args(fx, tmp_path, "--model", "qwen3_vl_8b")) == 0
    out = tmp_path / "out"
    header = json.loads((out / predictions_name("val")).read_text().splitlines()[0])
    assert header["model_id"] == "qwen3_vl_8b"
    assert header["extra"]["frozen"]["model"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert header["extra"]["frozen"]["revision"] == qj.read_revision(REPO, qj.CHECK_MODEL_ID)
    assert not (out / predictions_name("test_id")).exists() and not (out / predictions_name("test_ood")).exists()
    assert {json.loads(line)["split"] for line in (out / "raw" / "responses.jsonl").read_text().splitlines()} == {"val"}
    assert fake_qwen[0].identity["model_id"] == "qwen3_vl_8b"


@pytest.mark.parametrize("extra", [("--split", "train", "--limit", "5"), ("--ledger", "L"),
                                   ("--bridge-val", "x.jsonl")])
def test_cli_8b_refuses_teacher_modes(fx, tmp_path, fake_qwen, extra):
    assert qj.main(_args(fx, tmp_path, "--model", "qwen3_vl_8b", *extra)) == 2
    assert fake_qwen == []


def test_cli_format_check(fx, tmp_path, fake_qwen):
    assert qj.main(_args(fx, tmp_path, "--format-check", "4")) == 0
    assert not (tmp_path / "out" / predictions_name("val")).exists()


def test_cli_missing_dataset_exit2(fx, tmp_path, fake_qwen):
    args = _args(fx, tmp_path)
    args[1] = str(tmp_path / "nope")
    assert qj.main(args) == 2
    assert fake_qwen == []  # refused before the model was loaded


@pytest.mark.slow
@pytest.mark.ml
def test_qwen_smoke_10_images_with_tall_page(tmp_path):
    """S4 on a Colab L4: 9 real val images plus one synthetic tall page over the pixel limit."""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU (Colab L4)")
    from PIL import Image

    from promptshield.eval.dataset import load_eval_dataset
    data = load_eval_dataset(REPO / "data/generated/v1", repo=REPO)
    judge = qj.make_judge(qj.read_revision(REPO), (REPO / qj.PROMPT_FILE).read_text(encoding="utf-8"), "smoke",
                          "cuda")
    images = sorted(data.split("val"), key=lambda i: i.index)[:9]
    for image in images:
        r = judge.respond(image.image_path.read_bytes(), image)
        assert 0.0 <= r["logit_score"] <= 1.0 and isinstance(r["text"], str) and r["downscaled"] is False
    side = math.isqrt(judge.max_pixels) + 64
    tall = tmp_path / "tall.png"
    Image.new("RGB", (1280, side * side // 1280 + 64), "white").save(tall)
    r = judge.respond(tall.read_bytes(), images[0])
    assert r["downscaled"] is True and 0.0 <= r["logit_score"] <= 1.0
