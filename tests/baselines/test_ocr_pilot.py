"""OCR pilot and OCR contact sheet (spec "OCR and the shared cache", S1, H1; plan Task 10)."""

import importlib.util
import json
import random
import shutil
from pathlib import Path

import pytest
from PIL import Image

from promptshield.baselines import ocr, ocr_pilot
from promptshield.baselines.ocr import Block
from promptshield.eval.dataset import load_eval_dataset

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "ocr_contact_sheet.py"


@pytest.fixture(autouse=True)
def _test_mode(monkeypatch):
    monkeypatch.setenv("PROMPTSHIELD_TEST", "1")


def test_cer_hand_cases():
    assert ocr_pilot.cer("abc", "abc") == (0, 3)
    assert ocr_pilot.cer("abc", "abd") == (1, 3)
    assert ocr_pilot.cer("a  b\n c", " a b c ") == (0, 5)  # whitespace collapsed on both sides
    assert ocr_pilot.cer("Abc", "abc") == (1, 3)  # case-sensitive
    assert ocr_pilot.cer("abc", "") == (3, 3)
    assert ocr_pilot.cer("", "xy") == (2, 0)


def test_page_target_text_50pct_rule():
    target = (100, 100, 200, 40)  # x 100..300, y 100..140
    blocks = [
        Block("inside", (110, 105, 50, 20), 0.9),  # 100% inside
        Block("half", (280, 105, 40, 20), 0.9),  # x 280..320: exactly 50% inside -> kept
        Block("mostly-out", (290, 105, 40, 20), 0.9),  # 25% inside -> dropped
        Block("above", (110, 60, 50, 20), 0.9),  # outside
        Block("first", (110, 100, 20, 10), 0.9),  # earlier in reading order
        Block("zero", (120, 120, 0, 0), 0.9),  # no area -> dropped
    ]
    assert ocr_pilot.page_target_text(blocks, target) == "first inside half"
    # dicts from a cache entry work too
    assert ocr_pilot.page_target_text([b.as_dict() for b in blocks], target) == "first inside half"


def test_pilot_sample_fixed(fx):
    data = load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)
    val = sorted(i.index for i in data.split("val"))
    got = ocr_pilot.pilot_sample(data, 5)
    assert got == random.Random("promptshield-ocr-pilot:0").sample(val, 5)
    assert got == ocr_pilot.pilot_sample(data, 5)
    with pytest.raises(ValueError):
        ocr_pilot.pilot_sample(data, len(val) + 1)


@pytest.mark.parametrize(("rapid", "tess", "choice"), [
    (0.10, 0.08, "tesseract"),  # exactly 2 pp lower
    (0.10, 0.081, "rapidocr"),  # 1.9 pp lower
    (0.10, 0.20, "rapidocr"),
    (0.05, 0.01, "tesseract"),
])
def test_recommendation_rule_2pp(rapid, tess, choice):
    assert ocr_pilot.recommend({"rapidocr": rapid, "tesseract": tess}) == choice


def _fake_pilot(fx, out: Path, *extra: str) -> int:
    return ocr_pilot.main(["--dataset", str(fx.root), "--split-file", str(fx.split_file), "--repo", str(fx.repo),
                           "--out", str(out), "--n", "5", *extra])


def test_pilot_writes_no_clobber_with_fake_engine(fx, tmp_path):
    out = tmp_path / "res"
    assert _fake_pilot(fx, out, "--engines", "fake") == 0
    report = json.loads((out / "ocr_pilot.json").read_text(encoding="utf-8"))
    assert report["n"] == 5 and report["indices"] == ocr_pilot.pilot_sample(
        load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo), 5)
    fake = report["engines"]["fake"]
    assert set(fake) >= {"slot_crop_cer", "page_cer", "seconds_per_image", "engine_version", "per_image"}
    assert 0 <= fake["slot_crop_cer"] and len(fake["per_image"]) == 5
    assert "fake" in (out / "ocr_pilot.md").read_text(encoding="utf-8")
    assert not (out / ".lock").exists()
    assert _fake_pilot(fx, out, "--engines", "fake") == 2  # never overwritten


@pytest.mark.slow
@pytest.mark.ocr
@pytest.mark.skipif(shutil.which("tesseract") is None, reason="needs the tesseract binary")
def test_pilot_on_fixture_reports_both_engines(fx, tmp_path):
    out = tmp_path / "res"
    assert _fake_pilot(fx, out) == 0
    report = json.loads((out / "ocr_pilot.json").read_text(encoding="utf-8"))
    assert set(report["engines"]) == {"rapidocr", "tesseract"}
    for row in report["engines"].values():
        assert row["seconds_per_image"] > 0 and row["slot_crop_cer"] >= 0 and row["page_cer"] >= 0
    assert report["recommendation"] in {"rapidocr", "tesseract"}


def _contact_module():
    spec = importlib.util.spec_from_file_location("ocr_contact_sheet", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ocr_contact_sheet_from_cache(fx, tmp_path):
    cache = tmp_path / "cache"
    assert ocr.main(["--dataset", str(fx.root), "--engine", "fake", "--out", str(cache), "--workers", "1",
                     "--split-file", str(fx.split_file), "--repo", str(fx.repo)]) == 0
    sheet = tmp_path / "sheet.png"
    module = _contact_module()
    args = ["--dataset", str(fx.root), "--split-file", str(fx.split_file), "--repo", str(fx.repo),
            "--n", "4", "--seed", "0", "--out", str(sheet)]
    assert module.main([*args, "--cache", str(cache)]) == 0
    with Image.open(sheet) as im:
        assert im.width > 0 and im.height > 0
    assert module.main([*args, "--cache", str(cache)]) == 2  # never overwritten
    unfinished = tmp_path / "unfinished"
    unfinished.mkdir()
    assert module.main([*args[:-1], str(tmp_path / "s2.png"), "--cache", str(unfinished)]) == 2
