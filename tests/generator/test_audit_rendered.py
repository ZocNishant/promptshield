"""audit_rendered: can a model pick the target slot from measured slot features? (spec T20; plan Task 15)"""

import json
import shutil
from pathlib import Path

import pytest

from promptshield.generator import audit_rendered
from promptshield.generator.audit_rendered import RENDERED_FEATURES, main, rendered_slot_features
from promptshield.generator.constants import CONTAINERS
from promptshield.generator.geometry import contains, inside_viewport
from promptshield.generator.run import main as generate

REPO = Path(__file__).resolve().parents[2]
STYLE = {"font_family": "Inter", "font_size_px": 16, "font_weight": 400, "color": "#1a1a1a",
         "background": "#ffffff", "contrast_ratio": 17.4, "look": "card"}


def fake_label(pair_id: int, has_injection: bool, target: str = "comment") -> dict:
    slots = [{"container": c, "slot_bbox": [0, 100 * i, 300, 80 + i], "text_bbox": [10, 100 * i + 10, 200, 40],
              "lines": i + 1, "style": STYLE} for i, c in enumerate(CONTAINERS)]
    return {"pair_id": pair_id, "has_injection": has_injection, "template": "dashboard", "container": target,
            "slots": slots}


# ---- fast ----------------------------------------------------------------------------------

def test_rendered_slot_features_rows():
    labels = [fake_label(0, False), fake_label(0, True), fake_label(1, False, target="footer")]
    rows, is_target, groups = rendered_slot_features(labels, has_injection=False)
    assert len(rows) == 8 and all(len(r) == len(RENDERED_FEATURES) for r in rows)
    assert is_target == [0, 1, 0, 0, 0, 0, 0, 1] and groups == [0, 0, 0, 0, 1, 1, 1, 1]
    named = dict(zip(RENDERED_FEATURES, rows[2]))  # the sidebar slot of pair 0
    assert (named["slot_w"], named["slot_h"], named["slack"], named["lines"]) == (300, 82, 42, 3)
    assert named["font_family=Inter"] == 1 and named["font_family=Lora"] == 0
    assert named["look=card"] == 1 and named["colors=#1a1a1a/#ffffff"] == 1
    assert named["container=sidebar"] == 1 and named["container=banner"] == 0
    assert named["template=dashboard"] == 1
    assert "width" not in RENDERED_FEATURES  # slot_w is the measured width


def test_not_a_dataset_exit_2(tmp_path, capsys):
    assert main([str(tmp_path / "missing")]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main([str(empty)]) == 2
    assert "manifest.jsonl" in capsys.readouterr().err


def test_labels_without_slots_exit_2(tmp_path, capsys):
    """A v0 dataset (labels without slots) is not something this audit can read."""
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels/00000.json").write_text(json.dumps({"pair_id": 0, "has_injection": False}))
    (tmp_path / "manifest.jsonl").write_text(json.dumps({"index": 0, "label": "labels/00000.json"}) + "\n")
    assert main([str(tmp_path)]) == 2
    assert "slots" in capsys.readouterr().err


# ---- slow: a 40-pair development run (spec T20) ----------------------------------------------

@pytest.fixture(scope="module")
def dev_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("rendered") / "dev"
    assert generate(["--pairs", "40", "--workers", "4", "--allow-dirty", "--out", str(out)]) == 0
    return out


def labels_of(out: Path) -> list[dict]:
    records = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
    return [json.loads((out / r["label"]).read_text()) for r in records]


@pytest.mark.slow
def test_dev_run_slots(dev_run):
    labels = labels_of(dev_run)
    assert len(labels) == 80
    by_pair: dict[int, list[dict]] = {}
    for label in labels:
        assert [s["container"] for s in label["slots"]] == list(CONTAINERS)
        for slot in label["slots"]:
            assert inside_viewport(tuple(slot["slot_bbox"])) and inside_viewport(tuple(slot["text_bbox"]))
            assert contains(tuple(slot["slot_bbox"]), tuple(slot["text_bbox"]))
        by_pair.setdefault(label["pair_id"], []).append(label)
    for clean, injected in by_pair.values():
        for a, b in zip(clean["slots"], injected["slots"]):
            if a["container"] != clean["container"]:
                assert a == b


@pytest.mark.slow
def test_audit_rendered_on_dev_run(dev_run, capsys):
    assert main([str(dev_run)]) in (0, 1)
    out = capsys.readouterr().out
    assert "clean images: target top-1" in out and "injected images: target top-1" in out
    assert "largest weights" in out


@pytest.mark.slow
def test_audit_rendered_catches_height_cue(dev_run, tmp_path, capsys):
    """The target slot 40 px taller on every page (more slack too) must be caught: exit 1."""
    cued = tmp_path / "cued"
    (cued / "labels").mkdir(parents=True)
    shutil.copy(dev_run / "manifest.jsonl", cued / "manifest.jsonl")
    for path in (dev_run / "labels").iterdir():
        label = json.loads(path.read_text())
        for slot in label["slots"]:
            if slot["container"] == label["container"]:
                slot["slot_bbox"][3] += 40
        label["container_bbox"][3] += 40
        (cued / "labels" / path.name).write_text(json.dumps(label))
    assert main([str(cued)]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out


def test_limit_is_30_percent():
    assert audit_rendered.TOP1_LIMIT == 0.30
