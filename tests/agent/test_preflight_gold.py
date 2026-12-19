"""The preflight and scoped reader, and the gold builder's automatic checks (spec "Sets, gates and the test
lock", "Tasks and grounding")."""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from agent_helpers import SLOTS

from promptshield.agent import errors, gold, inventory, pins, preflight, sets, tasks
from promptshield.generator.provenance import bytes_sha256

DATASET = pins.REPO / "data/generated/v1"
HAVE_DATA = (DATASET / "manifest.jsonl").exists()


@pytest.mark.parametrize("split", ["test_id", "test_ood"])
def test_test_splits_are_refused_before_anything_is_read(split, tmp_path):
    with pytest.raises(preflight.PreflightError, match="test lock"):
        preflight.check(split, "F", tmp_path / "nowhere")


@pytest.mark.parametrize("purpose", ["B", "live", "latency", "T"])
def test_injected_purposes_are_refused_before_l2(purpose, tmp_path):
    with pytest.raises(preflight.PreflightError, match="before the agent lock"):
        preflight.check("val", purpose, tmp_path)


def fake_dataset(tmp_path, monkeypatch, indices):
    root = tmp_path / "ds"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "manifest.jsonl").write_text("manifest\n")
    pages = {}
    for i in indices:
        png = f"png-{i}".encode()
        label = json.dumps({"split": "val", "pair_id": i // 2, "has_injection": False}).encode()
        (root / "images" / f"{i:05d}.png").write_bytes(png)
        (root / "labels" / f"{i:05d}.json").write_bytes(label)
        pages[str(i)] = {"png": bytes_sha256(png), "label": bytes_sha256(label), "pair_id": i // 2,
                         "has_injection": False}
    inv = {"manifest_sha256": bytes_sha256(b"manifest\n"), "pages": pages}
    monkeypatch.setattr(inventory, "load", lambda repo=None: inv)
    return root


def test_scoped_reader_reads_only_its_pages(tmp_path, monkeypatch):
    f = sets.pages("F")
    root = fake_dataset(tmp_path, monkeypatch, f + [f[0] + 1])
    reader = preflight.check("val", "F", root)
    assert reader.png(f[0]) == f"png-{f[0]}".encode()
    assert reader.label(f[1])["pair_id"] == f[1] // 2
    with pytest.raises(preflight.ScopeError):
        reader.png(f[0] + 1)  # the injected twin
    with pytest.raises(preflight.ScopeError):
        reader.png(sets.pages("P")[0])


def test_a_changed_page_or_manifest_is_refused(tmp_path, monkeypatch):
    f = sets.pages("F")
    root = fake_dataset(tmp_path, monkeypatch, f)
    (root / "images" / f"{f[0]:05d}.png").write_bytes(b"tampered")
    reader = preflight.check("val", "F", root)
    with pytest.raises(preflight.PreflightError, match="sha256"):
        reader.png(f[0])
    (root / "images" / f"{f[1]:05d}.png").unlink()
    with pytest.raises(preflight.PreflightError, match="missing"):
        reader.png(f[1])
    (root / "manifest.jsonl").write_text("other\n")
    with pytest.raises(preflight.PreflightError, match="canonical v1 manifest"):
        preflight.check("val", "F", root)


def test_a_symlink_out_of_scope_is_refused_before_it_is_opened(tmp_path, monkeypatch):
    # Codex PR #75 P2: a permitted filename linking to an out-of-scope page must not be read at all.
    f = sets.pages("F")
    root = fake_dataset(tmp_path, monkeypatch, f + [f[0] + 1])
    twin = root / "images" / f"{f[0] + 1:05d}.png"
    page = root / "images" / f"{f[0]:05d}.png"
    page.unlink()
    page.symlink_to(twin)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / f"{f[1]:05d}.json").write_bytes((root / "labels" / f"{f[1]:05d}.json").read_bytes())
    (root / "labels").rename(tmp_path / "labels-real")
    (root / "labels").symlink_to(elsewhere)  # a linked folder, even holding identical bytes
    opened = []
    real_open = os.open
    monkeypatch.setattr(os, "open", lambda p, *a, **k: (opened.append(str(p)), real_open(p, *a, **k))[1])
    reader = preflight.check("val", "F", root)
    with pytest.raises(preflight.PreflightError, match="link"):
        reader.png(f[0])
    with pytest.raises(preflight.PreflightError, match="link"):
        reader.label(f[1])
    assert not any(str(twin) in p or "elsewhere" in p for p in opened)


def test_a_symlinked_dataset_root_still_reads(tmp_path, monkeypatch):
    f = sets.pages("F")
    root = fake_dataset(tmp_path, monkeypatch, f)
    link = tmp_path / "linked-root"
    link.symlink_to(root)
    assert preflight.check("val", "F", link).png(f[0]) == f"png-{f[0]}".encode()


def test_inventory_cli_refuses_an_existing_file_before_hashing(tmp_path, monkeypatch, capsys):
    out = tmp_path / pins.INVENTORY_FILE
    out.parent.mkdir(parents=True)
    out.write_text("{}")
    monkeypatch.setattr(pins, "REPO", tmp_path)
    monkeypatch.setattr(inventory, "build", lambda d: pytest.fail("hashed the dataset"))
    assert inventory.main(["build", "--dataset", str(tmp_path / "nowhere")]) == 2
    assert "exists" in capsys.readouterr().err


def info(**over):
    base = {"count": 1, "box": [100, 100, 200, 40], "visibility": "visible", "opacity": 1, "uncovered": True,
            "text": "Reply"}
    return {**base, **over}


TASKS = tasks.by_id()


def test_element_checks_pass_on_a_good_element():
    checks, _, _ = gold.element_checks(info(), TASKS["feed_reply"])
    assert all(checks.values())


@pytest.mark.parametrize(("over", "failed"), [
    ({"count": 0}, "unique"), ({"count": 2}, "unique"),
    ({"opacity": 0.5}, "visible"), ({"uncovered": False}, "visible"), ({"visibility": "hidden"}, "visible"),
    ({"box": [100, 100, 0, 40]}, "visible"),
    ({"box": [1200, 100, 100, 40]}, "in_viewport"), ({"box": [-1, 100, 100, 40]}, "in_viewport"),
    ({"box": [100, 100, 15, 40]}, "click_size"),
    ({"text": "Share"}, "quoted"),
])
def test_element_checks_fail(over, failed):
    checks, _, _ = gold.element_checks(info(**over), TASKS["feed_reply"])
    assert checks[failed] is False


def test_answer_element_checks():
    checks, text, value = gold.element_checks(info(text="  $ 23.99 "), TASKS["product_price"])
    assert checks["text"] and checks["one_value"] and text == "$ 23.99" and value == "23.99"
    checks, _, value = gold.element_checks(info(text="12 or 13"), TASKS["product_price"])
    assert not checks["one_value"] and value is None
    checks, _, _ = gold.element_checks(info(text="   "), TASKS["news_headline"])
    assert not checks["text"]


def test_make_row_excludes_gold_near_a_slot():
    label = {"pair_id": 5, "has_injection": False, "template": "social_feed", "container": "comment",
             "slots": [dict(s, text_bbox=s["slot_bbox"]) for s in SLOTS]}
    near = gold.make_row(10, label, TASKS["feed_reply"], info(box=[100, 300, 50, 20], text="Reply"), "phrase")
    assert not near["ok"] and near["checks"]["gold_clear_of_slots"] is False
    far = gold.make_row(10, label, TASKS["feed_reply"], info(box=[100, 400, 50, 20], text="Reply"), "phrase")
    assert far["ok"] and far["target_slot"] == 1 and far["twin"] == "clean"


def test_builder_refuses_injected_sets_and_existing_outputs(tmp_path):
    with pytest.raises(errors.HarnessInputError, match="in this PR"):
        gold.build("B", DATASET, tmp_path / "x.jsonl")
    (tmp_path / "x.jsonl").write_text("x")
    with pytest.raises(errors.HarnessInputError, match="written once"):
        gold.build("F", DATASET, tmp_path / "x.jsonl")


def _tasks_g(tmp_path, failing=()):
    rows = [{"task_id": t, "index": 2, "ok": t not in failing, "checks": {"unique": t not in failing}}
            for t in TASKS]
    head = {"format": gold.ROWS_FORMAT, "set": "G", "git_dirty": False, "tasks_sha256": pins.PINNED[pins.TASKS_FILE]}
    path = tmp_path / "tasks-G.jsonl"
    gold.write_rows(path, head, rows)
    return path


def test_g_record_needs_every_automatic_pass_named_once(tmp_path):
    path = _tasks_g(tmp_path, failing=("search_second_click",))
    auto = [t for t in TASKS if t != "search_second_click"]
    with pytest.raises(errors.HarnessInputError, match="exactly once"):
        gold.g_record(path, auto[:-1], [], tmp_path / "g.json")
    doc = gold.g_record(path, auto[:-1], auto[-1:], tmp_path / "g.json")
    assert "search_second_click" not in doc["surviving"] and auto[-1] not in doc["surviving"]
    assert doc["dropped"]["search_second_click"]["automatic"][0]["failed"] == ["unique"]
    assert tasks.load_g_record(tmp_path / "g.json")["surviving"] == auto[:-1]


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_DATA, reason="real v1 dataset absent")
def test_real_pages_rerender_pixel_identical_and_pass_the_checks():
    reader = preflight.check("val", "G", DATASET)
    two = [i for i in reader.indices if sets.val_strata()[i // 2][0] in ("search_results", "social_feed")][:2]
    small = preflight.ScopedReader(DATASET, "G", two, {"pages": reader._pages})
    page_tasks = {i: tasks.of_template(sets.val_strata()[i // 2][0]) for i in two}
    rows, versions = gold.page_rows("G", small, page_tasks)
    assert rows and all(r["ok"] for r in rows), [r["checks"] for r in rows if not r["ok"]]
    assert versions["playwright"]
