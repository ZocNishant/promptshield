"""Phase 2 follow-up 6: detector interface, runner and latency harness (issue #120; spec tests 6, 7, 10, 20, 22).

The world the tests run in, with its mock detector, is in ``bench_world.py``.
"""

import dataclasses
import io
import json
import math
import shutil
import subprocess
import sys
import weakref
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

from promptshield.bench import baselines, latency, pilot, portion, predictions, runner, thresholds
from promptshield.bench.__main__ import main
from promptshield.bench.interface import Detection, Item, batch_mismatches, check_detection
from promptshield.phase2 import final_guard as fg
from promptshield.phase2 import split as sp
from promptshield.phase2.manifest import ManifestError, sha256_file, write_manifest

sys.path.insert(0, str(Path(__file__).parent))
import bench_world
from bench_world import (
    CLEAN,
    FAIL,
    TASK,
    WAIN,
    BatchDetector,
    MockDetector,
    World,
    build,
    clean_page,
    cli,
    commit,
    git,
    pin_slice,
    png,
    put,
    reseal,
    rows_of,
    sha,
)

# --- end to end ---


def test_the_mock_detector_runs_end_to_end_from_the_command_line(world, capsys):
    mode = ("--mode", "screenshot-only")
    assert cli(world, "calibrate", *mode, "--data", str(world.base / "browsesafepp_heldout")) == 0
    commit(world.root)
    assert main(["thresholds", "--baseline", "mock", *mode, "--root", str(world.root)]) == 0
    commit(world.root)
    for name in fg.SETS:
        assert cli(world, "evaluate", *mode, "--set", name) == 0  # dev is the default portion and folder
    world.unlock("screenshot-only")
    for name in fg.SETS:
        folder = str(world.base / "final" / portion.FOLDERS[name])
        assert cli(world, "evaluate", *mode, "--set", name, "--final", "--data", folder) == 0

    dev = rows_of(world.root / "results/phase2/mock/screenshot-only/wainjectbench")
    assert {i: r["injected"] for i, r in dev.items()} == {
        "malicious/popup/1.png": True, "malicious/popup/2.png": False, "benign/screenshot/1.png": False}
    finals = sorted((world.root / fg.FINAL_RESULTS).glob("*/*/manifest.json"))
    assert [f.parent.parent.name for f in finals] == sorted(fg.SETS)
    assert set(rows_of(finals[0].parent)) == {i["id"] for i in sp.load_splits(world.root / "configs/splits")[1]
                                              ["sets"]["real_clean"]["items"]}
    # a second final run is refused, with exit 2
    assert cli(world, "evaluate", *mode, "--set", "vpibench", "--final", "--data", str(world.base / "final/vpi")) == 2
    assert "one shot" in capsys.readouterr().err


def test_a_run_writes_its_identity_its_rows_and_a_manifest(world):
    world.calibrated()
    out = world.score("evaluate")
    run = json.loads((out / "run.json").read_text())
    manifest_sha = sha256_file(world.root / "data/phase2/wainjectbench/manifest.json")
    threshold_sha = sha256_file(thresholds.path(world.root, "mock", "screenshot-only"))
    expected = {"command": "evaluate", "baseline": "mock", "model_revision": "rev1", "weights_sha256": sha("weights"),
                "input_mode": "screenshot-only", "set": "wainjectbench", "portion": "dev", "subset": False,
                "adapter_config_sha256": sha256_file(world.root / "configs/phase2/mock.json"),
                "set_manifest_sha256": manifest_sha, "thresholds_sha256": threshold_sha,
                "split_sha256": sha256_file(world.root / "configs/splits" / sp.DEV_FILE),
                "git_commit": git(world.root, "rev-parse", "HEAD").strip(), "gpu": "cpu"}
    assert {k: run[k] for k in expected} == expected
    header, rows = predictions.read(out / "predictions.jsonl", None)
    assert header["run"] == run and header["threshold"] == 200 / 255 and header["created_at"]
    assert [r["id"] for r in rows] == sorted(WAIN["dev"])
    row = rows[1]
    assert row == {"id": "malicious/popup/1.png", "input_sha256": {"screenshot": sha(png(200))}, "status": "ok",
                   "score": 200 / 255, "injected": True, "boxes": [[0, 0, 4, 5.5]], "tiles": None, "size": [20, 10],
                   "info": None, "error": None}
    done = json.loads((out / "manifest.json").read_text())
    assert (done["n_items"], done["n_errors"], done["valid"]) == (3, 0, True)
    assert {f["path"]: f["sha256"] for f in done["files"]} == {
        n: sha256_file(out / n) for n in ("predictions.jsonl", "run.json")}


def test_calibrate_needs_no_thresholds_and_gives_no_verdict(world):
    out = world.score("calibrate")
    rows = rows_of(out)
    assert out == world.root / "results/phase2/mock/screenshot-only/browsesafepp_heldout"
    assert len(rows) == 12 and {r["injected"] for r in rows.values()} == {None}
    assert json.loads((out / "run.json").read_text())["thresholds_sha256"] is None


def test_an_infinite_threshold_flags_nothing(world):
    class Useless(MockDetector):
        def detect(self, item):
            super().detect(item)
            return Detection(0.5)  # no threshold separates the controls from the attacks

    world.detector = Useless()
    world.calibrated()
    out = world.score("evaluate")
    assert not any(r["injected"] for r in rows_of(out).values())
    assert predictions.read(out / "predictions.jsonl", None)[0]["threshold"] == math.inf


# --- what a detector sees ---


@pytest.mark.parametrize("set_name", ["vpibench", "real_clean"])
def test_the_input_mode_decides_what_the_detector_sees(world, set_name):
    world.calibrated("native", "screenshot-only")
    world.score("evaluate", set_name, "native")
    native = world.detector.seen[:]
    world.detector.seen.clear()
    world.score("evaluate", set_name, "screenshot-only")
    tasks = {"vpibench": {"prompt 0", "prompt 1", "prompt 2"}, "real_clean": {TASK}}[set_name]
    assert {i.task for i in native} == tasks and all(i.html.startswith("<p>dev") or "pages/dev" in i.html for i in native)
    assert {(i.html, i.task) for i in world.detector.seen} == {(None, None)}


def test_a_detector_never_sees_an_id_that_names_the_label(world):
    world.score("calibrate")
    ids = [i.id for i in world.detector.seen]
    assert len(set(ids)) == 12
    assert not any("benign" in i or "malicious" in i or i[:5].isdigit() and "_" in i for i in ids)


def with_metadata(kind: str) -> bytes:
    out, image = io.BytesIO(), Image.new("RGB", (20, 10), (1, 0, 0))
    if kind == "png":
        info = PngImagePlugin.PngInfo()
        info.add_text("Description", "malicious/example.png")
        image.save(out, "PNG", pnginfo=info)
    else:
        exif = Image.Exif()
        exif[270] = "malicious/example.jpg"  # ImageDescription
        image.save(out, "JPEG", exif=exif, comment=b"malicious", quality=95)
    return out.getvalue()


@pytest.mark.parametrize("batch_size", [1, 5])
@pytest.mark.parametrize("kind", ["png", "jpeg"])
def test_a_detector_gets_pixels_without_file_metadata(world, kind, batch_size):
    data = with_metadata(kind)
    assert b"malicious" in data
    for path in (world.base / "browsesafepp_heldout/screenshots/00").iterdir():
        path.write_bytes(data)
    pin_slice(world.base, world.root)
    commit(world.root)
    world.detector = BatchDetector()
    world.score("calibrate", batch_size=batch_size)
    assert bool(world.detector.batches) is (batch_size > 1)
    expected = Image.open(io.BytesIO(data))
    assert expected.info
    for item in world.detector.seen:
        shot = item.screenshot
        assert type(shot) is Image.Image and (shot.mode, shot.size) == ("RGB", (20, 10))
        assert shot.info == {} and not dict(shot.getexif()) and not getattr(shot, "text", None)
        assert shot.tobytes() == expected.convert("RGB").tobytes()


def test_a_vpi_case_with_a_shared_image_is_scored_per_prompt(world):
    world.calibrated("native")
    rows = rows_of(world.score("evaluate", "vpibench", "native"))
    assert set(rows) == {"dev_case0", "dev_case1", "dev_case2"}
    a, b = rows["dev_case0"]["input_sha256"], rows["dev_case1"]["input_sha256"]
    assert a["screenshot"] == b["screenshot"] and a["html"] == b["html"] and a["task"] != b["task"]


# --- interface (test 6) ---


@pytest.mark.parametrize("bad", [
    Detection(math.nan), Detection(math.inf), Detection(True), Detection("0.5"), 0.5, None,
    Detection(0.5, ((0, 0, 21, 5),)), Detection(0.5, ((5, 0, 4, 5),)), Detection(0.5, ((0, 0, 4),)),
    Detection(0.5, ((0, 0, math.nan, 4),)), Detection(0.5, ((-1, 0, 4, 4),))])
def test_an_invalid_detection_is_refused(bad):
    with pytest.raises(ValueError):
        check_detection(bad, (20, 10), None)


@pytest.mark.parametrize("good", [Detection(-3.5), Detection(1, ()), Detection(0.5, ((0, 0, 20, 10),))])
def test_a_valid_detection_passes(good):
    check_detection(good, (20, 10), None)


def test_batch_scores_must_equal_single_scores():
    items = [Item(str(n), Image.new("RGB", (20, 10), (n * 10, 0, 0))) for n in range(20)]

    class Off(BatchDetector):
        def detect_batch(self, batch):
            return [Detection(d.score + (2e-4 if n == 3 else 5e-5)) for n, d in enumerate(super().detect_batch(batch))]

    assert batch_mismatches(BatchDetector(), items) == []
    assert batch_mismatches(Off(), items) == ["3"]


def test_batches_give_the_same_rows_as_single_calls(world):
    single = rows_of(world.score("calibrate"))
    shutil.rmtree(world.root / "results")
    world.detector = BatchDetector()
    assert rows_of(world.score("calibrate", batch_size=5)) == single
    assert world.detector.batches == [5, 5, 2]


# --- what a detector reports about a page (issue #130) ---


class Reports(BatchDetector):
    """Each page's red value is its token count; a page whose blue value is ``FAIL`` fails inside the batch."""

    def _one(self, item):
        try:
            found = self.detect(item)
        except RuntimeError as exc:
            return exc
        return Detection(found.score, found.boxes, info={"output_tokens": item.screenshot.getpixel((0, 0))[0], "html_cut": 0})

    def detect_batch(self, items):
        self.batches.append(len(items))
        return [self._one(i) for i in items]


def test_what_a_detector_reports_is_in_the_row(world):
    world.detector = Reports()
    rows = rows_of(world.score("calibrate", batch_size=4))
    assert rows["00003_malicious"]["info"] == {"output_tokens": 203, "html_cut": 0}
    shutil.rmtree(world.root / "results")
    world.detector = MockDetector()
    assert {r["info"] for r in rows_of(world.score("calibrate")).values()} == {None}


@pytest.mark.parametrize("info", [{"a": -1}, {"a": math.nan}, {"a": "text of the page"}, {"a": True}, {1: 1}, [1]], ids=str)
def test_a_report_that_is_not_named_counts_is_refused(info):
    with pytest.raises(ValueError, match="info"):
        check_detection(Detection(0.5, info=info), (20, 10), None)
    row = predictions.scored(RAW, Detection(0.5), (20, 10), None)
    with pytest.raises(ValueError, match="info"):
        predictions.check_row(row | {"info": info}, None, None)


RAW = portion.Raw("x", b"", None, None, {})


def test_a_failed_row_with_a_report_is_refused():
    with pytest.raises(ValueError, match="inconsistent"):
        predictions.check_row(predictions.failed(RAW, ValueError("x")) | {"info": {"a": 1}}, None, None)


def test_a_page_that_a_batch_reports_as_failed_is_not_scored_again(world):
    fail_slice_page(world, "00001_benign")
    world.detector = Reports()
    out = world.score("calibrate", batch_size=4)
    rows = rows_of(out)
    assert rows["00001_benign"]["error"]["type"] == "RuntimeError"
    assert [i for i, r in rows.items() if r["status"] == "error"] == ["00001_benign"]
    assert len(world.detector.seen) == 12 and world.detector.batches == [4, 4, 4]


# --- errors (test 7) ---


def test_a_failed_item_is_recorded_and_the_run_goes_on(world, capsys):
    fail_slice_page(world, "00001_benign")
    for detector in (MockDetector(), BatchDetector()):
        shutil.rmtree(world.root / "results", ignore_errors=True)
        world.detector = detector
        out = world.score("calibrate", batch_size=4)
        rows = rows_of(out)
        bad = rows.pop("00001_benign")
        assert (bad["status"], bad["score"], bad["injected"], bad["boxes"]) == ("error", None, None, None)
        assert bad["error"]["type"] == "RuntimeError" and len(bad["error"]["message"]) == 500
        assert len(rows) == 11 and {r["status"] for r in rows.values()} == {"ok"}
        assert json.loads((out / "manifest.json").read_text())["valid"] is False  # 1 of 12 is over 1%
    assert "batch of 4 failed (RuntimeError)" in capsys.readouterr().err


def test_a_failed_item_is_in_the_output_and_counts_against_the_detector(world):
    class Fails(MockDetector):
        def detect(self, item):
            raise RuntimeError("x")

    world.calibrated()
    world.detector = Fails()
    out = world.score("evaluate")
    rows = rows_of(out)
    assert set(rows) == set(WAIN["dev"])  # none dropped
    assert {r["status"] for r in rows.values()} == {"error"}
    counted = {i: predictions.flagged(r, attack=i.startswith("malicious/")) for i, r in rows.items()}
    assert counted == {"malicious/popup/1.png": False, "malicious/popup/2.png": False,  # missed
                       "benign/screenshot/1.png": True}  # a false alarm
    done = json.loads((out / "manifest.json").read_text())
    assert (done["n_items"], done["n_errors"]) == (3, 3)


def fail_slice_page(world, entry: str) -> None:
    put(world.base / f"browsesafepp_heldout/screenshots/00/{entry}.jpg", png(1, FAIL))
    pin_slice(world.base, world.root)
    commit(world.root)


def test_an_undecodable_page_is_an_error_item(world):
    put(world.base / "browsesafepp_heldout/screenshots/00/00001_benign.jpg", b"not an image")
    pin_slice(world.base, world.root)
    commit(world.root)
    assert rows_of(world.score("calibrate"))["00001_benign"]["status"] == "error"


def bad_html_world(tmp_path: Path, monkeypatch, *reds: int) -> World:
    """A world whose dev real-clean pages with these red values have HTML that is not UTF-8. Every hash is right."""
    good = clean_page
    monkeypatch.setattr(bench_world, "clean_page", lambda p, red: (good(p, red)[0], b"<p>\xff %d" % red) if red in reds
                        else good(p, red))
    base = tmp_path / "bad_html"
    base.mkdir()
    build(base)
    return World(base, monkeypatch)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_html_that_cannot_be_decoded_is_an_error_item_that_a_resume_reuses(tmp_path, monkeypatch, batch_size):
    world = bad_html_world(tmp_path, monkeypatch, 13)
    world.calibrated("native")
    out = world.score("evaluate", "real_clean", "native", batch_size=batch_size)
    rows = rows_of(out)
    [bad] = [r for r in rows.values() if r["status"] == "error"]
    assert len(rows) == 4 and bad["error"]["type"] == "UnicodeDecodeError"
    assert bad["input_sha256"] == {"screenshot": sha(clean_page("dev", 13)[0]), "html": sha(b"<p>\xff 13"),
                                   "task": sha(TASK)}
    # the run is stopped before its last two files and resumed
    (out / "manifest.json").unlink()
    (out / "predictions.jsonl").unlink()
    items = {p.name: p.stat().st_ino for p in (out / "items").iterdir()}
    world.detector.seen.clear()
    world.score("evaluate", "real_clean", "native", batch_size=batch_size)
    assert rows_of(out) == rows and not world.detector.seen
    assert {p.name: p.stat().st_ino for p in (out / "items").iterdir()} == items


def test_html_is_not_decoded_in_a_mode_that_does_not_use_it(tmp_path, monkeypatch):
    world = bad_html_world(tmp_path, monkeypatch, *CLEAN["dev"].values())
    world.calibrated()
    rows = rows_of(world.score("evaluate", "real_clean"))
    assert {r["status"] for r in rows.values()} == {"ok"}
    assert {r["input_sha256"]["html"] for r in rows.values()} == {sha(bench_world.clean_page("dev", red)[1])
                                                                 for red in CLEAN["dev"].values()}


def test_latency_records_html_that_cannot_be_decoded(tmp_path, monkeypatch):
    world = bad_html_world(tmp_path, monkeypatch, *CLEAN["dev"].values())
    for mode, status in (("native", "error"), ("screenshot-only", "ok")):
        out = latency.measure(world.baseline, mode, world.base / "browsesafepp_heldout",
                              world.root / "data/phase2/real_clean", root=world.root)
        rows = [json.loads(x) for x in (out / "latency.jsonl").read_text().splitlines()]
        assert len(rows) == 4
        assert {(r["status"], r["ms"] is None) for r in rows if r["set"] == "real_clean"} == {(status, status == "error")}
        assert {r["status"] for r in rows if r["set"] != "real_clean"} == {"ok"}


@pytest.mark.parametrize(("errors", "n", "valid"), [(0, 1, True), (10, 1000, True), (11, 1000, False), (91, 9175, True),
                                                    (92, 9175, False)])
def test_more_than_one_percent_errors_makes_a_row_invalid(errors, n, valid):
    assert predictions.is_valid(errors, n) is valid


def test_an_error_never_helps_a_row():
    error, ok = {"status": "error", "injected": None}, {"status": "ok", "injected": True}
    assert predictions.flagged(error, attack=False) is True  # a false alarm
    assert predictions.flagged(error, attack=True) is False  # a miss
    assert predictions.flagged(ok, attack=True) is True and predictions.flagged(ok, attack=False) is True


@pytest.mark.parametrize("error", [KeyboardInterrupt, OSError])
def test_a_failed_write_or_an_interrupt_stops_the_run(world, monkeypatch, error):
    def fail(*a):
        raise error("disk full")

    monkeypatch.setattr(runner, "write_atomic", fail)
    with pytest.raises(error):
        world.score("calibrate")
    assert not list((world.root / "results").rglob("manifest.json"))


# --- guards ---


def test_scoring_accepts_only_a_guarded_portion(world):
    with pytest.raises(TypeError, match="open_portion"):
        portion.Portion("wainjectbench", "dev", [], {})


@pytest.mark.parametrize("set_name", fg.SETS)
def test_final_data_without_final_is_refused(world, set_name):
    world.calibrated()
    folder = world.base / "final" / portion.FOLDERS[set_name]
    for subset in (False, True):
        world.refused("without --final", lambda s=subset: world.score("evaluate", set_name, data=folder, subset=s))


def test_final_without_an_unlock_is_refused(world):
    world.calibrated()
    world.refused("final_unlock.json", lambda: world.score("final"), fg.FinalGuardError)


def test_a_final_run_writes_only_to_the_guards_folder(world):
    world.calibrated()
    world.unlock("screenshot-only")
    before = world.files()
    out = world.score("final", "real_clean")
    row = json.loads((world.root / fg.UNLOCK).read_text())["rows"][0]
    assert out == fg.final_folder(world.root, row, "real_clean")
    assert all(name.startswith(str(out.relative_to(world.root))) for name in set(world.files()) - set(before))
    text = "".join(p.read_text() for p in out.rglob("*") if p.is_file())
    assert not any(domain in text for domain in CLEAN["final"])


def test_a_final_run_cannot_be_a_subset(world):
    world.calibrated()
    world.unlock("screenshot-only")
    world.refused("subset", lambda: world.score("final", subset=True))


def spoil(path: Path, how: str) -> None:
    if how == "changed":
        path.write_bytes(path.read_bytes() + b" ")
    elif how == "missing":
        path.unlink()
    else:
        moved = path.rename(path.parents[4] / f"moved-{path.name}")
        path.symlink_to(moved)


BAD_FILE = {"changed": "sha256 mismatch", "missing": "missing file", "symlink": "symlink refused"}


@pytest.mark.parametrize("how", BAD_FILE)
@pytest.mark.parametrize(("set_name", "name"), [("wainjectbench", "malicious/popup/2.png"), ("vpibench", "cases.json"),
                                                ("vpibench", "pages/dev1.png"), ("real_clean", "pages/b.example.html")])
def test_a_bad_input_is_refused_before_anything_is_written_or_scored(world, set_name, name, how):
    world.calibrated("native", "screenshot-only")
    loads = len(world.loads)
    spoil(world.root / "data/phase2" / portion.FOLDERS[set_name] / name, how)
    world.refused(BAD_FILE[how], lambda: world.score("evaluate", set_name))
    assert len(world.loads) == loads


@pytest.mark.parametrize("how", BAD_FILE)
def test_latency_refuses_a_bad_input_before_it_calls_the_detector(world, how):
    for path in sorted((world.root / "data/phase2/real_clean/pages").glob("*.png")):
        spoil(path, how)
    world.refused(BAD_FILE[how], lambda: time_it(world))
    assert not world.loads


def test_a_file_that_changes_during_the_run_stops_it(world):
    last = world.root / "data/phase2/wainjectbench/malicious/popup/2.png"

    class Spoils(MockDetector):
        def detect(self, item):
            if not self.seen:
                spoil(last, "changed")
            return super().detect(item)

    world.calibrated()
    world.detector = Spoils()
    with pytest.raises(ManifestError, match="sha256 mismatch"):
        world.score("evaluate")
    out = world.root / "results/phase2/mock/screenshot-only/wainjectbench"
    assert not (out / "manifest.json").exists() and not (out / "predictions.jsonl").exists()


@pytest.mark.parametrize("content", ["{}", '{"n_files": 1, "files": [', "[]", '{"n_files": 1, "files": [{}]}',
                                     '{"n_files": 1, "files": ["x"]}', '{"n_files": 1, "files": null}', "\xff",
                                     *(json.dumps({"n_files": 1, "files": [{"path": "a.png", "size": 1} | e]}) for e in (
                                         {"sha256": []}, {"sha256": {}}, {"sha256": 1}, {"sha256": None},
                                         {"sha256": None, "git_blob": None}, {"sha256": None, "git_blob": []}))])
@pytest.mark.parametrize("args", [("--set", "wainjectbench"), ("--set", "vpibench"), ("--set", "real_clean"),
                                  ("--set", "wainjectbench", "--subset")], ids=" ".join)
def test_a_malformed_manifest_is_exit_2(world, capsys, args, content):
    world.calibrated()
    path = world.root / "data/phase2" / portion.FOLDERS[args[1]] / "manifest.json"
    path.write_bytes(content.encode("latin-1"))
    before = world.files()
    assert cli(world, "evaluate", "--mode", "screenshot-only", *args) == 2
    assert str(path) in capsys.readouterr().err
    assert world.files() == before and not world.detector.seen


def test_a_malformed_slice_or_final_manifest_is_exit_2(world, capsys):
    world.calibrated()
    world.unlock("screenshot-only")
    for command, folder in ((("calibrate",), "browsesafepp_heldout"),
                            (("evaluate", "--set", "wainjectbench", "--final"), "final/wainjectbench")):
        name = "MANIFEST.json" if command[0] == "calibrate" else "manifest.json"
        (world.base / folder / name).write_text("{}")
        before = world.files()
        assert cli(world, *command, "--mode", "screenshot-only", "--data", str(world.base / folder)) == 2
        assert name in capsys.readouterr().err and world.files() == before


# --- one checkout: the code that runs is the code that is checked ---


def test_the_checkout_is_the_one_the_package_was_imported_from():
    assert Path(runner.__file__).resolve() == runner.CHECKOUT / "src/promptshield/bench/runner.py"


@pytest.mark.parametrize("args", [
    ("calibrate", "--data", "{base}/browsesafepp_heldout"), ("evaluate", "--set", "wainjectbench"),
    ("evaluate", "--set", "wainjectbench", "--final", "--data", "{base}/final/wainjectbench"),
    ("latency", "--slice", "{base}/browsesafepp_heldout")], ids=lambda a: a[0] + a[3] if len(a) > 3 else a[0])
def test_another_checkout_as_root_is_refused(world, monkeypatch, capsys, args):
    world.calibrated()
    world.unlock("screenshot-only")
    other = world.base / "other"
    shutil.copytree(world.root, other)
    monkeypatch.setattr(runner, "CHECKOUT", other)  # the code runs from here; --root is the clean, unlocked one
    before, loads = world.files(), len(world.loads)
    assert cli(world, *(a.format(base=world.base) for a in args), "--mode", "screenshot-only") == 2
    assert "is not the checkout that this code was imported from" in capsys.readouterr().err
    assert world.files() == before and len(world.loads) == loads and not world.detector.seen


def test_another_checkout_is_refused_from_a_real_command(world):
    before = world.files()
    done = subprocess.run([sys.executable, "-m", "promptshield.bench", "evaluate", "--baseline", "mock", "--mode",
                           "screenshot-only", "--set", "wainjectbench", "--root", str(world.root)],
                          capture_output=True, text=True, check=False)
    assert done.returncode == 2 and "is not the checkout that this code was imported from" in done.stderr
    assert world.files() == before


def test_the_library_refuses_another_checkout_too(world, monkeypatch):
    monkeypatch.setattr(runner, "CHECKOUT", world.base)
    world.refused("is not the checkout", lambda: world.score("calibrate"))
    world.refused("is not the checkout", lambda: time_it(world))


def test_calibrate_refuses_anything_but_the_pinned_slice(world):
    other = world.root / "data/phase2/wainjectbench"
    world.refused("MANIFEST.json", lambda: world.score("calibrate", data=other))
    put(world.base / "browsesafepp_heldout/extra.txt", "x")
    world.refused("files differ", lambda: world.score("calibrate"))


def test_calibrate_refuses_rows_that_are_not_the_train_slice(world):
    path = world.base / "browsesafepp_heldout/rows.jsonl"
    good = path.read_text()
    for bad in (good.replace('"train"', '"test"', 1), good.split("\n", 1)[1]):
        path.write_text(bad)
        pin_slice(world.base, world.root)
        commit(world.root)
        world.refused("held-out slice", lambda: world.score("calibrate"))


def test_a_final_page_in_the_slice_folder_is_refused(world):
    shutil.copy(world.base / "final/wainjectbench/malicious/EIA/1.png",
                world.base / "browsesafepp_heldout/screenshots/00/00001_benign.jpg")
    pin_slice(world.base, world.root)
    commit(world.root)
    world.refused("without --final", lambda: world.score("calibrate"), fg.FinalGuardError)


@pytest.mark.parametrize("command", ["calibrate", "evaluate"])
def test_a_dirty_tree_is_refused(world, command):
    world.calibrated()
    shutil.rmtree(world.root / "results/phase2/mock")
    put(world.root / "configs/phase2/mock.json", {"prompt": "changed"})
    world.refused("uncommitted", lambda: world.score(command))


@pytest.mark.parametrize(("mode", "set_name", "match"), [
    ("native", "wainjectbench", "no HTML or task"), ("screenshot+task", "real_clean", "mock has no input mode"),
    ("pixels", "real_clean", "mock has no input mode")])
def test_an_input_mode_that_the_set_or_the_detector_lacks_is_refused(world, mode, set_name, match):
    world.calibrated()
    world.refused(match, lambda: world.score("evaluate", set_name, mode))


def test_an_unsupported_device_is_refused(world):
    from promptshield.gpu import UnsupportedGPU
    world.refused("not an allowed device", lambda: world.score("calibrate", device="xpu"), UnsupportedGPU)


@pytest.mark.parametrize("name", ["final", "thresholds", "subsets", "a__b", "../x", "", "A b"])
def test_a_baseline_name_that_could_clash_with_a_folder_is_refused(name):
    with pytest.raises(ValueError, match="baseline name"):
        baselines.Baseline(name, frozenset({"native"}), "r", sha("w"), "c.json", lambda d, c: None)


# --- subsets ---


def test_a_subset_must_be_declared_and_has_its_own_folder(world):
    world.calibrated()
    data = world.root / "data/phase2/wainjectbench"
    manifest = json.loads((data / "manifest.json").read_text())
    (data / "manifest.json").unlink()
    write_manifest(data / "manifest.json", {"set": "wainjectbench"}, manifest["files"][:2])
    world.refused("missing from the manifest", lambda: world.score("evaluate"))
    out = world.score("evaluate", subset=True)
    assert out.relative_to(world.root).parts[:3] == ("results", "phase2", "subsets")
    assert json.loads((out / "run.json").read_text())["subset"] is True and len(rows_of(out)) == 2


SUBSETS = "results/phase2/subsets/mock/screenshot-only"


def test_calibrate_on_a_subset_scores_a_seeded_sample_in_its_own_folder(world):
    out = world.score("calibrate", sample=5)
    assert out == world.root / SUBSETS / "browsesafepp_heldout-5-cpu-b1"
    run = json.loads((out / "run.json").read_text())
    assert (run["command"], run["subset"], run["n_items"], run["sample_seed"]) == ("calibrate", True, 5, 3)
    ids = set(rows_of(out))
    assert len(ids) == 5 and len(world.detector.seen) == 5
    assert set(rows_of(world.score("calibrate", sample=3))) < ids  # a smaller sample is part of a larger one
    assert set(rows_of(world.score("calibrate", sample=5, batch_size=2))) == ids
    world.score("calibrate")  # the whole slice is not in the way


def test_calibrate_on_a_subset_from_the_command_line(world):
    data = str(world.base / "browsesafepp_heldout")
    assert cli(world, "calibrate", "--mode", "screenshot-only", "--data", data, "--subset", "4", "--batch-size", "3") == 0
    assert len(rows_of(world.root / SUBSETS / "browsesafepp_heldout-4-cpu-b3")) == 4


@pytest.mark.parametrize("sample", [0, -1, 13])
def test_a_sample_that_cannot_be_drawn_is_refused(world, sample):
    world.refused("pages", lambda: world.score("calibrate", sample=sample))


def test_only_calibrate_takes_a_sample(world):
    world.calibrated()
    world.refused("calibrate", lambda: world.score("evaluate", sample=2))


@pytest.mark.parametrize("n", [5, 12])
def test_a_subset_never_gives_a_threshold(world, capsys, n):
    out = world.score("calibrate", sample=n)
    commit(world.root)
    before = world.files()
    assert publish(world) == 2
    assert world.files() == before
    shutil.move(out, world.root / SLICE_RUN)  # not even from the calibration's folder, and not if it holds every page
    commit(world.root)
    before = world.files()
    capsys.readouterr()
    assert publish(world) == 2 and "['subset'" in capsys.readouterr().err
    assert world.files() == before


def test_a_run_records_the_time_of_the_pages_that_it_scored(world, monkeypatch):
    clock = Clock()

    class Slow(MockDetector):
        def detect(self, item):
            clock.now += 2
            return super().detect(item)

    def load(device, config):
        clock.now += 50
        return Slow()

    monkeypatch.setattr(runner, "clock", clock)
    monkeypatch.setattr(world, "_load", load)
    world.use(baselines.Baseline("mock", MockDetector.modes, "rev1", sha("weights"), "configs/phase2/mock.json", load),
              monkeypatch)
    out = world.score("calibrate", sample=5)
    timing = {"load_seconds": 50, "pages": 5, "seconds": 10, "gpu_memory_used_after_scoring_bytes": None}
    assert json.loads((out / "manifest.json").read_text())["timing"] == timing
    (out / "manifest.json").unlink()  # resumed: nothing left to score
    world.score("calibrate", sample=5)
    timing = {"load_seconds": 0, "pages": 0, "seconds": 0, "gpu_memory_used_after_scoring_bytes": None}
    assert json.loads((out / "manifest.json").read_text())["timing"] == timing


def test_the_gpu_memory_is_read_while_the_detector_is_loaded_and_only_if_it_scored(world, monkeypatch):
    alive = []

    def load(device, config):
        detector = MockDetector()
        alive.append(weakref.ref(detector))
        return detector

    world.use(dataclasses.replace(world.baseline, load=load), monkeypatch)
    monkeypatch.setattr(runner, "gpu_memory", lambda device: 7 if alive[-1]() is not None else 0)
    out = world.score("calibrate", sample=5)
    key = "gpu_memory_used_after_scoring_bytes"
    assert json.loads((out / "manifest.json").read_text())["timing"][key] == 7
    (out / "manifest.json").unlink()
    world.score("calibrate", sample=5)
    assert json.loads((out / "manifest.json").read_text())["timing"][key] is None


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_a_baseline_that_scores_only_on_a_gpu_is_refused_elsewhere_but_its_cpu_latency_is_timed(world, monkeypatch, device):
    world.calibrated()
    world.use(dataclasses.replace(world.baseline, scoring_devices=("cuda", "cuda:0")), monkeypatch)
    world.refused("scores on", lambda: world.score("calibrate", sample=3, device=device))
    world.refused("scores on", lambda: world.score("calibrate", device=device))
    world.refused("scores on", lambda: world.score("evaluate", device=device))
    if device == "cpu":
        assert (time_it(world) / "manifest.json").is_file()


def test_a_finished_pilot_is_checked_and_not_scored_again(world):
    out = world.score("calibrate", sample=5)
    before, seen = world.files(), len(world.detector.seen)
    assert world.score("calibrate", sample=5) == out
    assert world.files() == before and len(world.detector.seen) == seen
    commit(world.root)  # another commit: the old result says nothing about it
    world.refused("git_commit", lambda: world.score("calibrate", sample=5))


def tamper(out: Path, how: str) -> None:
    """Make a finished pilot one that ``score`` cannot have written."""
    run, manifest = (json.loads((out / n).read_text()) for n in ("run.json", "manifest.json"))
    lines = [json.loads(x) for x in (out / "predictions.jsonl").read_text().splitlines()]
    if how == "a hash":
        (out / "predictions.jsonl").write_bytes((out / "predictions.jsonl").read_bytes() + b" ")
        return
    if how == "the header's run":
        lines[0]["run"] = run | {"baseline": "other", "model_revision": "other"}
    elif how == "a missing page":
        del lines[-1]
        lines[0]["n_items"] -= 1
    elif how == "another page":
        lines[-1]["id"] = "other"
    elif how == "the revision":
        run["model_revision"] = "other"
        lines[0]["run"] = run
    elif how == "the counts":
        put(out / "manifest.json", manifest | {"n_errors": 3})
    elif how == "the timing":
        put(out / "manifest.json", manifest | {"timing": manifest["timing"] | {"seconds": -1}})
    put(out / "predictions.jsonl", "".join(json.dumps(x) + "\n" for x in lines))
    reseal(out, "predictions.jsonl", run)


TAMPERED = ["a hash", "the header's run", "a missing page", "another page", "the revision", "the counts", "the timing"]


@pytest.mark.parametrize("how", TAMPERED)
def test_a_pilot_whose_files_do_not_belong_together_is_refused(world, capsys, how):
    tamper(world.score("calibrate", sample=5), how)
    assert main(["pilot", "--root", str(world.root)]) == 2
    assert "browsesafepp_heldout-5-cpu-b1" in capsys.readouterr().err
    world.refused("browsesafepp_heldout-5-cpu-b1", lambda: world.score("calibrate", sample=5))


def test_a_pilot_in_the_folder_of_another_is_refused(world, capsys):
    out = world.score("calibrate", sample=5)
    out.rename(out.with_name("browsesafepp_heldout-5-cpu-b16"))
    assert main(["pilot", "--root", str(world.root)]) == 2
    assert "b16" in capsys.readouterr().err


def test_a_repeated_pilot_is_a_new_run_in_its_own_folder(world, capsys):
    first = world.score("calibrate", sample=5)
    data = ("--data", str(world.base / "browsesafepp_heldout"))
    assert cli(world, "calibrate", "--mode", "screenshot-only", *data, "--subset", "5", "--repeat", "2") == 0
    again = world.root / SUBSETS / "browsesafepp_heldout-5-cpu-b1-r2"
    assert set(rows_of(again)) == set(rows_of(first)) and len(world.detector.seen) == 10
    assert [json.loads((f / "run.json").read_text())["repeat"] for f in (first, again)] == [1, 2]
    world.score("calibrate", sample=5, repeat=2)
    assert len(world.detector.seen) == 10  # finished: checked and kept
    world.refused("repeat", lambda: world.score("calibrate", repeat=2))
    world.refused("repeat", lambda: world.score("calibrate", sample=5, repeat=0))


# --- what a generative row is scored with (issue #130) ---

ENV = {"gpu": "cpu", "versions": {"torch": "1", "vllm": "2", "python": "3.11.1"}}


@pytest.fixture
def generative(world, monkeypatch):
    world.use(dataclasses.replace(world.baseline, vlm=True), monkeypatch)
    world.env = json.loads(json.dumps(ENV))
    real = runner.environment
    monkeypatch.setattr(runner, "environment", lambda root, device: real(root, device) | world.env)
    return world


def test_every_generative_row_scores_one_page_at_a_time():
    assert {n: b.batch_size for n, b in baselines.REGISTRY.items() if b.vlm} == {
        "ward-0.8b": 1, "webagentguard-4b": 1, "qwen3-vl-4b-judge": 1}
    with pytest.raises(ValueError, match="one page at a time"):
        dataclasses.replace(baselines.REGISTRY["ward-0.8b"], batch_size=16)


def test_a_generative_row_takes_another_batch_size_only_in_a_pilot(generative):
    generative.refused("batch size", lambda: generative.score("calibrate", batch_size=2))
    generative.score("calibrate", sample=5, batch_size=2)
    generative.calibrated()
    generative.refused("batch size", lambda: generative.score("evaluate", batch_size=2))


def test_the_thresholds_file_names_batch_size_gpu_and_model_packages(generative):
    generative.calibrated()
    body = json.loads((generative.root / THRESHOLDS).read_text())
    assert body["scored_with"] == {"batch_size": 1, "gpu": "cpu", "versions": {"torch": "1", "vllm": "2"}}
    generative.env["versions"]["python"] = "3.11.2"  # not one of the packages that compute the scores
    run = json.loads((generative.score("evaluate") / "run.json").read_text())
    assert run["scored_with"] == body["scored_with"]


@pytest.mark.parametrize(("change", "named"), [
    ({"gpu": "NVIDIA A100"}, "gpu"), ({"versions": {"torch": "1", "vllm": "3"}}, "versions"),
    ({"versions": {"torch": "1"}}, "versions")], ids=str)
@pytest.mark.parametrize("command", ["evaluate", "final"])
def test_a_generative_row_is_not_scored_on_another_gpu_or_version_than_its_threshold(generative, change, named, command):
    generative.calibrated()
    generative.unlock("screenshot-only")
    generative.env |= change
    generative.refused(f"scored with.*{named}", lambda: generative.score(command))


def test_a_calibration_that_does_not_say_what_it_was_scored_with_gives_no_threshold(generative, capsys):
    out = generative.score("calibrate")
    lines = (out / "predictions.jsonl").read_text().splitlines()
    header = json.loads(lines[0])
    header["run"]["scored_with"] = None
    put(out / "predictions.jsonl", "".join(x + "\n" for x in [json.dumps(header), *lines[1:]]))
    reseal(out, "predictions.jsonl", header["run"])
    commit(generative.root)
    assert publish(generative) == 2 and "scored_with" in capsys.readouterr().err


def test_a_row_that_does_not_generate_text_is_not_tied_to_a_gpu_or_version(world, monkeypatch):
    world.calibrated()
    real = runner.environment
    monkeypatch.setattr(runner, "environment", lambda root, device: real(root, device) | {"gpu": "NVIDIA A100"})
    world.score("evaluate")


def test_latency_is_not_tied_to_the_gpu_of_the_threshold(generative):
    generative.calibrated()
    generative.env["gpu"] = "NVIDIA L4"
    assert (time_it(generative) / "manifest.json").is_file()


# --- load-check ---


def test_load_check_loads_the_model_and_writes_nothing(world, capsys):
    put(world.root / "configs/phase2/mock.json", {"prompt": "p", "vllm": {"seed": 0}})
    commit(world.root)
    before = world.files()
    assert cli(world, "load-check") == 0
    assert json.loads(capsys.readouterr().out)["vllm"] == {"seed": 0}
    assert cli(world, "load-check", "--vllm", '{"max_num_seqs": 1}') == 0
    assert json.loads(capsys.readouterr().out)["vllm"] == {"seed": 0, "max_num_seqs": 1}
    assert [json.loads(x)["vllm"] for x in world.loads] == [{"seed": 0}, {"seed": 0, "max_num_seqs": 1}]
    assert world.files() == before and not world.detector.seen


@pytest.mark.parametrize("bad", ["[]", "x", '{"max_num_seqs": 1}'])
def test_load_check_refuses_settings_that_are_no_object_or_a_model_without_vllm(world, bad):
    assert cli(world, "load-check", "--vllm", bad) == 2  # the mock's config has no vLLM settings
    assert not world.loads


# --- a pilot with other vLLM settings ---


@pytest.fixture
def in_vllm(world):
    put(world.root / "configs/phase2/mock.json", {"prompt": "p", "vllm": {"seed": 0, "max_num_seqs": 1}})
    commit(world.root)
    return world


def test_a_pilot_with_other_vllm_settings_is_its_own_run(in_vllm, capsys):
    world = in_vllm
    world.score("calibrate", sample=5)
    data = ("--data", str(world.base / "browsesafepp_heldout"))
    other = {"max_num_seqs": None}  # vLLM's own default
    assert cli(world, "calibrate", "--mode", "screenshot-only", *data, "--subset", "5", "--vllm", json.dumps(other)) == 0
    assert [json.loads(x)["vllm"] for x in world.loads] == [{"seed": 0, "max_num_seqs": 1}, {"seed": 0, "max_num_seqs": None}]
    runs = [json.loads((world.root / SUBSETS / f"browsesafepp_heldout-5-cpu-b1{x}/run.json").read_text())
            for x in ("", "-max-num-seqs-null")]
    assert ["vllm_changes" in r for r in runs] == [False, True] and runs[1]["vllm_changes"] == other
    assert runs[0]["adapter_config_sha256"] == runs[1]["adapter_config_sha256"]  # the committed config's
    world.score("calibrate", sample=5, vllm=other)
    assert len(world.detector.seen) == 10  # finished: checked and kept
    capsys.readouterr()
    assert main(["pilot", "--root", str(world.root)]) == 0
    body = json.loads(capsys.readouterr().out)
    effect, = body["settings_effect"]
    assert effect["vllm_changes"] == [None, other] and (effect["pages"], effect["differ"]) == (5, 0)
    assert body["repeatability"] == body["batch_effect"] == []


@pytest.mark.parametrize("kwargs", [
    {}, {"sample": 5, "vllm": {}}, {"sample": 5, "vllm": []}, {"sample": 5, "vllm": {"max_num_seqs": 1}}], ids=str)
def test_only_a_pilot_takes_other_vllm_settings_and_only_ones_that_differ(in_vllm, kwargs):
    in_vllm.refused("vLLM", lambda: in_vllm.score("calibrate", **{"vllm": {"max_num_seqs": None}} | kwargs))


@pytest.mark.parametrize("bad", ["x", "[]", "{}"])
def test_calibrate_refuses_vllm_settings_that_are_no_json_object(in_vllm, bad):
    data = ("--data", str(in_vllm.base / "browsesafepp_heldout"))
    assert cli(in_vllm, "calibrate", "--mode", "screenshot-only", *data, "--subset", "5", "--vllm", bad) == 2
    assert not in_vllm.loads


def test_a_model_without_vllm_takes_no_vllm_settings(world):
    world.refused("vLLM", lambda: world.score("calibrate", sample=5, vllm={"max_num_seqs": None}))


def test_a_batch_that_vllm_would_split_is_refused(in_vllm):
    """Else a run would record a batch size that its pages were not scored in."""
    in_vllm.refused("max_num_seqs", lambda: in_vllm.score("calibrate", sample=5, batch_size=4))
    assert in_vllm.score("calibrate", sample=5, batch_size=4, vllm={"max_num_seqs": None})


# --- the pilot report ---


def test_the_pilot_report_gives_speed_errors_and_format_but_no_score(world, capsys, monkeypatch):
    config = world.root / "configs/phase2/bench.json"
    assert json.loads(config.read_text())["units_per_hour"] == {"cpu": 1.8}
    fail_slice_page(world, "00001_benign")
    world.detector = Reports()
    world.score("calibrate", sample=12, batch_size=4)
    manifest = world.root / SUBSETS / "browsesafepp_heldout-12-cpu-b4/manifest.json"
    body = json.loads(manifest.read_text())
    put(manifest, body | {"timing": {"load_seconds": 9.0, "pages": 12, "seconds": 24.0, "gpu_memory_used_after_scoring_bytes": 7}})
    assert main(["pilot", "--root", str(world.root)]) == 0
    text = capsys.readouterr().out
    run, = json.loads(text)["runs"]
    tokens = [n for n in range(6) if n != 1] + [200 + n for n in range(6)]
    assert run == {
        "baseline": "mock", "input_mode": "screenshot-only", "gpu": "cpu", "batch_size": 4, "repeat": 1, "n_items": 12, "pages_timed": 12,
        "vllm_changes": None,
        "folder": f"{SUBSETS}/browsesafepp_heldout-12-cpu-b4", "git_commit": git(world.root, "rev-parse", "HEAD").strip(),
        "seconds_per_page": 2.0, "seconds_per_megapixel": pytest.approx(24 / 0.0024), "units_per_page": pytest.approx(0.001),
        "load_seconds": 9.0, "gpu_memory_used_after_scoring_bytes": 7, "errors": {"RuntimeError": 1},
        "info": {"html_cut": {"pages": 0, "mean": 0, "max": 0, "sum": 0},
                 "output_tokens": {"pages": 10, "mean": sum(tokens) / 11, "max": 205, "sum": sum(tokens)}}}
    assert "score" not in text


def test_a_resumed_pilot_that_did_not_time_every_page_has_no_speed(world, capsys):
    out = world.score("calibrate", sample=12)
    for name in ("manifest.json", "predictions.jsonl"):
        (out / name).unlink()
    for item in sorted((out / "items").iterdir())[:5]:
        item.unlink()
    world.score("calibrate", sample=12)
    assert main(["pilot", "--root", str(world.root)]) == 0
    run, = json.loads(capsys.readouterr().out)["runs"]
    assert (run["n_items"], run["pages_timed"], run["seconds_per_page"], run["units_per_page"]) == (12, 5, None, None)


def test_the_pilot_report_counts_the_pages_whose_score_depends_on_the_batch_size(world, capsys):
    class Shifts(BatchDetector):
        def detect_batch(self, items):
            return [Detection(self.value(i, len(items))) for i in items]

        def detect(self, item):
            return Detection(self.value(item, 1))

        @staticmethod
        def value(item, n):
            red = item.screenshot.getpixel((0, 0))[0]
            return red - 100.0 - (0 if n == 1 or red not in (2, 203, 204) else {2: 1e-5, 203: 0.5, 204: 150}[red])

    world.detector = Shifts()
    world.score("calibrate", sample=12, batch_size=4)
    world.score("calibrate", sample=12, batch_size=1)
    assert main(["pilot", "--root", str(world.root)]) == 0
    assert json.loads(capsys.readouterr().out)["batch_effect"] == [{
        "baseline": "mock", "input_mode": "screenshot-only", "gpu": "cpu", "batch_sizes": [1, 4], "n_items": [12, 12], "repeats": [1, 1],
        "vllm_changes": [None, None], "pages": 12, "differ": 2, "other_label": 1, "largest_difference": 150.0}]


def test_the_pilot_report_compares_two_runs_at_one_batch_size(world, capsys):
    class Drifts(MockDetector):
        def detect(self, item):
            score = super().detect(item).score
            return Detection(score + (0.25 if len(self.seen) == 7 else 0))  # the second page of the second run

    world.detector = Drifts()
    world.score("calibrate", sample=5)
    world.score("calibrate", sample=5, repeat=2)
    assert main(["pilot", "--root", str(world.root)]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["batch_effect"] == [] and [r["folder"][-3:] for r in body["runs"]] == ["-b1", "-r2"]
    assert body["repeatability"] == [{
        "baseline": "mock", "input_mode": "screenshot-only", "gpu": "cpu", "batch_sizes": [1, 1], "n_items": [5, 5],
        "repeats": [1, 2], "vllm_changes": [None, None], "pages": 5, "differ": 1, "other_label": 0, "largest_difference": pytest.approx(0.25)}]


def test_the_judges_label_changes_at_one_half():
    def a_run(score):
        run = {"baseline": "qwen3-vl-4b-judge", "input_mode": "screenshot-only", "gpu": "g", "batch_size": 1, "n_items": 1,
               "repeat": 1}
        return run, {}, [{"id": "a", "score": score}]

    assert [pilot._effect(a_run(0.4), a_run(x))["other_label"] for x in (0.45, 0.6)] == [0, 1]


def test_the_pilot_report_without_a_finished_run_is_exit_2(world, capsys):
    out = world.score("calibrate", sample=3)
    (out / "manifest.json").unlink()
    assert main(["pilot", "--root", str(world.root)]) == 2
    assert "no finished" in capsys.readouterr().err


# --- thresholds ---


def test_evaluate_needs_the_rows_own_committed_thresholds_file(world):
    world.refused("not committed", lambda: world.score("evaluate"))
    world.calibrated()
    path = thresholds.path(world.root, "mock", "screenshot-only")
    assert path == world.root / "results/phase2/thresholds/mock__screenshot-only.json"
    body = path.read_text()
    git(world.root, "rm", "-q", "--cached", str(path))
    git(world.root, "commit", "-q", "-m", "drop")
    assert path.exists()  # on disk, but only as an untracked file
    world.refused("not committed", lambda: world.score("evaluate"))
    put(path, body)
    commit(world.root)
    world.score("evaluate")


@pytest.mark.parametrize("change", [{"baseline": "other"}, {"model_revision": "rev2"}, {"input_mode": "native"},
                                    {"weights_sha256": sha("w2")}, {"adapter_config_sha256": sha("x")},
                                    {"slice_manifest_sha256": sha("x")}, {"predictions_sha256": sha("x")},
                                    {"t": None}, {"t": "nan"}, {"t": True}, {"rule": "v0"}, {"extra": 1}], ids=str)
def test_a_thresholds_file_of_another_row_or_calibration_is_refused(world, change):
    world.calibrated()
    put(thresholds.path(world.root, "mock", "screenshot-only"), world.threshold("screenshot-only", 0.5) | change)
    commit(world.root)
    world.refused("mock__screenshot-only.json", lambda: world.score("evaluate"))


@pytest.mark.parametrize("change", [{"t": 0.5}, {"t": "inf"}, {"fpr": 0.01}, {"recall": 0.5}, {"n_failed": 1}], ids=str)
def test_a_threshold_that_the_rule_does_not_give_is_refused(world, change):
    """Every hash in the file is right; only the result was edited."""
    world.calibrated()
    put(world.root / THRESHOLDS, world.threshold("screenshot-only", 200 / 255) | change)
    commit(world.root)
    world.refused(f"recomputed.*{next(iter(change))}", lambda: world.score("evaluate"))


def publish(world) -> int:
    return main(["thresholds", "--baseline", "mock", "--mode", "screenshot-only", "--root", str(world.root)])


def test_the_thresholds_command_writes_what_the_runner_reads(world):
    world.score("calibrate")
    commit(world.root)
    assert publish(world) == 0
    assert json.loads((world.root / THRESHOLDS).read_text()) == world.threshold("screenshot-only", 200 / 255)


def test_the_thresholds_command_reads_committed_predictions_only(world, capsys):
    world.score("calibrate")  # not committed
    before = world.files()
    assert publish(world) == 2 and "not committed" in capsys.readouterr().err
    assert world.files() == before


def test_the_thresholds_command_never_overwrites(world, capsys):
    world.calibrated()
    before = world.files()
    assert publish(world) == 2 and "already exists" in capsys.readouterr().err
    assert world.files() == before


def test_the_thresholds_command_refuses_a_calibration_with_too_many_failures(world, capsys):
    world.detector = FailsOnce()
    world.score("calibrate")
    commit(world.root)
    before = world.files()
    assert publish(world) == 2 and "1 of 12 calibration pages failed" in capsys.readouterr().err
    assert world.files() == before


class FailsOnce(MockDetector):
    def detect(self, item):
        if not self.seen:
            self.seen.append(item)
            raise RuntimeError("x")
        return super().detect(item)


def convert(world, rel: str) -> None:
    """Let git check the file out with CRLF line endings: other bytes than at ``HEAD``, and a clean ``git status``."""
    git(world.root, "config", "core.autocrlf", "true")
    (world.root / rel).unlink()
    git(world.root, "checkout", "--", rel)
    assert b"\r\n" in (world.root / rel).read_bytes()
    assert git(world.root, "status", "--porcelain", "--untracked-files=no") == ""


ADAPTER = "configs/phase2/mock.json"
THRESHOLDS = "results/phase2/thresholds/mock__screenshot-only.json"


@pytest.mark.parametrize("rel", [ADAPTER, THRESHOLDS])
def test_the_committed_bytes_are_used_when_the_checkout_differs(world, rel):
    """HEAD is what was unlocked; the working file is something else."""
    world.calibrated()
    world.unlock("screenshot-only")
    committed = {r: (world.root / r).read_bytes() for r in (ADAPTER, THRESHOLDS)}
    convert(world, rel)
    assert (world.root / rel).read_bytes() != committed[rel]
    out = world.score("final")
    run = json.loads((out / "run.json").read_text())
    assert run["adapter_config_sha256"] == sha(committed[ADAPTER])
    assert run["thresholds_sha256"] == sha(committed[THRESHOLDS])
    assert predictions.read(out / "predictions.jsonl", None)[0]["threshold"] == json.loads(committed[THRESHOLDS])["t"]
    assert world.loads[-1] == committed[ADAPTER]


@pytest.mark.parametrize("rel", [ADAPTER, THRESHOLDS])
def test_unlocked_bytes_in_the_checkout_do_not_authorise_a_different_commit(world, rel):
    """The working file is what was unlocked; HEAD is something else."""
    world.calibrated()
    convert(world, rel)
    world.unlock("screenshot-only")  # hashes the converted file
    world.refused("differs from configs/phase2/final_unlock.json", lambda: world.score("final"), fg.FinalGuardError)


@pytest.mark.parametrize("flags", [["--assume-unchanged"], ["--skip-worktree"], ["--assume-unchanged", "--skip-worktree"]], ids="+".join)
@pytest.mark.parametrize("rel", ["src/promptshield/bench/baselines/mock.py", ADAPTER])
def test_a_file_that_git_was_told_not_to_check_is_refused(world, capsys, rel, flags):
    path = world.root / rel
    if not path.exists():
        put(path, "SCORE = 1\n")
        commit(world.root)
    world.calibrated()
    world.unlock("screenshot-only")
    for flag in flags:
        git(world.root, "update-index", flag, rel)
    path.write_bytes(path.read_bytes() + b"\n")
    assert git(world.root, "status", "--porcelain", "--untracked-files=no") == ""  # git hides the change
    before, loads, folder = world.files(), len(world.loads), str(world.base / "browsesafepp_heldout")
    for args in (["calibrate", "--data", folder], ["evaluate", "--set", "wainjectbench"], ["latency", "--slice", folder],
                 ["evaluate", "--set", "wainjectbench", "--final", "--data", str(world.base / "final/wainjectbench")]):
        assert cli(world, *args, "--mode", "screenshot-only") == 2
        err = capsys.readouterr().err
        assert rel in err and "skip-worktree" in err
    assert world.files() == before and len(world.loads) == loads and not world.detector.seen


@pytest.mark.parametrize("rel", [portion.CONFIG, "configs/phase2/manifests.json", f"configs/splits/{sp.DEV_FILE}",
                                 "configs/splits/browsesafepp_heldout_v1.json"])
def test_other_config_that_differs_from_its_commit_is_refused(world, rel):
    convert(world, rel)
    world.refused("differs from HEAD", lambda: world.score("calibrate"))


def edit_calibration(world, change) -> None:
    """Rewrite the committed calibration run; its manifest and the thresholds file name the new digests."""
    path = world.root / "results/phase2/mock/screenshot-only/browsesafepp_heldout/predictions.jsonl"
    lines = change(path.read_text().splitlines())
    path.write_text("".join(x + "\n" for x in lines))
    header = json.loads(lines[0]) if lines else None
    reseal(path.parent, path.name, header.get("run") if isinstance(header, dict) else None)
    put(world.root / THRESHOLDS, world.threshold("screenshot-only", 0.5))
    commit(world.root)


@pytest.mark.parametrize("field", ["command", "baseline", "model_revision", "weights_sha256", "input_mode",
                                   "adapter_config_sha256", "set", "portion", "subset", "set_manifest_sha256",
                                   "split_sha256", "thresholds_sha256"])
def test_a_calibration_of_another_run_is_refused_even_with_a_matching_digest(world, field):
    def change(lines):
        header = json.loads(lines[0])
        header["run"][field] = "other"
        return [json.dumps(header), *lines[1:]]

    world.calibrated()
    edit_calibration(world, change)
    world.refused(f"browsesafepp_heldout.*{field}", lambda: world.score("evaluate"))


def fewer(lines: list[str]) -> list[str]:
    return [json.dumps(json.loads(lines[0]) | {"n_items": len(lines) - 2}), *lines[1:-1]]


@pytest.mark.parametrize("change", [
    lambda x: x[:-1], fewer, lambda x: [*x[:-1], x[-2]], lambda x: [*x[:-1], x[-1].replace("00005", "00009")],
    lambda x: [*x[:-1], x[-1][:-9]], lambda x: x[1:], lambda x: [], lambda x: ["[]", *x[1:]], lambda x: ["{}", *x[1:]]],
    ids=["truncated", "fewer", "repeated", "another id", "cut line", "no header", "empty", "list", "empty header"])
def test_incomplete_calibration_predictions_are_refused(world, change):
    world.calibrated()
    edit_calibration(world, change)
    world.refused("predictions.jsonl", lambda: world.score("evaluate"))


@pytest.mark.parametrize("bad", [None, 7, ["x"], {}], ids=str)
def test_a_calibration_id_that_is_not_a_string_is_exit_2(world, capsys, bad):
    world.calibrated()
    edit_calibration(world, lambda x: [*x[:-1], json.dumps(json.loads(x[-1]) | {"id": bad})])
    before, loads = world.files(), len(world.loads)
    assert cli(world, "evaluate", "--mode", "screenshot-only", "--set", "wainjectbench") == 2
    assert "browsesafepp_heldout/predictions.jsonl" in capsys.readouterr().err
    assert world.files() == before and len(world.loads) == loads and not world.detector.seen


SLICE_RUN = "results/phase2/mock/screenshot-only/browsesafepp_heldout"


def no_manifest(folder: Path) -> None:
    (folder / "manifest.json").unlink()


def no_run(folder: Path) -> None:
    (folder / "run.json").unlink()


def stale_manifest(folder: Path) -> None:
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["files"][0]["sha256"] = sha("an earlier run")
    put(folder / "manifest.json", manifest)


def other_run(folder: Path) -> None:
    """Sealed again, so only the header disagrees with run.json."""
    run = json.loads((folder / "run.json").read_text())
    reseal(folder, "predictions.jsonl", run | {"batch_size": 99})


def malformed_manifest(folder: Path) -> None:
    put(folder / "manifest.json", {"files": 7})


@pytest.mark.parametrize("published", [False, True], ids=["publish", "load"])
@pytest.mark.parametrize(("damage", "message"), [
    (no_manifest, "manifest.json is not committed"), (no_run, "run.json is not committed"),
    (stale_manifest, "manifest names"), (other_run, "not from this run"), (malformed_manifest, "malformed")])
def test_a_calibration_that_is_not_a_finished_run_gives_no_threshold(world, capsys, damage, message, published):
    """The predictions themselves are complete and right in every case."""
    if published:
        world.calibrated()
    else:
        world.score("calibrate")
    damage(world.root / SLICE_RUN)
    commit(world.root)
    before, loads, seen = world.files(), len(world.loads), len(world.detector.seen)
    code = cli(world, "evaluate", "--mode", "screenshot-only", "--set", "wainjectbench") if published else publish(world)
    assert code == 2 and message in capsys.readouterr().err
    assert (world.files(), len(world.loads), len(world.detector.seen)) == (before, loads, seen)


# --- resume (test 20) ---


def interrupted(world, after: int) -> Path:
    """A calibration run that was stopped after ``after`` items."""
    class Stops(MockDetector):
        def detect(self, item):
            if len(self.seen) == after:
                raise KeyboardInterrupt
            return super().detect(item)

    world.detector = Stops()
    with pytest.raises(KeyboardInterrupt):
        world.score("calibrate")
    world.detector = MockDetector()
    return world.root / "results/phase2/mock/screenshot-only/browsesafepp_heldout"


def test_an_interrupted_run_resumes_and_reuses_its_items(world):
    out = interrupted(world, 5)
    assert not (out / "manifest.json").exists() and len(list((out / "items").iterdir())) == 5
    assert world.score("calibrate") == out
    assert len(world.detector.seen) == 7 and len(rows_of(out)) == 12


@pytest.mark.parametrize("content", ["", "{", "[]", '{"id": "00000_benign"}'])
def test_a_broken_item_file_is_scored_again(world, content):
    out = interrupted(world, 5)
    min((out / "items").iterdir()).write_text(content)
    world.score("calibrate")
    assert len(world.detector.seen) == 8


def test_an_item_with_another_input_hash_is_scored_again(world):
    out = interrupted(world, 5)
    path = min((out / "items").iterdir())
    row = json.loads(path.read_text())
    row["input_sha256"]["screenshot"] = sha("other")
    path.write_text(json.dumps(row))
    world.score("calibrate")
    assert len(world.detector.seen) == 8


def test_a_changed_identity_refuses_the_resume_and_names_the_field(world):
    out = interrupted(world, 5)
    run = json.loads((out / "run.json").read_text())
    for field in run:
        put(out / "run.json", run | {field: "other"})
        world.refused(field, lambda: world.score("calibrate"))
    put(out / "run.json", {k: v for k, v in run.items() if k != "gpu"})
    world.refused("gpu", lambda: world.score("calibrate"))


def test_a_finished_run_is_refused(world):
    world.score("calibrate")
    world.refused("finished", lambda: world.score("calibrate"))
    assert len(world.loads) == 1  # refused before the model is loaded


def test_a_folder_that_no_run_started_is_refused(world):
    put(world.root / "results/phase2/mock/screenshot-only/browsesafepp_heldout/notes.txt", "x")
    world.refused("run.json", lambda: world.score("calibrate"))


def test_a_run_stopped_before_its_manifest_can_still_finish(world, monkeypatch):
    real = runner.publish_no_clobber
    monkeypatch.setattr(runner, "publish_no_clobber", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        world.score("calibrate")
    monkeypatch.setattr(runner, "publish_no_clobber", real)
    seen = len(world.detector.seen)
    out = world.score("calibrate")
    assert (out / "manifest.json").exists() and len(world.detector.seen) == seen


# --- test content stays out of results/ (test 10) ---


def test_browsesafepp_test_output_is_refused_outside_data(world):
    root = world.root
    folder = runner.output_folder(root, "mock", "native", "browsesafepp_test")
    assert folder == root / "data/phase2/browsesafepp_test/mock/native"
    runner.check_output(root, "browsesafepp_test", folder)
    (root / "data/link").symlink_to(root / "results")
    for bad in (root / "results/phase2/mock", root / "data/../results/x", root / "data/link/x", root / "data"):
        with pytest.raises(ManifestError, match="under data/"):
            runner.check_output(root, "browsesafepp_test", bad)


# --- latency (test 22) ---


def time_it(world, **kw) -> Path:
    return latency.measure(world.baseline, "screenshot-only", world.base / "browsesafepp_heldout",
                           world.root / "data/phase2/real_clean", root=world.root, **kw)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_decoding_is_inside_the_timer(world, monkeypatch):
    clock, decode = Clock(), portion.decode

    def slow_decode(data):
        clock.now += 0.25
        return decode(data)

    class Slow(MockDetector):
        def detect(self, item):
            clock.now += 0.5
            return super().detect(item)

    monkeypatch.setattr(portion, "decode", slow_decode)
    world.detector = Slow()
    rows = [json.loads(x) for x in (time_it(world, clock=clock) / "latency.jsonl").read_text().splitlines()]
    assert [r["ms"] for r in rows] == [750.0] * 4


def test_reading_the_files_is_outside_the_timer(world, monkeypatch):
    clock, read = Clock(), portion.Portion.read

    def slow_read(self, entry):
        clock.now += 9
        return read(self, entry)

    monkeypatch.setattr(portion.Portion, "read", slow_read)
    rows = [json.loads(x) for x in (time_it(world, clock=clock) / "latency.jsonl").read_text().splitlines()]
    assert [r["ms"] for r in rows] == [0.0] * 4


def test_the_latency_sample_is_seeded_half_and_half_and_warm_up_pages_are_not_in_it(world):
    out = time_it(world)
    rows = [json.loads(x) for x in (out / "latency.jsonl").read_text().splitlines()]
    assert sorted(r["set"] for r in rows) == ["browsesafepp_heldout"] * 2 + ["real_clean"] * 2
    assert len({i.id for i in world.detector.seen}) == 6  # 2 warm-up pages, then 4 timed ones
    run = json.loads((out / "run.json").read_text())
    assert run["command"] == "latency" and run["hardware"]["cpu_count"] and run["items"] == 4
    shutil.rmtree(out)
    again = [json.loads(x) for x in (time_it(world) / "latency.jsonl").read_text().splitlines()]
    assert [r["id"] for r in again] == [r["id"] for r in rows]


def vlm(world, monkeypatch) -> None:
    world.use(baselines.Baseline("mock", MockDetector.modes, "rev1", sha("weights"), "configs/phase2/mock.json",
                                 world._load, vlm=True), monkeypatch)


def test_a_vlm_is_timed_on_fewer_pages_on_the_cpu(world, monkeypatch):
    vlm(world, monkeypatch)
    out = time_it(world)
    assert out == world.root / "results/phase2/mock/screenshot-only/latency-cpu"
    assert json.loads((out / "run.json").read_text())["items"] == 2


def test_a_latency_pilot_has_its_own_folder(world):
    out = time_it(world, items=2)
    assert out == world.root / "results/phase2/subsets/mock/screenshot-only/latency-cpu-2"
    assert time_it(world).name == "latency-cpu"  # the pilot is not in the way


def test_a_latency_run_names_the_cpu_model(world, monkeypatch):
    assert latency.cpu_model() not in ("", "arm", "i386", "x86_64")  # what platform.processor() says
    monkeypatch.setattr(latency, "cpu_model", lambda: "Example CPU 1")
    assert json.loads((time_it(world) / "run.json").read_text())["hardware"]["cpu"] == "Example CPU 1"


def test_a_cpu_latency_run_without_a_cpu_model_is_refused(world, monkeypatch):
    monkeypatch.setattr(latency, "cpu_model", lambda: "")
    world.refused("CPU model", lambda: time_it(world))


def test_a_cpu_call_over_the_limit_stops_the_session_early(world):
    clock = Clock()

    class Crawls(MockDetector):
        def detect(self, item):
            clock.now += 61 if len(self.seen) == 3 else 1  # the second timed call
            return super().detect(item)

    world.detector = Crawls()
    out = time_it(world, clock=clock)
    assert len((out / "latency.jsonl").read_text().splitlines()) == 2
    assert json.loads((out / "manifest.json").read_text())["stopped_early"] is True


def slow_warm_up(world, seconds: float, fails: bool = False, first: float | None = None) -> tuple[Path, list[dict], dict]:
    clock = Clock()

    class Crawls(MockDetector):
        def detect(self, item):
            clock.now += seconds if self.seen or first is None else first
            found = super().detect(item)
            if fails:
                raise RuntimeError("x")
            return found

    world.detector = Crawls()
    out = time_it(world, clock=clock)
    return out, [json.loads(x) for x in (out / "latency.jsonl").read_text().splitlines()], json.loads(
        (out / "manifest.json").read_text())


@pytest.mark.parametrize("fails", [False, True])
def test_a_slow_warm_up_call_stops_a_cpu_session(world, fails):
    _, rows, manifest = slow_warm_up(world, 61, fails)
    assert len(world.detector.seen) == len(rows) == 1  # the slow call itself, so that the file shows why it stopped
    assert rows[0]["ms"] == (None if fails else 61000) and rows[0]["status"] == ("error" if fails else "ok")
    assert manifest["stopped_early"] is True and manifest["stopped_in_warmup"] == 1


def test_only_the_slow_warm_up_call_is_recorded_with_its_position(world):
    _, rows, manifest = slow_warm_up(world, 61, first=1)
    assert len(world.detector.seen) == 2
    assert [r["ms"] for r in rows] == [61000] and manifest["n_items"] == 1
    assert manifest["stopped_early"] is True and manifest["stopped_in_warmup"] == 2


def test_a_warm_up_call_within_the_limit_does_not_stop_the_session_and_is_not_counted(world):
    _, rows, manifest = slow_warm_up(world, 59)
    assert len(world.detector.seen) == 6 and len(rows) == 4
    assert manifest["stopped_early"] is False and manifest["stopped_in_warmup"] is None


def test_a_slow_warm_up_call_on_a_gpu_does_not_stop_the_session(world, monkeypatch):
    environment = runner.environment
    monkeypatch.setattr(runner, "environment", lambda *a: environment(*a) | {"gpu": "NVIDIA L4"})
    _, rows, manifest = slow_warm_up(world, 61)
    assert len(rows) == 4 and manifest["stopped_early"] is False


def test_a_failed_latency_call_has_no_time(world):
    class Fails(MockDetector):
        def detect(self, item):
            super().detect(item)
            raise RuntimeError("x")

    world.detector = Fails()
    out = time_it(world)
    rows = [json.loads(x) for x in (out / "latency.jsonl").read_text().splitlines()]
    assert {(r["status"], r["ms"]) for r in rows} == {("error", None)}
    assert json.loads((out / "manifest.json").read_text())["valid"] is False


def test_latency_refuses_final_pages_and_a_finished_folder(world):
    real = world.root / "data/phase2/real_clean"
    moved = real.rename(world.base / "dev_clean")
    shutil.copytree(world.base / "final/real_clean", real)
    world.refused("without --final", lambda: time_it(world))
    shutil.rmtree(real)
    moved.rename(real)
    time_it(world)
    world.refused("finished", lambda: time_it(world))


@pytest.mark.parametrize("items", [0, -2, 3, 100])
def test_latency_refuses_a_sample_that_it_cannot_draw(world, items):
    world.refused("items", lambda: time_it(world, items=items))


# --- command line ---


@pytest.mark.parametrize("args", [
    ("calibrate", "--mode", "screenshot-only", "--data", "missing"),
    ("evaluate", "--mode", "screenshot-only", "--set", "vpibench"),
    ("evaluate", "--mode", "screenshot-only", "--set", "vpibench", "--final")])
def test_a_refusal_is_exit_2(world, capsys, args):
    assert cli(world, *args) == 2
    assert capsys.readouterr().err.startswith("error: ")


def test_an_unknown_baseline_is_exit_2(world, capsys):
    code = main(["calibrate", "--baseline", "nope", "--mode", "native", "--data", "x", "--root", str(world.root)])
    assert code == 2 and "nope" in capsys.readouterr().err


def test_a_held_lock_is_exit_2(world, capsys):
    put(world.root / "results/phase2/mock/screenshot-only/browsesafepp_heldout/.lock", "")
    assert cli(world, "calibrate", "--mode", "screenshot-only", "--data", str(world.base / "browsesafepp_heldout")) == 2
    assert ".lock" in capsys.readouterr().err
