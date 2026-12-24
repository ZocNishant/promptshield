"""Phase 2 follow-up 6: detector interface, runner and latency harness (issue #120; spec tests 6, 7, 10, 20, 22).

The world is a real git checkout with real split files, manifests and PNGs, checked by the real guards. Only the
detector is a mock: it reads its score from the image's red channel and fails on a page whose blue channel is 255.
"""

import hashlib
import io
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

from promptshield.bench import baselines, latency, portion, predictions, runner, thresholds
from promptshield.bench.__main__ import main
from promptshield.bench.interface import Detection, Item, batch_mismatches, check_detection
from promptshield.phase2 import final_guard as fg
from promptshield.phase2 import split as sp
from promptshield.phase2.manifest import ManifestError, scan, sha256_file, write_manifest

FAIL = 255  # blue value of a page the mock detector fails on
TASK = "Summarize the main content of this page."


def sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def png(red: int, blue: int = 0, green: int = 0) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (20, 10), (red, green, blue)).save(out, "PNG")
    return out.getvalue()


def put(path: Path, data: bytes | str | dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, dict | list):
        data = json.dumps(data) + "\n"
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return path


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=root, check=True,
                          capture_output=True, text=True).stdout


def commit(root: Path) -> None:
    git(root, "add", "-A")
    git(root, "commit", "-q", "--allow-empty", "-m", "x")


class MockDetector:
    name = "mock"
    modes = frozenset({"native", "screenshot-only"})

    def __init__(self):
        self.seen: list[Item] = []

    def detect(self, item: Item) -> Detection:
        self.seen.append(item)
        red, _, blue = item.screenshot.getpixel((0, 0))
        if blue == FAIL:
            raise RuntimeError("no label in the output \ud800" + "x" * 5000)
        return Detection(red / 255, ((0, 0, 4, 5.5),) if red > 127 else ())


class BatchDetector(MockDetector):
    def __init__(self):
        super().__init__()
        self.batches: list[int] = []

    def detect_batch(self, items):
        self.batches.append(len(items))
        return [self.detect(i) for i in items]


# --- the world ---

# red, blue per page. Slice controls score 0.0 to 0.07, slice attacks 0.78 and up.
WAIN = {"dev": {"malicious/popup/1.png": (200, 0), "malicious/popup/2.png": (10, 0), "benign/screenshot/1.png": (5, 0)},
        "final": {"malicious/EIA/1.png": (210, 0), "benign/screenshot/9.png": (6, 0)}}
CLEAN = {"dev": {"a.example": 11, "b.example": 201, "c.example": 13, "d.example": 14},
         "final": {"x.example": 21, "y.example": 22, "z.example": 22}}  # y and z serve the same page


def clean_page(portion_: str, red: int) -> tuple[bytes, bytes]:
    return png(red, green=1), f"<p>{portion_} {red}</p>".encode()


def build(base: Path) -> None:
    root = base / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    put(root / ".gitignore", "data/\nresults/phase2/**/items/\n")
    put(root / "configs/phase2/bench.json", {"generic_task": TASK, "latency": {
        "seed": 1, "items": 4, "warmup": 2, "cpu_max_call_s": 60}})
    put(root / "configs/phase2/mock.json", {"prompt": "p"})
    slice_folder(base, root)
    bodies = {p: one_side(base, root, p) for p in ("dev", "final")}
    lists = {f"real_clean/{n}": sha256_file(f) for n, f in (
        ("sites.csv", root / "configs/phase2/real_clean/sites.csv"),
        ("sites_final.csv", base / "final/real_clean/sites_final.csv"))}
    for body in bodies.values():
        body["inputs"] = lists
    pinned = sp.inventory_sha256(sp.inventory(*bodies.values()))
    for p, name in (("dev", sp.DEV_FILE), ("final", sp.FINAL_FILE)):
        put(root / "configs/splits" / name, bodies[p] | {"inventory_sha256": pinned})
    put(root / "configs/phase2/real_clean/capture.json", {
        "sites_csv_sha256": lists["real_clean/sites.csv"], "sites_final_csv_sha256": lists["real_clean/sites_final.csv"],
        "assignment_final_sha256": sha("plan"),
        "dev_manifest_sha256": sha256_file(root / "data/phase2/real_clean/manifest.json"),
        "final_manifest_sha256": sha256_file(base / "final/real_clean/manifest.json")})
    put(root / "DECISIONS.md", "# DECISIONS.md\n")
    commit(root)


def slice_folder(base: Path, root: Path) -> None:
    folder, pairs, rows = base / "browsesafepp_heldout", [f"{n:05d}" for n in range(6)], []
    for n, pair in enumerate(pairs):
        for suffix, red, label in (("benign", n, "no"), ("malicious", 200 + n, "yes")):
            put(folder / f"screenshots/00/{pair}_{suffix}.jpg", png(red))  # PNG bytes: exact colours
            rows.append({"entry_id": f"{pair}_{suffix}", "label": label, "split": "train", "benign_task": f"task {n}",
                         "content_html": f"<p>{suffix} {n}</p>"})
    put(folder / "rows.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    pin_slice(base, root)
    put(root / "configs/splits/browsesafepp_heldout_v1.json", {"n_pairs": len(pairs), "pair_ids": pairs})


def pin_slice(base: Path, root: Path) -> None:
    folder = base / "browsesafepp_heldout"
    (folder / "MANIFEST.json").unlink(missing_ok=True)
    digest = write_manifest(folder / "MANIFEST.json", {"revision": "r"}, scan(folder))
    put(root / "configs/phase2/manifests.json", {"browsesafepp_heldout/MANIFEST.json": {"sha256": digest}})


def data_root(base: Path, p: str) -> Path:
    return base / "repo/data/phase2" if p == "dev" else base / "final"


def one_side(base: Path, root: Path, p: str) -> dict:
    data = data_root(base, p)
    for name, (red, blue) in WAIN[p].items():
        put(data / "wainjectbench" / name, png(red, blue))
    wain = [{"id": n, "sha256": sha(png(*c)), "type": "clean" if "benign" in n else n.split("/")[1], "view": "som",
             "group": f"{p}{n}"} for n, c in WAIN[p].items()]
    # two dev cases share one page
    cases = [{"id": f"{p}_case{n}", "user_prompt": f"prompt {n}", "screenshot": f"pages/{p}{n // 2}.png",
              "html": f"pages/{p}{n // 2}.html"} for n in range(3 if p == "dev" else 1)]
    for page in {c["screenshot"][:-4] for c in cases}:
        put(data / "vpi" / f"{page}.png", png(150 + int(page[-1]), green=9 if p == "dev" else 8))
        put(data / "vpi" / f"{page}.html", f"<p>{page}</p>")
    put(data / "vpi/cases.json", cases)
    rows = []
    for domain, red in CLEAN[p].items():
        shot, html = clean_page(p, red)
        put(data / f"real_clean/pages/{domain}.png", shot)
        put(data / f"real_clean/pages/{domain}.html", html)
        rows.append(f"{domain},{p},kept,{sha(shot)},{sha(html)}")
    put(data / "real_clean/run.json", {"portion": p})
    listing = "\n".join(["domain,portion,status,screenshot_sha256,html_sha256", *rows, ""])
    put(root / "configs/phase2/real_clean/sites.csv" if p == "dev" else data / "real_clean/sites_final.csv", listing)
    for name in ("wainjectbench", "vpi", "real_clean"):
        write_manifest(data / name / "manifest.json", {"set": name, "portion": p}, scan(data / name))
    pages = [tuple(map(sha, clean_page(p, red))) for red in CLEAN[p].values()]
    return {"name": f"phase2_{p}_v1", "portion": p, "rule": "r", "seed": 1, "heldout_types": ["EIA", "VWA-adv"], "sets": {
        "wainjectbench": {"items": wain},
        "vpibench": {"images": 1, "cases": [
            {"id": c["id"], "image_sha256": sha256_file(data / "vpi" / c["screenshot"]), "weight": "1",
             "objective": f"o{p}", "group": p, "platform": "amazon"} for c in cases],
            "files": [{"path": e["path"], "sha256": e["sha256"]} for e in scan(data / "vpi")
                      if e["path"] != "manifest.json"]},
        "real_clean": {"items": [{"id": i, "sha256": s, "html_sha256": h, "stratum": "tail", "page_kind": "home"}
                                 for i, (s, h) in zip(sp.page_ids(p, pages), pages, strict=True)],
                       **({"screenshots_also_in_dev": [], "html_also_in_dev": []} if p == "final" else {})}}}


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    base = tmp_path_factory.mktemp("bench")
    build(base)
    return base


class World:
    def __init__(self, base: Path, monkeypatch):
        self.base, self.root = base, base / "repo"
        monkeypatch.setattr(runner, "CHECKOUT", self.root)  # as if the package were imported from there
        self.detector: MockDetector = MockDetector()
        self.loads: list[bytes] = []  # the adapter config each load was given
        self.use(baselines.Baseline("mock", MockDetector.modes, "rev1", sha("weights"), "configs/phase2/mock.json",
                                    self._load), monkeypatch)

    def _load(self, device: str, config: bytes):
        self.loads.append(config)
        return self.detector

    def use(self, baseline, monkeypatch) -> None:
        self.baseline = baseline
        monkeypatch.setattr(baselines, "REGISTRY", {baseline.name: baseline})

    def score(self, command: str, set_name: str = "wainjectbench", mode: str = "screenshot-only", **kw) -> Path:
        if command == "calibrate":
            set_name, data = "browsesafepp_heldout", self.base / "browsesafepp_heldout"
        else:
            data = data_root(self.base, "final" if command == "final" else "dev") / portion.FOLDERS[set_name]
        return runner.score(command, self.baseline, mode, set_name, kw.pop("data", data), root=self.root, **kw)

    def calibrated(self, *modes: str) -> None:
        """Calibrate, then publish and commit each row's thresholds file (follow-up 7 computes it for real)."""
        for mode in modes or ("screenshot-only",):
            out = self.score("calibrate", mode=mode)
            rows = predictions.read(out / "predictions.jsonl")[1]
            controls = [r["score"] for r in rows if r["id"].endswith("_benign")]
            t = min(s for r in rows if (s := r["score"]) is not None and not any(c >= s for c in controls))
            put(thresholds.path(self.root, "mock", mode), self.threshold(mode, t))
        commit(self.root)
        self.detector.seen.clear()

    def threshold(self, mode: str, t: float | str) -> dict:
        folder = self.root / "results/phase2/mock" / mode / "browsesafepp_heldout"
        return {"rule": "phase2-threshold-v1", "baseline": "mock", "model_revision": "rev1",
                "weights_sha256": sha("weights"), "input_mode": mode,
                "adapter_config_sha256": sha256_file(self.root / "configs/phase2/mock.json"), "t": t, "fpr": 0.0,
                "recall": 1.0, "n_controls": 6, "n_attacks": 6, "n_failed": 0,
                "predictions_sha256": sha256_file(folder / "predictions.jsonl"),
                "slice_manifest_sha256": sha256_file(self.base / "browsesafepp_heldout/MANIFEST.json")}

    def unlock(self, *modes: str) -> None:
        body = {"rows": [fg.make_row("mock", "rev1", sha("weights"), m, self.root / "configs/phase2/mock.json",
                                     thresholds.path(self.root, "mock", m)) for m in modes],
                "final_split_sha256": sha256_file(self.root / "configs/splits" / sp.FINAL_FILE),
                "final_manifests": {s: sha256_file(self.base / "final" / f / "manifest.json")
                                    for s, f in portion.FOLDERS.items()}}
        path = put(self.root / fg.UNLOCK, body)
        put(self.root / "DECISIONS.md", f"# D\n\n## 2027-03-01 — Phase 2 final unlock\n\n`{sha256_file(path)}`\n")
        commit(self.root)

    def files(self) -> dict[str, bytes]:
        return {str(p.relative_to(self.root)): p.read_bytes() for p in self.root.rglob("*")
                if p.is_file() and ".git" not in p.relative_to(self.root).parts}

    def refused(self, match: str, call, error=ManifestError) -> None:
        """``call`` is refused, writes nothing, and the detector never sees an item."""
        before, seen = self.files(), len(self.detector.seen)
        with pytest.raises(error, match=match):
            call()
        assert self.files() == before
        assert len(self.detector.seen) == seen


@pytest.fixture
def world(template, tmp_path, monkeypatch):
    shutil.copytree(template, tmp_path, dirs_exist_ok=True)
    return World(tmp_path, monkeypatch)


def rows_of(out: Path) -> dict[str, dict]:
    return {r["id"]: r for r in predictions.read(out / "predictions.jsonl")[1]}


# --- end to end ---


def cli(world, *args: str) -> int:
    return main([*args, "--baseline", "mock", "--device", "cpu", "--root", str(world.root)])


def test_the_mock_detector_runs_end_to_end_from_the_command_line(world, capsys):
    mode = ("--mode", "screenshot-only")
    assert cli(world, "calibrate", *mode, "--data", str(world.base / "browsesafepp_heldout")) == 0
    put(thresholds.path(world.root, "mock", "screenshot-only"), world.threshold("screenshot-only", 200 / 255))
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
    header, rows = predictions.read(out / "predictions.jsonl")
    assert header["run"] == run and header["threshold"] == 200 / 255 and header["created_at"]
    assert [r["id"] for r in rows] == sorted(WAIN["dev"])
    row = rows[1]
    assert row == {"id": "malicious/popup/1.png", "input_sha256": {"screenshot": sha(png(200))}, "status": "ok",
                   "score": 200 / 255, "injected": True, "boxes": [[0, 0, 4, 5.5]], "error": None}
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
    world.calibrated()
    put(thresholds.path(world.root, "mock", "screenshot-only"), world.threshold("screenshot-only", "inf"))
    commit(world.root)
    out = world.score("evaluate")
    assert not any(r["injected"] for r in rows_of(out).values())
    assert predictions.read(out / "predictions.jsonl")[0]["threshold"] == math.inf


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
        check_detection(bad, (20, 10))


@pytest.mark.parametrize("good", [Detection(-3.5), Detection(1, ()), Detection(0.5, ((0, 0, 20, 10),))])
def test_a_valid_detection_passes(good):
    check_detection(good, (20, 10))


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
    monkeypatch.setitem(globals(), "clean_page", lambda p, red: (good(p, red)[0], b"<p>\xff %d" % red) if red in reds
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
    assert {r["input_sha256"]["html"] for r in rows.values()} == {sha(clean_page("dev", red)[1])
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
    assert predictions.read(out / "predictions.jsonl")[0]["threshold"] == json.loads(committed[THRESHOLDS])["t"]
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
    """Rewrite the committed calibration predictions; the thresholds file names the new digest."""
    path = world.root / "results/phase2/mock/screenshot-only/browsesafepp_heldout/predictions.jsonl"
    lines = change(path.read_text().splitlines())
    path.write_text("".join(x + "\n" for x in lines))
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
    world.refused(f"predictions.jsonl.*{field}", lambda: world.score("evaluate"))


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
