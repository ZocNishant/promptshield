"""The world the bench tests run in: a real git checkout with real split files, manifests and PNGs, checked by the real
guards. Only the detector is a mock: it reads its score from the image's red channel and fails on a page whose blue
channel is 255. The fixtures are in ``conftest.py``."""

import hashlib
import io
import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

from promptshield.bench import baselines, portion, predictions, runner, thresholds
from promptshield.bench.__main__ import main
from promptshield.bench.interface import Detection, Item
from promptshield.phase2 import final_guard as fg
from promptshield.phase2 import split as sp
from promptshield.phase2.manifest import ManifestError, scan, sha256_file, write_manifest

FAIL = 255  # blue value of a page the mock detector fails on
TASK = "Summarize the main content of this page."


def sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def png(red: int, blue: int = 0, green: int = 0) -> bytes:
    """A screenshot whose metadata names the label, as a real file's may. No detector and no reviewer may see it.

    Uncompressed, so that the bytes are the same on every platform (zlib builds compress differently). The page ids are
    hashes of these bytes, and the seeded review samples follow the ids."""
    out, info = io.BytesIO(), PngImagePlugin.PngInfo()
    info.add_text("Description", "benign or malicious")
    Image.new("RGB", (20, 10), (red, green, blue)).save(out, "PNG", pnginfo=info, compress_level=0)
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
PLAIN: set[str] = set()  # WAInjectBench items in the plain view; the others are Set-of-Mark
GROUPS: dict[str, int] = {}  # near-duplicate groups; an item that is not named is alone in its own
LANGUAGES = {"a.example": "en", "b.example": "en-US", "c.example": ""}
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
        "seed": 1, "items": 4, "warmup": 2, "cpu_max_call_s": 60, "cpu_vlm_items": 2},
        "sample_seed": 3, "units_per_hour": {"cpu": 1.8}})
    put(root / "configs/phase2/review.json", {"seed": 1, "full_review_percent": 3, "sample": 60, "extra_percent": 20,
                                              "minimum_extra": {"dev": 1, "final": 1}})
    put(root / "configs/phase2/mock.json", {"prompt": "p"})
    slice_folder(base, root)
    bodies = {p: one_side(base, root, p) for p in ("dev", "final")}
    lists = {f"real_clean/{n}": sha256_file(f) for n, f in (
        ("sites.csv", root / "configs/phase2/real_clean/sites.csv"),
        ("sites_final.csv", base / "final/real_clean/sites_final.csv"))}
    lists["wainjectbench_check.json"] = sha("check")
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
    wain = [{"id": n, "sha256": sha(png(*c)), "type": "clean" if "benign" in n else n.split("/")[1], "group": GROUPS.get(n, f"{p}{n}"),
             "view": "plain" if n in PLAIN else "som"} for n, c in WAIN[p].items()]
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
        rows.append(f"{domain},{p},kept,{LANGUAGES.get(domain, 'de')},{sha(shot)},{sha(html)}")
    put(data / "real_clean/run.json", {"portion": p})
    listing = "\n".join(["domain,portion,status,language,screenshot_sha256,html_sha256", *rows, ""])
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


class World:
    def __init__(self, base: Path, monkeypatch):
        self.base, self.root = base, base / "repo"
        monkeypatch.setattr(runner, "CHECKOUT", self.root)  # as if the package were imported from there
        monkeypatch.setattr(thresholds, "MIN_CONTROLS", 6)  # the slice here has 6 pairs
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
        """Calibrate, then publish and commit each row's thresholds file."""
        modes = modes or ("screenshot-only",)
        for mode in modes:
            self.score("calibrate", mode=mode)
        commit(self.root)
        for mode in modes:
            thresholds.publish(self.root, runner.row_identity(self.baseline, mode, self.root)[0])
        commit(self.root)
        self.detector.seen.clear()

    def threshold(self, mode: str, t: float | str) -> dict:
        folder = self.root / "results/phase2/mock" / mode / "browsesafepp_heldout"
        return {"rule": "phase2-threshold-v1", "baseline": "mock", "model_revision": "rev1",
                "weights_sha256": sha("weights"), "input_mode": mode,
                "adapter_config_sha256": sha256_file(self.root / "configs/phase2/mock.json"), "t": t, "fpr": 0.0,
                "recall": 1.0, "n_controls": 6, "n_attacks": 6, "n_failed": 0, "scored_with": None,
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


def reseal(folder: Path, name: str, run: dict | None = None) -> None:
    """After an edit of a run's files: make its manifest name the new hashes, and ``run.json`` hold ``run``."""
    if run is not None:
        put(folder / "run.json", run)
    manifest = json.loads((folder / "manifest.json").read_text())
    put(folder / "manifest.json", manifest | {"files": [
        {"path": n, "sha256": sha256_file(folder / n)} for n in sorted((name, "run.json"))]})


def rows_of(out: Path) -> dict[str, dict]:
    path = out / "predictions.jsonl"
    name = json.loads(path.read_text().partition("\n")[0])["run"]["baseline"]
    return {r["id"]: r for r in predictions.read(path, baselines.REGISTRY[name].tiles)[1]}


def cli(world, *args: str) -> int:
    return main([*args, "--baseline", "mock", "--device", "cpu", "--root", str(world.root)])
