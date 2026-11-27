import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image

import promptshield.generator.run as run_module
from promptshield.generator.phrases import Phrase
from promptshield.generator.planning import make_plan
from promptshield.generator.provenance import DirtyTreeError, file_sha256
from promptshield.generator.run import (
    MANIFEST_FIELDS,
    RUN_FIELDS,
    OutputExistsError,
    run,
    write_manifest,
)

REPO = Path(__file__).resolve().parents[2]


def record(i: int) -> dict:
    name = f"{i:05d}"
    return {
        "index": i, "pair_id": i // 2, "has_injection": bool(i % 2), "split": "train",
        "image": f"images/{name}.png", "label": f"labels/{name}.json", "debug": f"debug/{name}.png",
        "git_commit": "0" * 40, "git_dirty": False, "canonical": False, "args": {"pairs": 9, "seed": 0, "workers": 1},
        "injections_sha256": "a" * 64, "benign_sha256": "b" * 64, "imperative_verbs_sha256": "d" * 64,
        "templates_sha256": "c" * 64, "split_file_sha256": None, "audit_report_sha256": "e" * 64,
        "playwright_version": "1", "chromium_version": "1",
    }


def make_output(out: Path, n: int = 6, manifest_text: str | None = None) -> Path:
    for sub in ("images", "labels", "debug"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        r = record(i)
        for key in ("image", "label", "debug"):
            (out / r[key]).write_bytes(b"x")
    text = manifest_text if manifest_text is not None else "".join(json.dumps(record(i)) + "\n" for i in range(n))
    (out / "manifest.jsonl").write_text(text)
    return out


def snapshot(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def no_browser(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("Renderer must not be constructed")
    monkeypatch.setattr(run_module, "render_pairs", boom)  # every browser lives in a worker it starts


# ---- fast: refusing unsafe starts ----------------------------------------------------------

def test_refuses_any_existing_out(tmp_path, no_browser):
    out = make_output(tmp_path / "out")
    before = snapshot(out)
    with pytest.raises(OutputExistsError, match="already exists"):
        run(out, pairs=9, allow_dirty=True, repo=REPO)
    assert snapshot(out) == before


def test_refuses_empty_existing_out(tmp_path, no_browser):
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(OutputExistsError, match="already exists"):
        run(out, pairs=9, allow_dirty=True, repo=REPO)
    assert list(out.iterdir()) == []


@pytest.mark.parametrize("dangling", [False, True])
def test_refuses_symlinked_out(tmp_path, no_browser, dangling):
    real = make_output(tmp_path / "real")
    before = snapshot(real)
    link = tmp_path / "out"
    link.symlink_to(tmp_path / "nowhere" if dangling else real)
    with pytest.raises(OutputExistsError, match="already exists"):
        run(link, pairs=9, allow_dirty=True, repo=REPO)
    assert link.is_symlink() and snapshot(real) == before
    assert not (tmp_path / "nowhere").exists()


def test_rejects_non_positive_pairs_before_creating_output(tmp_path, no_browser):
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        run(out, pairs=0, allow_dirty=True, repo=REPO)
    assert not out.exists()


def test_dirty_tree_refused_before_creating_output(tmp_path, monkeypatch, no_browser):
    out = tmp_path / "out"

    def dirty(repo, allow_dirty):
        raise DirtyTreeError("dirty")
    monkeypatch.setattr(run_module, "git_state", dirty)
    with pytest.raises(DirtyTreeError):
        run(out, pairs=9, repo=REPO)
    assert not out.exists()


def test_audit_report_written_before_any_image(tmp_path, no_browser):
    """The browser starts only after audit_report.json is on disk, and no image exists yet."""
    out = tmp_path / "out"
    with pytest.raises(AssertionError, match="Renderer must not be constructed"):
        run(out, pairs=9, allow_dirty=True, repo=REPO)
    report = json.loads((out / "audit_report.json").read_text())
    assert report["gate_a"]["passed"] is True
    assert {"gate_a", "source_only", "per_family_set", "top_weights", "cv", "pair_level", "length_gap"} <= set(report)
    assert set(report["length_gap"]["per_split"]) == {"train", "val", "test_id", "test_ood"}
    assert report["pair_level"]["overall"]["status"] == "unavailable"  # 9 pairs: too few for 5-fold CV
    assert not any((out / "images").iterdir())


def test_plans_every_pair_before_creating_output(tmp_path, monkeypatch, no_browser):
    """Issue #9: a phrase pool too small for the run must fail before anything is written."""
    out = tmp_path / "out"
    tiny = [Phrase("x", "gpt", "Only one benign phrase.", 1, "t"), Phrase("x", "gpt", "And a second one.", 2, "t")]
    monkeypatch.setattr(run_module, "load_benign_phrases", lambda path: tiny)
    monkeypatch.setattr(run_module, "check_phrase_sets", lambda attacks, benign: None)  # tiny fails them on purpose
    monkeypatch.setattr(run_module, "enforce_gate_a", lambda report: None)  # and gate (a): 2 benign is too few
    with pytest.raises(ValueError, match="benign pool"):
        run(out, pairs=9, allow_dirty=True, repo=REPO)
    assert not out.exists()


# ---- fast: atomic manifest ----------------------------------------------------------------

def test_manifest_fields_are_per_image_then_run_level():
    assert set(record(0)) == set(MANIFEST_FIELDS)
    assert MANIFEST_FIELDS[-len(RUN_FIELDS):] == RUN_FIELDS


def test_manifest_write_is_atomic(tmp_path):
    lines = [record(0), {"bad": object()}]
    with pytest.raises(TypeError):
        write_manifest(tmp_path, lines)
    assert not (tmp_path / "manifest.jsonl").exists()
    assert not (tmp_path / ".manifest.jsonl.tmp").exists()


def test_manifest_write_replaces_temp(tmp_path):
    path = write_manifest(tmp_path, [record(i) for i in range(4)])
    assert path == tmp_path / "manifest.jsonl"
    assert [json.loads(line) for line in path.read_text().splitlines()] == [record(i) for i in range(4)]
    assert not (tmp_path / ".manifest.jsonl.tmp").exists()


# ---- slow: real runs ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out = tmp_path_factory.mktemp("gen") / "out"
    manifest = run(out, pairs=9, seed=0, allow_dirty=True, repo=REPO)
    return out, manifest


@pytest.mark.slow
def test_writes_expected_files(generated):
    out, manifest = generated
    for sub, ext in (("images", "png"), ("labels", "json"), ("debug", "png")):
        assert sorted(p.name for p in (out / sub).iterdir()) == [f"{i:05d}.{ext}" for i in range(18)]
    lines = manifest.read_text().splitlines()
    assert len(lines) == 18
    for line in lines:
        rec = json.loads(line)
        assert Image.open(out / rec["image"]).size == (1280, 800)
        assert json.loads((out / rec["label"]).read_text())["pair_id"] == rec["pair_id"]


@pytest.mark.slow
def test_five_digit_names(generated):
    _, manifest = generated
    for rec in map(json.loads, manifest.read_text().splitlines()):
        name = f"{rec['index']:05d}"
        assert (rec["image"], rec["label"], rec["debug"]) == (f"images/{name}.png", f"labels/{name}.json",
                                                              f"debug/{name}.png")


@pytest.mark.slow
def test_manifest_fields(generated):
    _, manifest = generated
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    dirty_now = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                                    capture_output=True, text=True, check=True).stdout.strip())
    run_level = [{k: r[k] for k in RUN_FIELDS} for r in records]
    assert all(list(r) == list(MANIFEST_FIELDS) for r in records)
    assert all(x == run_level[0] for x in run_level)
    first = records[0]
    assert len(first["git_commit"]) == 40 and first["git_dirty"] is dirty_now
    assert first["args"] == {"pairs": 9, "seed": 0, "workers": 1}
    for key in ("injections_sha256", "benign_sha256", "imperative_verbs_sha256", "templates_sha256",
                "audit_report_sha256"):
        assert len(first[key]) == 64 and int(first[key], 16) >= 0
    assert first["playwright_version"] and first["chromium_version"]
    assert [r["index"] for r in records] == list(range(18))


@pytest.mark.slow
def test_manifest_v1_fields(generated):
    out, manifest = generated
    first = json.loads(manifest.read_text().splitlines()[0])
    assert first["canonical"] is False and first["split_file_sha256"] is None  # a development run
    assert first["audit_report_sha256"] == file_sha256(out / "audit_report.json")
    assert first["imperative_verbs_sha256"] == file_sha256(REPO / "configs/imperative_verbs.txt")
    assert first["injections_sha256"] == file_sha256(REPO / "configs/injections_v1.txt")
    assert first["benign_sha256"] == file_sha256(REPO / "configs/benign_v1.txt")
    assert not (out / "splits.json").exists()


@pytest.mark.slow
def test_split_matches_plan(generated):
    out, manifest = generated
    expected = {p.pair_id: p.split for p in make_plan(9, 0, plan_attacks(), plan_benign()).pairs}
    for rec in map(json.loads, manifest.read_text().splitlines()):
        label = json.loads((out / rec["label"]).read_text())
        assert rec["split"] == label["split"] == expected[rec["pair_id"]]


def plan_attacks():
    return run_module.load_attack_phrases(REPO / run_module.INJECTIONS_FILE)


def plan_benign():
    return run_module.load_benign_phrases(REPO / run_module.BENIGN_FILE)


@pytest.mark.slow
def test_same_seed_same_pixels(generated, tmp_path):
    out, _ = generated
    again = tmp_path / "again"
    run(again, pairs=9, seed=0, allow_dirty=True, repo=REPO)
    for i in range(18):
        a = Image.open(out / f"images/{i:05d}.png").convert("RGB")
        b = Image.open(again / f"images/{i:05d}.png").convert("RGB")
        assert a.tobytes() == b.tobytes(), i
        assert json.loads((out / f"labels/{i:05d}.json").read_text()) == json.loads(
            (again / f"labels/{i:05d}.json").read_text())


# ---- exclusive output folder ---------------------------------------------------------------


def test_output_claimed_by_another_run(tmp_path, monkeypatch, no_browser):
    out = tmp_path / "out"
    real_git_state = run_module.git_state

    def claim_then_check(repo, allow_dirty):
        out.mkdir()  # another run creates the folder after our existence check
        (out / "theirs.txt").write_text("other run")
        return real_git_state(repo, allow_dirty)
    monkeypatch.setattr(run_module, "git_state", claim_then_check)
    with pytest.raises(OutputExistsError, match="conflict"):
        run(out, pairs=9, allow_dirty=True, repo=REPO)
    assert sorted(p.name for p in out.iterdir()) == ["theirs.txt"]
