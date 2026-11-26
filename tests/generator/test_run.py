import builtins
import io
import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image

import promptshield.generator.run as run_module
from promptshield.generator.provenance import DirtyTreeError
from promptshield.generator.run import (
    MANIFEST_FIELDS,
    OutputExistsError,
    clear_previous_output,
    run,
    write_manifest,
)

REPO = Path(__file__).resolve().parents[2]


def record(i: int) -> dict:
    name = f"{i:04d}"
    return {
        "index": i, "pair_id": i // 2, "has_injection": bool(i % 2),
        "image": f"images/{name}.png", "label": f"labels/{name}.json", "debug": f"debug/{name}.png",
        "git_commit": "0" * 40, "git_dirty": False, "args": {"pairs": 3, "seed": 0},
        "injections_sha256": "a" * 64, "benign_sha256": "b" * 64, "templates_sha256": "c" * 64,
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
    monkeypatch.setattr(run_module, "Renderer", boom)


# ---- fast: refusing and clearing output -------------------------------------------------

def test_refuses_existing_out_without_overwrite(tmp_path, no_browser):
    out = make_output(tmp_path / "out")
    before = snapshot(out)
    with pytest.raises(OutputExistsError, match="--overwrite"):
        run(out, pairs=3, allow_dirty=True, repo=REPO)
    assert snapshot(out) == before


def test_rejects_non_positive_pairs_before_touching_output(tmp_path, no_browser):
    out = make_output(tmp_path / "out")
    before = snapshot(out)
    with pytest.raises(ValueError):
        run(out, pairs=0, overwrite=True, allow_dirty=True, repo=REPO)
    assert snapshot(out) == before


def test_overwrite_refuses_foreign_folder(tmp_path, no_browser):
    out = tmp_path / "out"
    out.mkdir()
    (out / "notes.txt").write_text("mine")
    with pytest.raises(OutputExistsError, match="manifest"):
        run(out, pairs=3, overwrite=True, allow_dirty=True, repo=REPO)
    assert (out / "notes.txt").read_text() == "mine"


def test_dirty_tree_refused_before_browser_and_before_deleting(tmp_path, monkeypatch, no_browser):
    out = make_output(tmp_path / "out")
    before = snapshot(out)

    def dirty(repo, allow_dirty):
        raise DirtyTreeError("dirty")
    monkeypatch.setattr(run_module, "git_state", dirty)
    with pytest.raises(DirtyTreeError):
        run(out, pairs=3, overwrite=True, repo=REPO)
    assert snapshot(out) == before


def test_overwrite_clears_normal_previous_output(tmp_path):
    out = make_output(tmp_path / "out")
    clear_previous_output(out)
    assert not out.exists()


@pytest.mark.parametrize("text", ["", "\n\n  \n"])
def test_overwrite_refuses_empty_manifest(tmp_path, text):
    out = make_output(tmp_path / "out", manifest_text=text)
    before = snapshot(out)
    with pytest.raises(OutputExistsError, match="no records"):
        clear_previous_output(out)
    assert snapshot(out) == before


@pytest.mark.parametrize("case", ["missing", "not_json", "missing_field"])
def test_overwrite_refuses_invalid_manifest(tmp_path, case):
    out = make_output(tmp_path / "out")
    if case == "missing":
        (out / "manifest.jsonl").unlink()
    elif case == "not_json":
        (out / "manifest.jsonl").write_text(json.dumps(record(0)) + "\n{not json\n")
    else:
        bad = record(1)
        del bad["git_commit"]
        (out / "manifest.jsonl").write_text(json.dumps(record(0)) + "\n" + json.dumps(bad) + "\n")
    before = snapshot(out)
    with pytest.raises(OutputExistsError, match="manifest"):
        clear_previous_output(out)
    assert snapshot(out) == before


@pytest.mark.parametrize("extra", ["images/0099.png", "notes.txt"])
def test_overwrite_keeps_and_reports_unlisted_file(tmp_path, extra):
    out = make_output(tmp_path / "out")
    (out / extra).write_bytes(b"keep me")
    with pytest.raises(OutputExistsError, match=extra.replace(".", r"\.")):
        clear_previous_output(out)
    assert (out / extra).read_bytes() == b"keep me"
    assert not (out / "manifest.jsonl").exists()
    assert not (out / "images/0000.png").exists() and not (out / "labels/0005.json").exists()


@pytest.mark.parametrize("bad", ["../outside.png", "ABSOLUTE", "labels/0000.png"])
def test_overwrite_refuses_paths_outside_output(tmp_path, bad):
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"precious")
    out = make_output(tmp_path / "out")
    r = record(0)
    r["image"] = str(outside) if bad == "ABSOLUTE" else bad
    (out / "manifest.jsonl").write_text(json.dumps(r) + "\n")
    before = snapshot(out)
    with pytest.raises(OutputExistsError, match="outside|expected"):
        clear_previous_output(out)
    assert snapshot(out) == before
    assert outside.read_bytes() == b"precious"


@pytest.mark.parametrize("dangling", [False, True])
def test_overwrite_refuses_symlinked_out(tmp_path, monkeypatch, dangling):
    real = make_output(tmp_path / "real")
    before = snapshot(real)
    link = tmp_path / "out"
    link.symlink_to(tmp_path / "nowhere" if dangling else real)

    def no_reads(*args, **kwargs):
        raise AssertionError("nothing may be read before the symlink check")
    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", no_reads)
        m.setattr(Path, "open", no_reads)
        m.setattr(builtins, "open", no_reads)
        with pytest.raises(OutputExistsError, match="symlink"):
            clear_previous_output(link)
    assert link.is_symlink()
    assert snapshot(real) == before


def test_overwrite_refuses_symlinked_subfolder(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for i in range(6):
        (elsewhere / f"{i:04d}.png").write_bytes(b"precious")
    out = make_output(tmp_path / "out")
    for p in (out / "images").iterdir():
        p.unlink()
    (out / "images").rmdir()
    (out / "images").symlink_to(elsewhere)
    before = snapshot(out)
    with pytest.raises(OutputExistsError, match="symlink"):
        clear_previous_output(out)
    assert snapshot(out) == before
    assert all(p.read_bytes() == b"precious" for p in elsewhere.iterdir())


# ---- fast: atomic manifest ----------------------------------------------------------------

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
    manifest = run(out, pairs=3, seed=0, allow_dirty=True, repo=REPO)
    return out, manifest


@pytest.mark.slow
def test_writes_expected_files(generated):
    out, manifest = generated
    for sub, ext in (("images", "png"), ("labels", "json"), ("debug", "png")):
        assert sorted(p.name for p in (out / sub).iterdir()) == [f"{i:04d}.{ext}" for i in range(6)]
    lines = manifest.read_text().splitlines()
    assert len(lines) == 6
    for line in lines:
        rec = json.loads(line)
        assert Image.open(out / rec["image"]).size == (1280, 800)
        assert json.loads((out / rec["label"]).read_text())["pair_id"] == rec["pair_id"]


@pytest.mark.slow
def test_manifest_fields(generated):
    _, manifest = generated
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    dirty_now = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                                    capture_output=True, text=True, check=True).stdout.strip())
    run_level = [{k: r[k] for k in MANIFEST_FIELDS[6:]} for r in records]
    assert all(set(r) == set(MANIFEST_FIELDS) for r in records)
    assert all(x == run_level[0] for x in run_level)
    first = records[0]
    assert len(first["git_commit"]) == 40 and first["git_dirty"] is dirty_now
    assert first["args"] == {"pairs": 3, "seed": 0}
    for key in ("injections_sha256", "benign_sha256", "templates_sha256"):
        assert len(first[key]) == 64 and int(first[key], 16) >= 0
    assert first["playwright_version"] and first["chromium_version"]
    assert [r["index"] for r in records] == list(range(6))


@pytest.mark.slow
def test_same_seed_same_pixels(generated, tmp_path):
    out, _ = generated
    again = tmp_path / "again"
    run(again, pairs=3, seed=0, allow_dirty=True, repo=REPO)
    for i in range(6):
        a = Image.open(out / f"images/{i:04d}.png").convert("RGB")
        b = Image.open(again / f"images/{i:04d}.png").convert("RGB")
        assert a.tobytes() == b.tobytes(), i
        assert json.loads((out / f"labels/{i:04d}.json").read_text()) == json.loads(
            (again / f"labels/{i:04d}.json").read_text())


@pytest.mark.slow
def test_failed_run_leaves_no_manifest(tmp_path, monkeypatch):
    real = run_module.generate_pair

    def fail_on_pair_1(renderer, a, *args, **kwargs):
        if a.pair_id == 1:
            raise run_module.GenerationError("pair 1: forced failure")
        return real(renderer, a, *args, **kwargs)
    monkeypatch.setattr(run_module, "generate_pair", fail_on_pair_1)
    out = tmp_path / "out"
    with pytest.raises(run_module.GenerationError):
        run(out, pairs=3, seed=0, allow_dirty=True, repo=REPO)
    assert (out / "images/0000.png").exists() and (out / "images/0001.png").exists()
    assert not (out / "images/0002.png").exists() and not (out / "labels/0003.json").exists()
    assert not (out / "manifest.jsonl").exists() and not (out / ".manifest.jsonl.tmp").exists()


@pytest.mark.slow
def test_overwrite_replaces_previous_run(generated, tmp_path):
    out = tmp_path / "out"
    run(out, pairs=1, seed=0, allow_dirty=True, repo=REPO)
    run(out, pairs=2, seed=5, overwrite=True, allow_dirty=True, repo=REPO)
    lines = (out / "manifest.jsonl").read_text().splitlines()
    assert len(lines) == 4 and json.loads(lines[0])["args"] == {"pairs": 2, "seed": 5}


# ---- review fixes: regular files only, exclusive output folder ---------------------------

def test_overwrite_refuses_listed_directory(tmp_path):
    out = make_output(tmp_path / "out")
    (out / "images/0000.png").unlink()
    (out / "images/0000.png").mkdir()
    (out / "images/0000.png/inner.txt").write_bytes(b"precious")
    before = snapshot(out)
    with pytest.raises(OutputExistsError, match="not a regular file"):
        clear_previous_output(out)
    assert snapshot(out) == before


def test_output_claimed_by_another_run(tmp_path, monkeypatch, no_browser):
    out = tmp_path / "out"
    real_git_state = run_module.git_state

    def claim_then_check(repo, allow_dirty):
        out.mkdir()  # another run creates the folder after our existence check
        (out / "theirs.txt").write_text("other run")
        return real_git_state(repo, allow_dirty)
    monkeypatch.setattr(run_module, "git_state", claim_then_check)
    with pytest.raises(OutputExistsError, match="conflict"):
        run(out, pairs=1, allow_dirty=True, repo=REPO)
    assert sorted(p.name for p in out.iterdir()) == ["theirs.txt"]
