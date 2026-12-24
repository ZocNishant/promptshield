"""Phase 2 issue 1: hash manifests, staging-folder rule, pins and the WAInjectBench git fetch."""

import json
import subprocess
from pathlib import Path

import pytest

from promptshield.phase2 import fetch
from promptshield.phase2.manifest import (
    ManifestError,
    git_blob_sha1,
    read_manifest,
    scan,
    verify,
    write_manifest,
)

REPO = Path(__file__).resolve().parents[2]


def make_tree(root: Path) -> None:
    (root / "a").mkdir(parents=True)
    (root / "a" / "x.png").write_bytes(b"x" * 10)
    (root / "a-b.txt").write_text("hello\n")
    (root / "b.txt").write_text("")


def test_scan_sorted_by_string_and_hashes(tmp_path):
    make_tree(tmp_path)
    entries = scan(tmp_path)
    assert [e["path"] for e in entries] == sorted(e["path"] for e in entries)
    assert [e["path"] for e in entries] == ["a-b.txt", "a/x.png", "b.txt"]
    # git's own blob id for the empty file
    assert entries[2]["git_blob"] == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"


def test_git_blob_matches_git(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(bytes(range(256)) * 3)
    expected = subprocess.run(["git", "hash-object", str(path)], capture_output=True, text=True, check=True)
    assert git_blob_sha1(path) == expected.stdout.strip()


def test_write_once_and_verify(tmp_path):
    root = tmp_path / "src"
    make_tree(root)
    out = tmp_path / "m.json"
    digest = write_manifest(out, {"source": "t", "prefixes": None}, scan(root))
    assert len(digest) == 64
    with pytest.raises(ManifestError, match="overwrite"):
        write_manifest(out, {"source": "t", "prefixes": None}, scan(root))
    body = read_manifest(out)
    assert body["n_files"] == 3 and body["total_bytes"] == 16
    assert verify(root, body) == 3
    (root / "b.txt").write_text("changed")
    with pytest.raises(ManifestError, match="mismatch"):
        verify(root, body)


def test_verify_refuses_extra_missing_and_symlink(tmp_path):
    root = tmp_path / "src"
    make_tree(root)
    body = read_manifest_from(root, tmp_path)
    (root / "extra.txt").write_text("e")
    with pytest.raises(ManifestError, match="not in the manifest"):
        verify(root, body)
    assert verify(root, body, only={"a/x.png"}) == 1
    (root / "extra.txt").unlink()
    (root / "b.txt").unlink()
    with pytest.raises(ManifestError, match="missing"):
        verify(root, body)
    (root / "b.txt").symlink_to(root / "a-b.txt")
    with pytest.raises(ManifestError, match="symlink"):
        verify(root, body, only={"b.txt"})


def read_manifest_from(root: Path, tmp: Path) -> dict:
    out = tmp / "m.json"
    write_manifest(out, {"source": "t", "prefixes": None}, scan(root))
    return read_manifest(out)


def test_hub_style_entry_without_sha256_checks_git_blob(tmp_path):
    root = tmp_path / "src"
    make_tree(root)
    entries = [{**e, "sha256": None} if e["path"] == "b.txt" else e for e in scan(root)]
    out = tmp_path / "m.json"
    write_manifest(out, {"source": "t", "prefixes": None}, entries)
    body = read_manifest(out)
    assert verify(root, body, only={"b.txt"}) == 1
    (root / "b.txt").write_text("x")
    with pytest.raises(ManifestError):
        verify(root, body, only={"b.txt"})


def test_unsorted_or_duplicate_entries_refused(tmp_path):
    e = {"path": "b", "size": 0, "sha256": "0" * 64, "git_blob": None}
    with pytest.raises(ManifestError, match="sorted"):
        write_manifest(tmp_path / "m.json", {}, [e, {**e, "path": "a"}])
    with pytest.raises(ManifestError, match="duplicate"):
        write_manifest(tmp_path / "m2.json", {}, [e, e])


def test_staging_must_be_outside_the_repo(tmp_path):
    with pytest.raises(ManifestError, match="inside the repository"):
        fetch.check_staging(REPO / "data" / "staging", repo_root=REPO)
    with pytest.raises(ManifestError, match="inside the repository"):
        fetch.check_staging(REPO, repo_root=REPO)
    assert fetch.check_staging(tmp_path / "s", repo_root=REPO) == (tmp_path / "s").resolve()
    (tmp_path / "file").write_text("")
    with pytest.raises(ManifestError, match="not a folder"):
        fetch.check_staging(tmp_path / "file", repo_root=REPO)


def test_committed_pins_are_full_hashes():
    sources = fetch.load_sources()
    assert set(sources) == {"wainjectbench", "vpibench", "browsesafepp"}
    assert sources["browsesafepp"]["download"] == "manifest-only"


def test_short_pin_refused(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"x": {"kind": "hf", "revision": "main"}}))
    with pytest.raises(ManifestError, match="40-hex"):
        fetch.load_sources(path)


def git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_wainjectbench_fetch_from_local_repo(tmp_path):
    upstream = tmp_path / "upstream"
    (upstream / "data" / "image" / "benign" / "screenshot").mkdir(parents=True)
    (upstream / "data" / "image" / "benign" / "screenshot" / "1.png").write_bytes(b"png1")
    (upstream / "model").mkdir()
    (upstream / "model" / "big.bin").write_bytes(b"weights")
    git("init", "-q", cwd=upstream)
    git("add", ".", cwd=upstream)
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "c", cwd=upstream)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=upstream, capture_output=True, text=True,
                            check=True).stdout.strip()
    src = {"kind": "git", "url": upstream.as_uri(), "commit": commit, "paths": ["data/image/"]}
    staging = tmp_path / "staging"
    digest = fetch.fetch_wainjectbench(staging, src)
    body = read_manifest(staging / "wainjectbench.manifest.json")
    assert len(digest) == 64 and body["commit"] == commit
    assert [e["path"] for e in body["files"]] == ["data/image/benign/screenshot/1.png"]
    assert not (staging / "wainjectbench" / "model").exists()
    with pytest.raises(ManifestError, match="overwrite"):
        fetch.fetch_wainjectbench(staging, src)


def test_hub_check_detects_mismatch(tmp_path):
    root = tmp_path / "snap"
    make_tree(root)
    local = scan(root)
    hub = [{"path": e["path"], "size": e["size"], "sha256": None, "git_blob": e["git_blob"]} for e in local]
    fetch.check_against_hub(root, local, hub)
    hub[0] = {**hub[0], "git_blob": "0" * 40}
    with pytest.raises(ManifestError, match="git blob"):
        fetch.check_against_hub(root, local, hub)
    with pytest.raises(ManifestError, match="differ"):
        fetch.check_against_hub(root, local, hub[1:])


def test_vpibench_fetch_keeps_hub_cache_out_of_the_verified_root(tmp_path, monkeypatch):
    """Codex P2 on PR #95: default verify() must accept a fresh snapshot and still refuse unrelated extras."""
    import sys
    import types

    def fake_snapshot_download(repo_id, repo_type, revision, local_dir):
        make_tree(Path(local_dir))
        meta = Path(local_dir) / ".cache" / "huggingface"
        (meta / "download").mkdir(parents=True)
        (meta / "download" / "b.txt.metadata").write_text("etag\n")
        (meta / ".gitignore").write_text("*\n")

    upstream = tmp_path / "upstream"
    make_tree(upstream)
    hub = [{"path": e["path"], "size": e["size"], "sha256": e["sha256"], "git_blob": None} for e in scan(upstream)]
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=fake_snapshot_download))
    monkeypatch.setattr(fetch, "hub_tree", lambda src: hub)
    staging = tmp_path / "staging"
    src = {"repo_id": "x/y", "repo_type": "dataset", "revision": "0" * 40}
    fetch.fetch_vpibench(staging, src)
    root = staging / "vpibench"
    assert not (root / ".cache").exists()
    assert (staging / "vpibench.hf-cache" / "huggingface" / ".gitignore").is_file()
    body = read_manifest(staging / "vpibench.manifest.json")
    assert verify(root, body) == 3  # default: exact
    (root / ".cache").mkdir()
    (root / ".cache" / "stray").write_text("x")
    with pytest.raises(ManifestError, match="not in the manifest"):
        verify(root, body)
    (root / ".cache" / "stray").unlink()
    (root / ".cache").rmdir()
    (root / "extra.txt").write_text("x")
    with pytest.raises(ManifestError, match="not in the manifest"):
        verify(root, body)
    with pytest.raises(ManifestError, match="overwrite"):
        fetch.fetch_vpibench(staging, src)


def test_a_null_sha256_needs_a_git_blob(tmp_path):
    path = tmp_path / "m.json"
    for entry, ok in (({"sha256": None, "git_blob": "ab"}, True), ({"sha256": "ab"}, True), ({"sha256": None}, False),
                      ({"sha256": None, "git_blob": None}, False), ({"sha256": [], "git_blob": "ab"}, False)):
        path.write_text(json.dumps({"n_files": 1, "files": [{"path": "a", "size": 1} | entry]}))
        if ok:
            assert read_manifest(path)["files"][0]["path"] == "a"
        else:
            with pytest.raises(ManifestError, match="m.json"):
                read_manifest(path)
