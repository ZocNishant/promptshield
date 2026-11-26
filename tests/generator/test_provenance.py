import os
import subprocess
import time

import pytest

from promptshield.generator.provenance import (
    DirtyTreeError,
    NotAGitRepoError,
    file_sha256,
    git_state,
    templates_sha256,
)


def make_templates(root):
    (root / "sub").mkdir(parents=True)
    (root / "a.html.j2").write_text("A")
    (root / "sub" / "b.html.j2").write_text("B")
    return root


def test_file_sha256(tmp_path):
    p = tmp_path / "f.txt"
    p.write_bytes(b"abc")
    assert file_sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_templates_hash_ignores_mtime(tmp_path):
    root = make_templates(tmp_path / "t")
    before = templates_sha256(root)
    later = time.time() + 1000
    for p in root.rglob("*"):
        os.utime(p, (later, later))
    assert templates_sha256(root) == before
    assert len(before) == 64


def test_templates_hash_changes_on_content_change(tmp_path):
    root = make_templates(tmp_path / "t")
    before = templates_sha256(root)
    (root / "a.html.j2").write_text("A2")
    assert templates_sha256(root) != before


def test_templates_hash_changes_on_rename(tmp_path):
    root = make_templates(tmp_path / "t")
    before = templates_sha256(root)
    (root / "a.html.j2").rename(root / "c.html.j2")
    assert templates_sha256(root) != before


def test_templates_hash_changes_on_new_file(tmp_path):
    root = make_templates(tmp_path / "t")
    before = templates_sha256(root)
    (root / "sub" / "new.html.j2").write_text("")
    assert templates_sha256(root) != before


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com",
                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q")
    (r / ".gitignore").write_text("data/\n")
    (r / "tracked.txt").write_text("one\n")
    git(r, "add", ".")
    git(r, "commit", "-q", "-m", "init")
    return r


def test_git_state_clean(repo):
    state = git_state(repo, allow_dirty=False)
    assert state.dirty is False and len(state.commit) == 40


def test_git_state_refuses_tracked_edit(repo):
    (repo / "tracked.txt").write_text("two\n")
    with pytest.raises(DirtyTreeError, match="tracked.txt"):
        git_state(repo, allow_dirty=False)


def test_git_state_refuses_untracked_file(repo):
    (repo / "new.txt").write_text("x")
    with pytest.raises(DirtyTreeError, match="new.txt"):
        git_state(repo, allow_dirty=False)


def test_git_state_allow_dirty_reports_dirty(repo):
    (repo / "tracked.txt").write_text("two\n")
    (repo / "new.txt").write_text("x")
    assert git_state(repo, allow_dirty=True).dirty is True


def test_git_state_ignores_gitignored_files(repo):
    (repo / "data").mkdir()
    (repo / "data" / "out.png").write_bytes(b"x")
    assert git_state(repo, allow_dirty=False).dirty is False


def test_git_state_outside_repo_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    (tmp_path / "plain").mkdir()
    with pytest.raises(NotAGitRepoError):
        git_state(tmp_path / "plain", allow_dirty=True)
