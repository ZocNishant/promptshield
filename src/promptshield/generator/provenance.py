"""Record exactly what produced a dataset: input hashes and the git state."""

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    return bytes_sha256(Path(path).read_bytes())


def templates_sha256(root: Path) -> str:
    """Hash of a folder: sorted relative POSIX paths, each fed as path, NUL, contents, NUL."""
    root = Path(root)
    digest = hashlib.sha256()
    for path in sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


@dataclass(frozen=True)
class GitState:
    commit: str
    dirty: bool


class DirtyTreeError(RuntimeError):
    """The working tree has uncommitted changes and --allow-dirty wasn't given."""


class NotAGitRepoError(RuntimeError):
    """The generator isn't running inside a git repository with a commit."""


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise NotAGitRepoError(f"{repo} is not a git repository with a commit: {result.stderr.strip()}")
    return result.stdout


def git_state(repo: Path, allow_dirty: bool) -> GitState:
    commit = _git(repo, "rev-parse", "HEAD").strip()
    changes = _git(repo, "status", "--porcelain").splitlines()
    if changes and not allow_dirty:
        shown = "\n  ".join(changes[:10]) + ("\n  ..." if len(changes) > 10 else "")
        raise DirtyTreeError(
            f"working tree has uncommitted changes (commit them, or pass --allow-dirty for a "
            f"development run):\n  {shown}"
        )
    return GitState(commit=commit, dirty=bool(changes))
