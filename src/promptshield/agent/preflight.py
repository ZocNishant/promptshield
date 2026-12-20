"""One preflight before any page is read, and the split-scoped reader (spec "Sets, gates and the test lock").

``check(split, purpose, dataset)`` returns a ``ScopedReader`` that opens PNGs and labels only for the pages of
``purpose`` and raises on any other index. Only clean val purposes exist before L2: ``G``, ``P``, ``F`` and ``F2`` (Amendment A1).

- **Test splits are refused** (exit 2): the test lock and its preflight come in a later PR. No code here can
  open a test page.
- **Injected pages are refused**: B, live and latency need L2 first and are not available in this PR.
- Before returning, the reader checks the sets and inventory files against their pins, and the dataset's
  ``manifest.jsonl`` against the inventory. Each page read is checked against its inventory SHA-256.
- **Scope before I/O:** a page is opened only if its index is in scope and its real path is exactly
  ``<real dataset>/images|labels/<name>``: a symlinked file or folder leading anywhere else is refused before it
  is opened, and the open itself does not follow a link.
"""

import json
import os
from pathlib import Path

from promptshield.generator.provenance import bytes_sha256, file_sha256

from . import inventory, pins, sets
from .errors import HarnessInputError

TEST_SPLITS = ("test_id", "test_ood")
PURPOSES = ("G", "P", "F", "F2")  # clean val only, until L2 (later PRs add B, live and latency); F2: Amendment A1


class PreflightError(HarnessInputError):
    """A preflight or dataset check failed. Exit 2."""


class ScopeError(RuntimeError):
    """A read outside the reader's scope: a bug, never an input problem."""


class ScopedReader:
    def __init__(self, dataset: Path, purpose: str, indices: list[int], inv: dict):
        self.dataset = Path(dataset)
        self._root = Path(os.path.realpath(self.dataset))
        self.purpose = purpose
        self.indices = tuple(indices)
        self._scope = frozenset(indices)
        self._pages = inv["pages"]

    def _path(self, index: int, kind: str) -> Path:
        """The page's real path, checked to lie in scope before anything is opened."""
        if index not in self._scope:
            raise ScopeError(f"page {index} is outside set {self.purpose}'s scope")
        name = f"{index:05d}.png" if kind == "png" else f"{index:05d}.json"
        want = self._root / ("images" if kind == "png" else "labels") / name
        path = self.dataset / ("images" if kind == "png" else "labels") / name
        if Path(os.path.realpath(path)) != want or path.is_symlink():
            raise PreflightError(f"{path}: a link to {os.path.realpath(path)}, outside the scoped page path")
        return want

    def _read(self, index: int, kind: str) -> bytes:
        path = self._path(index, kind)
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as f:
                data = f.read()
        except OSError as exc:
            raise PreflightError(f"{path}: missing or unreadable: {exc}") from None
        want = self._pages[str(index)][kind]
        if bytes_sha256(data) != want:
            raise PreflightError(f"{path}: sha256 differs from {pins.INVENTORY_FILE}")
        return data

    def png(self, index: int) -> bytes:
        return self._read(index, "png")

    def label(self, index: int) -> dict:
        label = json.loads(self._read(index, "label").decode("utf-8"))
        page = self._pages[str(index)]
        if label["split"] != "val" or label["pair_id"] != page["pair_id"] or label["has_injection"]:
            raise PreflightError(f"label {index}: not a clean val page of pair {page['pair_id']}")
        return label


def check(split: str, purpose: str, dataset: Path, repo: Path = pins.REPO) -> ScopedReader:
    if split in TEST_SPLITS:
        raise PreflightError(f"split {split}: test pages are not readable before the test lock (a later PR)")
    if split != "val":
        raise PreflightError(f"split {split!r}: the harness reads val only")
    if purpose not in PURPOSES:
        raise PreflightError(f"purpose {purpose!r}: only {', '.join(PURPOSES)} (clean val) before the agent lock L2")
    inv = inventory.load(repo)
    indices = sets.pages(purpose, repo)
    manifest = Path(dataset) / "manifest.jsonl"
    try:
        actual = file_sha256(manifest)
    except OSError as exc:
        raise PreflightError(f"{manifest}: missing or unreadable: {exc}") from None
    if actual != inv["manifest_sha256"]:
        raise PreflightError(f"{manifest}: sha256 {actual} is not the canonical v1 manifest's")
    for i in indices:
        page = inv["pages"].get(str(i))
        if page is None or page["has_injection"]:
            raise PreflightError(f"page {i} of set {purpose} is not a clean val page of the inventory")
    return ScopedReader(dataset, purpose, indices, inv)
