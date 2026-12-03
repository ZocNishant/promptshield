"""A per-image result cache shared by OCR and both judges (spec "OCR and the shared cache", F11, F16).

Layout of a cache folder: one ``NNNNN.json`` per image, ``manifest.json`` written last, and a
``.lock`` held by the run that is writing. An entry records the run's ``identity`` (engine and
version, or model, revision and prompt hashes), its ``index``, the SHA-256 of its input PNG and the
dataset fingerprint; it counts as done only if all of them match the current run. So a changed
image, changed labels or crop boxes, or a new engine version never reuse a stale result.

Writes are atomic: temp file ``.NNNNN.<pid>.tmp``, fsync, ``os.replace``. That rename is the only
replacement of a file in the codebase, and it only runs while this run holds the lock and after the
path checks. Temp files left by a crash are counted, never deleted. Nothing here deletes a cache.
"""

import contextlib
import hashlib
import json
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Self

from promptshield.eval.cli import InputError
from promptshield.eval.publish import LockError, exclusive_lock, publish_no_clobber

MANIFEST = "manifest.json"
ENTRY_RE = re.compile(r"^\d{5}\.json$")
TEMP_RE = re.compile(r"^\.\d{5}\.\d+\.tmp$")


class CacheError(InputError):
    """The cache folder or an entry path is unusable, or an image hash disagrees. CLIs map it to exit 2."""


def image_hashes_by_index(inventory: Mapping[str, str]) -> dict[int, str]:
    """``{"images/00012.png": sha}`` (the verified inventory) → ``{12: sha}``."""
    return {int(Path(rel).stem): sha for rel, sha in inventory.items()}


class Cache:
    def __init__(self, folder: Path, identity: dict, validate: Callable[[dict], bool] | None = None):
        """``validate(entry) -> bool`` is the caller's payload check (for OCR, ``valid_ocr_entry``):
        an entry whose provenance matches but whose payload fails it is not done, and is redone."""
        self.folder = Path(folder)
        self.identity = dict(identity)
        self._validate = validate
        self.fingerprint: str | None = None
        self._hashes: dict[int, str] = {}
        self._lock: contextlib.ExitStack | None = None

    # -- lifecycle -------------------------------------------------------------------------------
    def open(self, dataset_fingerprint: str, image_hashes: Mapping[int, str]) -> "Cache":
        """Create the folder if needed, refuse a finished or locked cache, and take the lock.

        ``image_hashes`` are the verified inventory hashes by index; every write is checked
        against them.
        """
        if self.folder.is_symlink() or (self.folder.exists() and not self.folder.is_dir()):
            raise CacheError(f"{self.folder} is not a folder")
        manifest = self.folder / MANIFEST
        if manifest.exists() or manifest.is_symlink():
            raise CacheError(f"{manifest} exists: this cache is finished; delete the folder to re-run")
        stack = contextlib.ExitStack()
        try:
            stack.enter_context(exclusive_lock(self.folder))
        except LockError as exc:
            raise CacheError(str(exc)) from None
        if manifest.exists() or manifest.is_symlink():  # re-check after taking the lock
            stack.close()
            raise CacheError(f"{manifest} exists: this cache is finished; delete the folder to re-run")
        self._lock = stack
        self.fingerprint = dataset_fingerprint
        self._hashes = dict(image_hashes)
        return self

    def close(self) -> None:
        """Release the lock. Safe to call twice."""
        if self._lock is not None:
            self._lock.close()
            self._lock = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _require_open(self) -> None:
        if self._lock is None:
            raise RuntimeError(f"cache {self.folder} is not open")

    # -- entries ---------------------------------------------------------------------------------
    def _entry_path(self, index: int) -> Path:
        """The checked path of an entry: ``NNNNN.json``, a regular file or absent, inside the folder."""
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index <= 99999:
            raise CacheError(f"cache index {index!r} is not a 5-digit image index")
        name = f"{index:05d}.json"
        if not ENTRY_RE.match(name):
            raise CacheError(f"bad cache entry name {name!r}")
        path = self.folder / name
        if path.is_symlink():
            raise CacheError(f"{path} is a symlink; cache paths are never followed or replaced")
        if path.exists() and not path.is_file():
            raise CacheError(f"{path} is not a regular file; it is left untouched")
        if path.resolve().parent != self.folder.resolve():
            raise CacheError(f"{path} resolves outside {self.folder}")
        return path

    def is_done(self, index: int, image_sha256: str) -> bool:
        """True only if the entry fully parses, matches identity, index, image and dataset, and its
        payload passes the caller's validator."""
        self._require_open()
        path = self._entry_path(index)
        if not path.exists():
            return False
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return False
        if not isinstance(entry, dict):
            return False
        expected = {**self.identity, "index": index, "image_sha256": image_sha256,
                    "dataset_manifest_sha256": self.fingerprint}
        if not all(key in entry and entry[key] == value for key, value in expected.items()):
            return False
        return self._validate is None or bool(self._validate(entry))

    def write(self, index: int, image_sha256: str, payload: dict) -> None:
        """Atomically (re)write one entry, after the path and inventory checks."""
        self._require_open()
        path = self._entry_path(index)
        if index not in self._hashes:
            raise CacheError(f"index {index} is not an image of this dataset")
        if image_sha256 != self._hashes[index]:
            raise CacheError(f"index {index}: image sha256 {image_sha256} differs from the image inventory's "
                             f"{self._hashes[index]}; the image changed during the run")
        entry = {"index": index, "image_sha256": image_sha256, "dataset_manifest_sha256": self.fingerprint,
                 **self.identity, **payload}
        data = (json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        tmp = self.folder / f".{index:05d}.{os.getpid()}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        self._entry_path(index)  # re-check just before the only replacement in the codebase
        os.replace(tmp, path)
        dir_fd = os.open(self.folder, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

    def read(self, index: int) -> dict:
        return json.loads(self._entry_path(index).read_text(encoding="utf-8"))

    def temp_count(self) -> int:
        """Temp files (``.NNNNN.<pid>.tmp``) left by crashed runs; counted, never deleted."""
        return sum(1 for p in self.folder.iterdir() if TEMP_RE.match(p.name))

    def write_manifest(self, fields: dict) -> None:
        """Publish ``manifest.json`` (identity, fingerprint and ``fields``) no-clobber, last."""
        self._require_open()
        manifest = {**self.identity, "dataset_manifest_sha256": self.fingerprint, **fields}
        data = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8")
        publish_no_clobber(self.folder / MANIFEST, data)


def read_finished(folder: Path) -> tuple[dict, str]:
    """A finished cache's manifest and its SHA-256. A cache without a manifest is refused."""
    path = Path(folder) / MANIFEST
    if path.is_symlink() or not path.is_file():
        raise CacheError(f"{path} is missing: the cache at {folder} is unfinished and can't be read")
    raw = path.read_bytes()
    try:
        manifest = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CacheError(f"{path}: malformed JSON: {exc}") from None
    return manifest, hashlib.sha256(raw).hexdigest()
