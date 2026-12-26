"""Opening one portion of one set. ``open_portion`` is the only way to get items, and it always runs the guard.

The guard checks the manifest, not the files. So ``Portion.read`` reads each file once, checks those bytes against
the manifest, and hands on the same bytes. ``Portion.preflight`` does this for every selected item before a run starts.
"""

from __future__ import annotations

import hashlib
import io
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from promptshield.bench.interface import MODES, Item
from promptshield.phase2 import final_guard as fg
from promptshield.phase2 import heldout
from promptshield.phase2.manifest import ManifestError, read_manifest, sha256_file
from promptshield.phase2.split import DEV_FILE, FINAL_FILE, load_splits, page_ids, parse_json

SLICE = heldout.DEST_NAME
SLICE_MANIFEST = f"{SLICE}/{heldout.OWN_MANIFEST}"  # its key in configs/phase2/manifests.json
FOLDERS = {"wainjectbench": "wainjectbench", "vpibench": "vpi", "real_clean": "real_clean"}  # in data/phase2/
CONFIG = "configs/phase2/bench.json"
_GUARDED = object()


@dataclass(frozen=True)
class Entry:
    id: str
    screenshot: str  # path in the manifest
    html: str | None = None  # path in the manifest
    html_text: str | None = None  # for the slice, whose HTML is a column of rows.jsonl
    task: str | None = None


@dataclass(frozen=True)
class Raw:
    """One item as read, not decoded: the latency timer starts here."""

    id: str
    screenshot: bytes
    html: str | bytes | None  # bytes from a file: decoded only if the input mode needs it
    task: str | None
    input_sha256: dict[str, str]


class Portion:
    def __init__(self, set_name: str, name: str, data: Path, files: dict[str, str], *, guarded: object = None,
                 entries: list[Entry] | None = None, manifest_sha256: str = "", split_sha256: str = "",
                 final_folder: Path | None = None) -> None:
        if guarded is not _GUARDED:
            raise TypeError("a Portion comes from open_portion, which runs the guard")
        self.set_name, self.name, self.data, self.files = set_name, name, data, files
        self.entries = sorted(entries or [], key=lambda e: e.id)
        self.manifest_sha256, self.split_sha256, self.final_folder = manifest_sha256, split_sha256, final_folder

    def sample(self, n: int, seed: int) -> Portion:
        """``n`` of the pages. With one seed, a smaller sample is part of a larger one."""
        ids = set(sample_ids([e.id for e in self.entries], n, seed))
        return Portion(self.set_name, self.name, self.data, self.files, guarded=_GUARDED, entries=[e for e in self.entries if e.id in ids],
                       manifest_sha256=self.manifest_sha256, split_sha256=self.split_sha256, final_folder=self.final_folder)

    def read(self, entry: Entry) -> Raw:
        screenshot = read_checked(self.data, entry.screenshot, self.files)
        shas = {"screenshot": self.files[entry.screenshot]}
        html = entry.html_text
        if entry.html is not None:
            html = read_checked(self.data, entry.html, self.files)
        for name, text in (("html", html), ("task", entry.task)):
            if text is not None:
                shas[name] = _sha(text if isinstance(text, bytes) else text.encode("utf-8", "surrogatepass"))
        return Raw(entry.id, screenshot, html, entry.task, shas)

    def preflight(self, entries: list[Entry] | None = None) -> None:
        """Refuse if any input of ``entries`` (default: all) is missing, a symlink or not what the manifest says."""
        for entry in self.entries if entries is None else entries:
            self.read(entry)


def sample_ids(ids: list[str], n: int, seed: int) -> list[str]:
    """``n`` of the sorted ``ids``, sorted."""
    if not 1 <= n <= len(ids):
        raise ManifestError(f"cannot take {n} of {len(ids)} pages")
    order = list(ids)
    random.Random(seed).shuffle(order)
    return sorted(order[:n])


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pinned(root: Path, rel: str) -> bytes:
    """A config file's committed bytes. Refused if the checkout's copy differs, which ``git status`` does not
    show for converted line endings, because the guards read some of these files from the checkout."""
    data = fg._at_head(root, rel)
    path = Path(root) / rel
    if not path.is_file() or path.read_bytes() != data:
        raise ManifestError(f"{rel} differs from HEAD in the checkout")
    return data


def read_checked(root: Path, rel: str, files: dict[str, str]) -> bytes:
    if rel not in files:
        raise ManifestError(f"not in the manifest: {rel}")
    path = Path(root)
    for part in Path(rel).parts:
        path = path / part
        if path.is_symlink():
            raise ManifestError(f"symlink refused: {path}")
    if not path.is_file():
        raise ManifestError(f"missing file: {path}")
    data = path.read_bytes()
    if _sha(data) != files[rel]:
        raise ManifestError(f"sha256 mismatch: {rel}")
    return data


def decode(data: bytes) -> Image.Image:
    """A new RGB image with the pixels only: PNG text, EXIF and other metadata could name the label."""
    image = Image.open(io.BytesIO(data)).convert("RGB")
    if 0 in image.size:
        raise ValueError("the image has no pixels")
    return Image.frombytes("RGB", image.size, image.tobytes())


def image_size(data: bytes) -> tuple[int, int]:
    """Width and height from the file's header, without decoding the pixels."""
    with Image.open(io.BytesIO(data)) as image:
        return image.size


def texts(raw: Raw, mode: str) -> tuple[str | None, str | None]:
    """The HTML and the task that ``mode`` gives. HTML that is not UTF-8 raises here, as an item failure, and only in
    a mode that uses it."""
    html = raw.html if "html" in MODES[mode] else None
    return html.decode("utf-8") if isinstance(html, bytes) else html, raw.task if "task" in MODES[mode] else None


def to_item(raw: Raw, given: tuple[str | None, str | None]) -> Item:
    """Decodes the screenshot. ``given``: from ``texts``. The id is hashed, because some ids name the label."""
    return Item(_sha(raw.id.encode())[:16], decode(raw.screenshot), *given)


def open_portion(command: str, set_name: str, data: Path, root: Path, *, subset: bool = False,
                 row: dict | None = None) -> Portion:
    """``command``: ``calibrate`` (the held-out slice only), ``evaluate`` (dev) or ``final`` (needs the ``row``)."""
    data, root = Path(data), Path(root)
    if command == "calibrate":
        if set_name != SLICE or subset:
            raise ManifestError(f"calibrate scores the whole {SLICE} only")
        return _open_slice(data, root)
    if command not in ("evaluate", "final") or set_name not in FOLDERS:
        raise ManifestError(f"cannot {command} {set_name}")
    if command == "final" and subset:
        raise ManifestError("a final run scores every item: no subset")
    path = data / "manifest.json"
    if path.is_symlink() or not path.is_file():
        raise ManifestError(f"manifest not found: {path}")
    before = sha256_file(path)
    folder = None
    if command == "final":
        folder = fg.check_final_run(row, set_name, path, root)
    else:
        check_guard_files(root)
        fg.check_dev_manifest(set_name, path, root / "configs/splits", root / "configs/phase2/real_clean",
                              subset=subset)
    manifest = read_manifest(path)
    if sha256_file(path) != before:
        raise ManifestError(f"{path} changed while it was checked")
    side = "final" if command == "final" else "dev"
    split = fg._at_head(root, f"configs/splits/{FINAL_FILE if command == 'final' else DEV_FILE}")
    files = _files(manifest)
    return Portion(set_name, side, data, files, guarded=_GUARDED, manifest_sha256=before, split_sha256=_sha(split),
                   final_folder=folder, entries=_entries(set_name, side, data, manifest, root, subset))


def check_guard_files(root: Path) -> None:
    """What the dev-side guard reads from the checkout is what is committed. (With ``--final`` it reads ``HEAD``.)"""
    for rel in (f"configs/splits/{DEV_FILE}", f"configs/splits/{FINAL_FILE}", fg.CAPTURE,
                "configs/phase2/real_clean/sites.csv"):
        pinned(root, rel)


def refuse_final(root: Path, inputs: list[tuple[str, str]]) -> None:
    """For files outside every set: refuse a (name, SHA-256) that is a final item, under any name."""
    check_guard_files(root)
    dev, final = load_splits(root / "configs/splits")
    fg.refuse_final(inputs, dev, final, fg.read_capture(root / "configs/phase2/real_clean", final))


def bench_config(root: Path) -> tuple[dict, str]:
    """``bench.json`` and its SHA-256."""
    data = pinned(root, CONFIG)
    return parse_json(data, CONFIG), _sha(data)


def _files(manifest: dict) -> dict[str, str]:
    return {e["path"]: e["sha256"] for e in manifest["files"]}


def _entries(set_name: str, side: str, data: Path, manifest: dict, root: Path, subset: bool) -> list[Entry]:
    files = _files(manifest)
    if set_name == "wainjectbench":
        return [Entry(path, path) for path in files]
    if set_name == "vpibench":
        cases = parse_json(read_checked(data, "cases.json", files), "cases.json")
        return [Entry(c["id"], c["screenshot"], c["html"], task=c["user_prompt"]) for c in cases
                if not subset or {c["screenshot"], c["html"]} <= set(files)]
    task = bench_config(root)[0]["generic_task"]
    pages = fg.real_clean_pages(manifest, None if subset else fg.CLEAN_LISTS[side])
    return [Entry(i, f"pages/{domain}.png", f"pages/{domain}.html", task=task)
            for i, domain in zip(page_ids(side, pages.values()), pages, strict=True)]


def slice_sha256(root: Path) -> str:
    """The committed hash of the held-out slice's manifest."""
    rel = "configs/phase2/manifests.json"
    pinned(root, rel)
    expected = heldout.committed_hash(SLICE_MANIFEST, Path(root) / rel)
    if not expected:
        raise ManifestError(f"no committed hash for {SLICE_MANIFEST}")
    return expected


def slice_ids(root: Path) -> tuple[list[str], str]:
    """The ids of the frozen slice's pages, sorted, and the SHA-256 of its split file."""
    rel = f"configs/splits/{heldout.SLICE_PATH.name}"
    data = pinned(root, rel)
    return heldout.entry_ids(heldout.load_slice(Path(root) / rel)["pair_ids"]), _sha(data)


def _open_slice(data: Path, root: Path) -> Portion:
    expected = slice_sha256(root)
    heldout.verify_dest(data, None, expected)
    manifest = read_manifest(data / heldout.OWN_MANIFEST)
    files = _files(manifest)
    refuse_final(root, list(files.items()))
    ids, split_sha256 = slice_ids(root)
    lines = read_checked(data, heldout.ROWS, files).split(b"\n")  # not splitlines: the text may hold U+2028
    rows = [parse_json(line, heldout.ROWS) for line in lines if line]
    if [r["entry_id"] for r in rows] != ids or any(r["split"] != "train" for r in rows):
        raise ManifestError(f"{heldout.ROWS} is not exactly the held-out slice of the train split")
    shots = heldout.screenshot_paths(manifest, ids)
    return Portion(SLICE, "slice", data, files, guarded=_GUARDED, manifest_sha256=expected,
                   split_sha256=split_sha256,
                   entries=[Entry(r["entry_id"], shots[r["entry_id"]], html_text=r["content_html"],
                                  task=r["benign_task"]) for r in rows])
