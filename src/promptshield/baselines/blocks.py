"""Block labels and the finished-OCR reader for the text baselines (rows 2–5).

Rows 2–5 all read the whole-page OCR cache (``data/ocr/v1/<engine>``). ``load_ocr`` refuses a cache
without a manifest, a manifest for another dataset, and any entry that is missing, malformed, or
whose provenance (engine identity, index, image SHA-256, dataset fingerprint) doesn't match. So a
baseline never scores stale or partial OCR. Every refusal is ``CacheError`` (exit 2).

Block labels (spec "Block labels"): on an injected image, a block with at least half its area inside
the target ``text_bbox`` is positive; one that overlaps it by less than half is dropped from
training; every other block, and every block of a clean image, is negative.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from promptshield.eval.dataset import EvalDataset, EvalImage, verify_inventory
from promptshield.generator.constants import CONTAINERS

from .cache import CacheError, image_hashes_by_index, read_finished
from .ocr import Block, slot_texts, valid_ocr_entry

IDENTITY_KEYS = ("engine", "engine_version", "model_hashes")


def _overlap(a, b) -> int:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))


def block_label(block_bbox, target_text_bbox, has_injection: bool) -> Literal[1, 0] | None:
    """Plain words: 1 if the block is mostly (≥ 50% of its area) inside the injected target text;
    None (drop it) if it only partly overlaps that text; 0 otherwise, and always 0 on a clean image."""
    if not has_injection:
        return 0
    area = block_bbox[2] * block_bbox[3]
    if area <= 0:
        return 0
    overlap = _overlap(block_bbox, target_text_bbox)
    if 2 * overlap >= area:
        return 1
    return None if overlap > 0 else 0


def image_score_max(block_scores: Sequence[float], empty_score: float) -> float:
    """Plain words: an image scores as its most suspicious block; a page with no blocks gets the
    model's score for the empty string (keyword rules: 0)."""
    return max(block_scores) if len(block_scores) else empty_score


@dataclass(frozen=True)
class OcrView:
    """The finished, verified OCR of one dataset: page blocks per image index.

    ``entries_sha256`` is a digest of every verified entry's exact bytes, in index order (one line
    ``NNNNN.json <sha256>`` per entry). The manifest hash alone doesn't change when an entry's text
    or boxes do, so every OCR baseline puts this digest in its frozen configuration as well.
    """

    manifest: dict
    manifest_sha256: str
    entries_sha256: str
    _blocks: dict[int, list[Block]] = field(repr=False)
    _images: dict[int, EvalImage] = field(repr=False)

    def page_blocks(self, index: int) -> list[Block]:
        return list(self._blocks[index])

    def slot_texts(self, index: int) -> list[str]:
        """Plain words: the 4 slots' text, read from the page blocks, in ``CONTAINERS`` order."""
        slots = sorted(self._images[index].slots, key=lambda s: CONTAINERS.index(s["container"]))
        return [s["text"] for s in slot_texts(self._blocks[index], slots)]

    def empty_pages(self, images: Sequence[EvalImage]) -> int:
        """Plain words: how many of these images have no OCR block at all (reported per split)."""
        return sum(1 for image in images if not self._blocks[image.index])


def _read_entry(folder: Path, index: int) -> tuple[dict, bytes]:
    """The parsed entry and the exact bytes it was parsed from (read once)."""
    path = folder / f"{index:05d}.json"
    if path.is_symlink() or not path.is_file():
        raise CacheError(f"{path} is missing: the OCR cache has no entry for index {index}")
    raw = path.read_bytes()
    try:
        entry = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CacheError(f"{path}: malformed JSON: {exc}") from None
    if not isinstance(entry, dict):
        raise CacheError(f"{path}: not a JSON object")
    return entry, raw


def load_ocr(cache_folder: Path, dataset: EvalDataset, inventory_root: Path) -> OcrView:
    """Plain words: read a finished OCR cache for ``dataset``, checking every entry against the
    manifest's engine identity, the verified image hashes and the dataset fingerprint."""
    folder = Path(cache_folder)
    manifest, manifest_sha = read_finished(folder)
    if manifest.get("dataset_manifest_sha256") != dataset.fingerprint:
        raise CacheError(f"{folder}: OCR cache dataset fingerprint {manifest.get('dataset_manifest_sha256')} "
                         f"differs from this dataset's {dataset.fingerprint}")
    missing_keys = [k for k in IDENTITY_KEYS if k not in manifest]
    if missing_keys:
        raise CacheError(f"{folder / 'manifest.json'}: missing {', '.join(missing_keys)}")
    hashes = image_hashes_by_index(verify_inventory(dataset.root, inventory_root))
    blocks: dict[int, list[Block]] = {}
    digest = hashlib.sha256()
    for image in sorted(dataset.images, key=lambda i: i.index):
        entry, raw = _read_entry(folder, image.index)
        expected = {**{k: manifest[k] for k in IDENTITY_KEYS}, "index": image.index,
                    "image_sha256": hashes[image.index], "dataset_manifest_sha256": dataset.fingerprint}
        wrong = [k for k, v in expected.items() if entry.get(k) != v]
        if wrong:
            raise CacheError(f"{folder / f'{image.index:05d}.json'}: {', '.join(wrong)} differ from the current "
                             f"dataset and OCR manifest; re-run OCR")
        if not valid_ocr_entry(entry):
            raise CacheError(f"{folder / f'{image.index:05d}.json'}: malformed page_blocks")
        blocks[image.index] = [Block(b["text"], tuple(b["bbox"]), float(b["conf"])) for b in entry["page_blocks"]]
        digest.update(f"{image.index:05d}.json {hashlib.sha256(raw).hexdigest()}\n".encode("ascii"))
    return OcrView(manifest=manifest, manifest_sha256=manifest_sha, entries_sha256=digest.hexdigest(),
                   _blocks=blocks, _images={i.index: i for i in dataset.images})


def training_blocks(view: OcrView, images: Sequence[EvalImage]) -> tuple[list[str], list[int], list[str]]:
    """Plain words: every labelled block of these images: (texts, labels 1/0, attack-cluster groups),
    with partly-overlapping blocks of injected images left out."""
    texts, labels, groups = [], [], []
    for image in images:
        for block in view.page_blocks(image.index):
            label = block_label(block.bbox, image.target_text_bbox, image.has_injection)
            if label is None:
                continue
            texts.append(block.text)
            labels.append(label)
            groups.append(image.attack_cluster_id)
    return texts, labels, groups
