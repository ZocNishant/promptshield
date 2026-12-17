"""Load a frozen v1 dataset for evaluation, with its fingerprint and verified image inventory.

The **fingerprint** (stored as ``dataset_manifest_sha256`` everywhere) is the SHA-256 of this text:
``manifest.jsonl <sha256>\\n`` and then, for every manifest line in index order,
``labels/NNNNN.json <sha256>\\n`` and ``images/NNNNN.png <sha256>\\n``. Equal fingerprints mean
byte-identical manifest, labels (so crop boxes) and images (plan decision 1).

The **image inventory** records every image's SHA-256 the first time a dataset is loaded, in
``<inventory_root>/<sha256 of the manifest and label lines>/image_inventory.json``, with a sidecar
holding the inventory's own hash. Every later load rehashes every image in full and refuses any
difference. There is deliberately no way to skip this.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from promptshield.generator.phrases import PhraseFileError, load_attack_phrases, load_benign_phrases
from promptshield.generator.provenance import bytes_sha256, file_sha256
from promptshield.generator.splitfile import SplitFileError, read_split_file

from .publish import publish_no_clobber

EVAL_SPLITS: tuple[str, ...] = ("val", "test_id", "test_ood")
ALL_SPLITS: tuple[str, ...] = ("train", *EVAL_SPLITS)
INJECTIONS_FILE = "configs/injections_v1.txt"
BENIGN_FILE = "configs/benign_v1.txt"
SPLIT_FILE = "configs/splits/v1.json"
INVENTORY_ROOT = "data/fingerprints"
INVENTORY_NAME = "image_inventory.json"
LABEL_FIELDS = ("pair_id", "has_injection", "split", "attack_phrase_id", "benign_phrase_id", "attack_cluster_id",
                "template", "container", "style", "target_text_bbox", "slots")


class DatasetError(ValueError):
    """The dataset, split file, phrase files or image inventory failed a check. CLIs map it to exit 2."""


@dataclass(frozen=True)
class EvalImage:
    index: int
    pair_id: int
    split: str
    has_injection: bool
    family: str  # the attack phrase's family, on both images of a pair
    attack_phrase_id: str
    benign_phrase_id: str
    attack_cluster_id: str
    benign_cluster_id: str
    attack_source: str
    benign_source: str
    template: str
    container: str
    look: str
    target_text_bbox: tuple[int, int, int, int]
    slots: tuple[dict, ...]
    image_path: Path


@dataclass(frozen=True)
class EvalDataset:
    root: Path
    fingerprint: str
    split_file_sha256: str
    images: tuple[EvalImage, ...]
    phrases: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)

    def split(self, name: str) -> list[EvalImage]:
        """The images of one split, in index order."""
        return [image for image in self.images if image.split == name]

    def phrase_text(self, phrase_id: str) -> str:
        """The text of an attack or benign phrase, by its id (``injections_v1:12``)."""
        try:
            return self.phrases[phrase_id]
        except KeyError:
            raise DatasetError(f"unknown phrase id {phrase_id!r}") from None


def _read_manifest(root: Path) -> list[dict]:
    """The manifest's records, checked to be indices 0..n-1 in order with image and label paths.

    Plain words: refuse a folder that is missing, a file, or has no readable ``manifest.jsonl``.
    """
    root = Path(root)
    if not root.exists():
        raise DatasetError(f"{root}: dataset folder is missing")
    if not root.is_dir():
        raise DatasetError(f"{root}: not a folder")
    path = root / "manifest.jsonl"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise DatasetError(f"{path}: missing; {root} is not a v1 dataset") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise DatasetError(f"{path}: unreadable: {exc}") from None
    records = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path}:{line_no}: malformed JSON: {exc}") from None
        if not isinstance(record, dict) or not all(k in record for k in ("index", "image", "label", "split")):
            raise DatasetError(f"{path}:{line_no}: not a v1 manifest line (needs index, image, label, split)")
        if record["index"] != len(records):
            raise DatasetError(f"{path}:{line_no}: index {record['index']!r}, expected {len(records)}")
        records.append(record)
    if not records:
        raise DatasetError(f"{path}: empty manifest")
    return records


def _file_hash(root: Path, rel: str) -> str:
    try:
        return file_sha256(root / rel)
    except OSError as exc:
        raise DatasetError(f"{root / rel}: unreadable: {exc}") from None


def _manifest_and_label_lines(root: Path, records: list[dict]) -> tuple[str, list[str]]:
    """The fingerprint's first line and one ``labels/NNNNN.json <sha256>`` line per record."""
    head = f"manifest.jsonl {file_sha256(root / 'manifest.jsonl')}\n"
    return head, [f"{r['label']} {_file_hash(root, r['label'])}\n" for r in records]


def _hash_images(root: Path, records: list[dict]) -> dict[str, str]:
    """Plain words: read every image in full and hash it. No size or mtime shortcut."""
    return {r["image"]: _file_hash(root, r["image"]) for r in records}


def _inventory_bytes(hashes: dict[str, str]) -> bytes:
    return (json.dumps(hashes, sort_keys=True, indent=1) + "\n").encode("utf-8")


def _verify(root: Path, inventory_root: Path, records: list[dict], key: str) -> dict[str, str]:
    """Check (or record, the first time) the image inventory; return the verified image hashes."""
    folder = Path(inventory_root) / key
    inventory = folder / INVENTORY_NAME
    sidecar = folder / f"{INVENTORY_NAME}.sha256"
    hashes = _hash_images(root, records)
    if not inventory.exists() and not inventory.is_symlink():
        if sidecar.exists() or sidecar.is_symlink():
            raise DatasetError(f"{sidecar} exists without {inventory}; delete {folder} to re-record the inventory")
        payload = _inventory_bytes(hashes)
        try:
            publish_no_clobber(inventory, payload)
            publish_no_clobber(sidecar, (bytes_sha256(payload) + "\n").encode("ascii"))
        except FileExistsError as exc:
            raise DatasetError(f"image inventory appeared while recording it: {exc}") from None
        return hashes
    try:
        raw = inventory.read_bytes()
    except OSError as exc:
        raise DatasetError(f"{inventory}: unreadable: {exc}") from None
    try:
        recorded_sidecar = sidecar.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        raise DatasetError(f"{sidecar}: missing or unreadable; the inventory's own sha256 can't be checked. "
                           f"Delete {folder} to re-record the inventory") from None
    if bytes_sha256(raw) != recorded_sidecar:
        raise DatasetError(f"{inventory}: its sha256 {bytes_sha256(raw)} differs from the sidecar's "
                           f"{recorded_sidecar}; the inventory was changed. Delete {folder} to re-record it")
    try:
        recorded = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DatasetError(f"{inventory}: malformed JSON: {exc}") from None
    if not isinstance(recorded, dict) or set(recorded) != set(hashes):
        raise DatasetError(f"{inventory}: lists different images from the manifest")
    changed = [rel for rel in hashes if hashes[rel] != recorded[rel]]
    if changed:
        rel = changed[0]
        raise DatasetError(f"{root / rel}: sha256 {hashes[rel]} differs from the image inventory's {recorded[rel]} "
                           f"({len(changed)} image(s) changed); delete {folder} to re-record the inventory")
    return hashes


def _fingerprint(root: Path, inventory_root: Path) -> tuple[str, list[dict]]:
    root = Path(root)
    records = _read_manifest(root)
    head, label_lines = _manifest_and_label_lines(root, records)
    key = bytes_sha256((head + "".join(label_lines)).encode("utf-8"))
    hashes = _verify(root, inventory_root, records, key)
    text = head + "".join(label + f"{r['image']} {hashes[r['image']]}\n" for r, label in zip(records, label_lines))
    return bytes_sha256(text.encode("utf-8")), records


def verify_inventory(root: Path, inventory_root: Path = Path(INVENTORY_ROOT)) -> dict[str, str]:
    """Plain words: hash every image in full and compare with the recorded inventory.

    The first time a dataset (identified by its manifest and labels) is seen, the hashes are
    recorded instead. Any difference, or a tampered inventory, is a DatasetError naming the file.
    Returns ``{"images/NNNNN.png": sha256}``.
    """
    records = _read_manifest(Path(root))
    head, label_lines = _manifest_and_label_lines(Path(root), records)
    key = bytes_sha256((head + "".join(label_lines)).encode("utf-8"))
    return _verify(Path(root), inventory_root, records, key)


def dataset_fingerprint(root: Path, inventory_root: Path = Path(INVENTORY_ROOT)) -> str:
    """Plain words: one hash that changes if any byte of the manifest, a label or an image changes.

    It always verifies every image against the inventory first (see ``verify_inventory``).
    """
    return _fingerprint(root, inventory_root)[0]


def _load_label(root: Path, record: dict, raw: bytes | None = None) -> dict:
    """Plain words: read (or, given ``raw``, parse) one label file and check it against its manifest line."""
    path = root / record["label"]
    try:
        label = json.loads(path.read_text(encoding="utf-8") if raw is None else raw.decode("utf-8"))
    except FileNotFoundError:
        raise DatasetError(f"{path}: missing") from None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetError(f"{path}: unreadable: {exc}") from None
    if not isinstance(label, dict):
        raise DatasetError(f"{path}: not a JSON object")
    missing = [f for f in LABEL_FIELDS if f not in label]
    if missing:
        raise DatasetError(f"{path}: not a v1 label, missing {', '.join(missing)}")
    for key in ("pair_id", "has_injection", "split"):
        if key in record and record[key] != label[key]:
            raise DatasetError(f"{path}: {key} {label[key]!r} differs from the manifest's {record[key]!r}")
    return label


def _phrase_files(repo: Path, split: dict) -> tuple[dict, dict]:
    """Attack and benign phrases by id, after checking both files' hashes against the split file."""
    files = {"injections_sha256": repo / INJECTIONS_FILE, "benign_sha256": repo / BENIGN_FILE}
    for key, path in files.items():
        try:
            actual = file_sha256(path)
        except OSError as exc:
            raise DatasetError(f"{path}: unreadable: {exc}") from None
        if actual != split[key]:
            raise DatasetError(f"{path}: sha256 {actual} differs from the split file's {key} {split[key]}")
    try:
        attacks = {p.id: p for family in load_attack_phrases(files["injections_sha256"]).values() for p in family}
        benign = {p.id: p for p in load_benign_phrases(files["benign_sha256"])}
    except PhraseFileError as exc:
        raise DatasetError(str(exc)) from None
    return attacks, benign


PAIR_FIELDS = ("pair_id", "split", "family", "attack_phrase_id", "benign_phrase_id", "attack_cluster_id",
               "benign_cluster_id")


def _check_pairs(root: Path, pairs: dict[int, list[EvalImage]], pair_split: dict[int, str]) -> None:
    """Plain words: every pair the split file freezes is here, each as one clean and one injected
    image, and the two twins agree on everything that describes the pair (``PAIR_FIELDS``)."""
    missing = sorted(set(pair_split) - set(pairs))
    if missing:
        shown = ", ".join(map(str, missing[:5])) + (", ..." if len(missing) > 5 else "")
        raise DatasetError(f"{root}: {len(missing)} pair(s) of the split file are missing from the dataset: "
                           f"pair {shown}")
    bad = [pid for pid, twins in pairs.items() if sorted(t.has_injection for t in twins) != [False, True]]
    if bad:
        raise DatasetError(f"{root}: pair {bad[0]} doesn't have exactly one clean and one injected image "
                           f"({len(bad)} such pair(s))")
    for pid, (a, b) in pairs.items():
        for key in PAIR_FIELDS:
            if getattr(a, key) != getattr(b, key):
                raise DatasetError(f"{root}: pair {pid}: twins disagree on {key}: index {a.index} has "
                                   f"{getattr(a, key)!r}, index {b.index} has {getattr(b, key)!r}")


@dataclass(frozen=True)
class _SplitContext:
    split_file: Path
    split_sha: str
    phrase_meta: dict
    pair_split: dict[int, str]
    attacks: dict
    benign: dict


def _split_context(split_file: Path, repo: Path) -> _SplitContext:
    try:
        _, split = read_split_file(split_file)
    except SplitFileError as exc:
        raise DatasetError(str(exc)) from None
    split_sha = file_sha256(split_file)
    attacks, benign = _phrase_files(repo, split)
    pair_split = {pid: s for s, ids in split["pair_ids"].items() for pid in ids}
    return _SplitContext(split_file, split_sha, split["phrases"], pair_split, attacks, benign)


def _eval_image(root: Path, record: dict, label: dict, ctx: _SplitContext) -> EvalImage:
    """Plain words: one checked image from its manifest line and label (split file, phrases, clusters)."""
    where = root / record["label"]
    if record.get("split_file_sha256") != ctx.split_sha:
        raise DatasetError(f"{root / 'manifest.jsonl'}: index {record['index']} was built from split file "
                           f"{record.get('split_file_sha256')}, but {ctx.split_file} has sha256 {ctx.split_sha}")
    if ctx.pair_split.get(label["pair_id"]) != label["split"]:
        raise DatasetError(f"{where}: pair {label['pair_id']} is in split {ctx.pair_split.get(label['pair_id'])!r} "
                           f"in the split file, not {label['split']!r}")
    a_id, b_id = label["attack_phrase_id"], label["benign_phrase_id"]
    phrase_meta, attacks, benign = ctx.phrase_meta, ctx.attacks, ctx.benign
    if a_id not in attacks or a_id not in phrase_meta:
        raise DatasetError(f"{where}: unknown attack phrase {a_id!r}")
    if b_id not in benign or b_id not in phrase_meta:
        raise DatasetError(f"{where}: unknown benign phrase {b_id!r}")
    for key, pid in (("attack_phrase_id", a_id), ("benign_phrase_id", b_id)):
        if phrase_meta[pid]["split"] != label["split"]:
            raise DatasetError(f"{where}: {key} {pid!r} belongs to split {phrase_meta[pid]['split']!r} in the "
                               f"split file, but pair {label['pair_id']} is in {label['split']!r}")
    if phrase_meta[a_id]["cluster"] != label["attack_cluster_id"]:
        raise DatasetError(f"{where}: attack_cluster_id {label['attack_cluster_id']!r} differs from the split "
                           f"file's {phrase_meta[a_id]['cluster']!r}")
    return EvalImage(
        index=record["index"], pair_id=label["pair_id"], split=label["split"],
        has_injection=bool(label["has_injection"]), family=attacks[a_id].family,
        attack_phrase_id=a_id, benign_phrase_id=b_id, attack_cluster_id=label["attack_cluster_id"],
        benign_cluster_id=phrase_meta[b_id]["cluster"], attack_source=attacks[a_id].source,
        benign_source=benign[b_id].source, template=label["template"], container=label["container"],
        look=label["style"]["look"], target_text_bbox=tuple(label["target_text_bbox"]),
        slots=tuple(label["slots"]), image_path=root / record["image"])


def _texts(ctx: _SplitContext) -> Mapping[str, str]:
    return MappingProxyType({pid: p.text for pid, p in {**ctx.attacks, **ctx.benign}.items()})


def _resolve_split_file(split_file: Path, repo: Path) -> Path:
    return Path(split_file) if Path(split_file).is_absolute() else Path(repo) / split_file


def load_eval_dataset(root: Path, split_file: Path = Path(SPLIT_FILE), repo: Path = Path(".")) -> EvalDataset:
    """Plain words: read every label of the dataset, join each with its phrases and clusters, and
    return images ready for scoring, after the full fingerprint and inventory check.

    ``repo`` is where the phrase files live and where the inventory is kept
    (``repo/data/fingerprints``); a relative ``split_file`` is taken from ``repo``.
    """
    root, repo = Path(root), Path(repo)
    split_file = _resolve_split_file(split_file, repo)
    records = _read_manifest(root)
    ctx = _split_context(split_file, repo)
    images = []
    pairs: dict[int, list[EvalImage]] = {}
    for record in records:
        image = _eval_image(root, record, _load_label(root, record), ctx)
        images.append(image)
        pairs.setdefault(image.pair_id, []).append(image)
    _check_pairs(root, pairs, ctx.pair_split)
    fingerprint, _ = _fingerprint(root, repo / INVENTORY_ROOT)
    return EvalDataset(root=root, fingerprint=fingerprint, split_file_sha256=ctx.split_sha, images=tuple(images),
                       phrases=_texts(ctx))


def load_eval_subset(root: Path, records: list[dict], labels: Mapping[int, bytes], splits: tuple[str, ...],
                     fingerprint: str, split_file: Path = Path(SPLIT_FILE), repo: Path = Path(".")) -> EvalDataset:
    """Plain words: an ``EvalDataset`` of only the images of ``splits``, built from label bytes the
    caller already read and verified (``labels``: index -> raw label file). It opens no image and no
    other label, so it can't compute the fingerprint: the caller passes the one it has pinned.

    Every manifest record of ``splits`` must be given, every pair the split file puts in ``splits``
    must be complete, and no record of another split may be given."""
    root, repo = Path(root), Path(repo)
    ctx = _split_context(_resolve_split_file(split_file, repo), repo)
    images = []
    pairs: dict[int, list[EvalImage]] = {}
    for record in records:
        if record["split"] not in splits:
            raise DatasetError(f"index {record['index']}: split {record['split']!r} is not one of {splits}")
        if record["index"] not in labels:
            raise DatasetError(f"index {record['index']}: no verified label bytes")
        label = _load_label(root, record, labels[record["index"]])
        image = _eval_image(root, record, label, ctx)
        images.append(image)
        pairs.setdefault(image.pair_id, []).append(image)
    _check_pairs(root, pairs, {pid: s for pid, s in ctx.pair_split.items() if s in splits})
    return EvalDataset(root=root, fingerprint=fingerprint, split_file_sha256=ctx.split_sha, images=tuple(images),
                       phrases=_texts(ctx))
