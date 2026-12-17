"""The verified train+val view of v1 for Stage A (Codex PR #63 P2: no held-out bytes in the process).

Stage A trains on v1 train and scores val. Loading the whole dataset (``eval.dataset.load_eval_dataset``)
parses every label and hashes every PNG, test_id and test_ood included. This module instead checks the
dataset against a **committed projection**:

- ``configs/distill/v1_trainval_projection.json`` (its SHA-256 is pinned here, ``PROJECTION_SHA256``):
  the canonical v1 fingerprint and split-file SHA-256, the SHA-256 of ``manifest.jsonl``, the PNG and
  label SHA-256 of every **train and val** image, and the PNG SHA-256 of every held-out image
  (``heldout_png_sha256``). The held-out hashes are constants used only to reject a teacher row that
  carries an evaluation PNG; no held-out file is ever opened to get them.
- ``load_trainval`` reads the manifest (pinned by hash), and opens **only** the train and val labels and
  PNGs, each checked against the projection before it is used. It returns an ``EvalDataset`` of train
  and val images (the pinned fingerprint), the verified PNG hashes, and the train inventory for the
  teacher reader.

The projection is written once by ``python -m promptshield.distill.projection --dataset data/generated/v1
--out configs/distill/v1_trainval_projection.json``, which loads the full dataset. That is a separate,
reviewed step (DECISIONS), never part of a training run.
"""

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from promptshield.distill import targets
from promptshield.distill.targets import TrainInventory
from promptshield.eval import cli
from promptshield.eval.dataset import (
    INVENTORY_ROOT,
    SPLIT_FILE,
    DatasetError,
    EvalDataset,
    _read_manifest,
    _resolve_split_file,
    load_eval_dataset,
    load_eval_subset,
    verify_inventory,
)
from promptshield.eval.predictions import REPO
from promptshield.eval.publish import publish_no_clobber

FORMAT = "promptshield-v1-trainval-projection/1"
SPLITS = ("train", "val")
HELDOUT = ("test_id", "test_ood")
PROJECTION_FILE = Path("configs/distill/v1_trainval_projection.json")
# DECISIONS 2026-12-17 (code PR 2, Codex P2): the committed projection of canonical v1.
PROJECTION_SHA256 = "a5f1ea9a6157cc4db27e1c55fae08c7957803aa71b35dc885d33502943322fd4"


class ProjectionError(DatasetError):
    """The dataset doesn't match the pinned train+val projection. Exit 2."""


@dataclass(frozen=True)
class TrainValView:
    dataset: EvalDataset  # train and val images only
    png_sha256: dict[int, str]  # verified, train and val
    inventory: TrainInventory  # for distill.targets.read_teacher_targets


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_projection(root: Path, split_file: Path = Path(SPLIT_FILE), repo: Path = Path(".")) -> bytes:
    """Plain words: the projection bytes of a full, verified dataset (opens everything; run once)."""
    root, repo = Path(root), Path(repo)
    dataset = load_eval_dataset(root, split_file=split_file, repo=repo)
    hashes = verify_inventory(root, repo / INVENTORY_ROOT)
    records = _read_manifest(root)
    images, heldout = {}, set()
    for record in records:
        png = hashes[record["image"]]
        if record["split"] in SPLITS:
            images[str(record["index"])] = {"image_sha256": png,
                                            "label_sha256": _sha((root / record["label"]).read_bytes())}
        elif record["split"] in HELDOUT:
            heldout.add(png)
        else:
            raise ProjectionError(f"index {record['index']}: unknown split {record['split']!r}")
    body = {"format": FORMAT, "splits": list(SPLITS), "dataset_fingerprint": dataset.fingerprint,
            "split_file_sha256": dataset.split_file_sha256,
            "manifest_sha256": _sha((root / "manifest.jsonl").read_bytes()),
            "images": images, "heldout_png_sha256": sorted(heldout)}
    return (json.dumps(body, indent=0, sort_keys=True) + "\n").encode("utf-8")


def read_projection(path: Path, expected_sha256: str) -> dict:
    raw = Path(path).read_bytes() if Path(path).is_file() else None
    if raw is None:
        raise ProjectionError(f"{path}: missing")
    if _sha(raw) != expected_sha256:
        raise ProjectionError(f"{path}: sha256 {_sha(raw)} is not the pinned {expected_sha256}")
    body = json.loads(raw)
    if body.get("format") != FORMAT or body.get("splits") != list(SPLITS):
        raise ProjectionError(f"{path}: not a {FORMAT} train+val projection")
    return body


def load_trainval(root: Path, split_file: Path = Path(SPLIT_FILE), repo: Path = Path("."),
                  projection: Path | None = None, expected_sha256: str | None = None) -> TrainValView:
    """Plain words: the train+val view, every opened byte checked against the pinned projection.
    No held-out label or PNG is opened."""
    root, repo = Path(root), Path(repo)
    body = read_projection(projection or REPO / PROJECTION_FILE, expected_sha256 or PROJECTION_SHA256)
    if body["dataset_fingerprint"] != targets.V1_DATASET_FINGERPRINT \
            or body["split_file_sha256"] != targets.V1_SPLIT_FILE_SHA256:
        raise ProjectionError("the projection is not of the canonical v1 release")
    split_path = _resolve_split_file(split_file, repo)
    if _sha(split_path.read_bytes()) != body["split_file_sha256"]:
        raise ProjectionError(f"{split_path}: not the split file of the projection")
    manifest = root / "manifest.jsonl"
    if not manifest.is_file() or _sha(manifest.read_bytes()) != body["manifest_sha256"]:
        raise ProjectionError(f"{manifest}: missing, or not the manifest of the projection")
    records = [r for r in _read_manifest(root) if r["split"] in SPLITS]
    pinned = body["images"]
    if {str(r["index"]) for r in records} != set(pinned):
        raise ProjectionError(f"{manifest}: its train/val images differ from the projection's")
    labels: dict[int, bytes] = {}
    png: dict[int, str] = {}
    for record in records:
        entry = pinned[str(record["index"])]
        raw = (root / record["label"]).read_bytes()
        if _sha(raw) != entry["label_sha256"]:
            raise ProjectionError(f"{root / record['label']}: sha256 differs from the projection")
        got = _sha((root / record["image"]).read_bytes())
        if got != entry["image_sha256"]:
            raise ProjectionError(f"{root / record['image']}: sha256 {got} differs from the projection's "
                                  f"{entry['image_sha256']}")
        labels[record["index"]] = raw
        png[record["index"]] = got
    dataset = load_eval_subset(root, records, labels, SPLITS, body["dataset_fingerprint"], split_file=split_path,
                               repo=repo)
    train = dataset.split("train")
    evals = frozenset(body["heldout_png_sha256"]) | frozenset(png[i.index] for i in dataset.split("val"))
    inventory = TrainInventory(
        dataset_id="v1", fingerprint=dataset.fingerprint, split_file_sha256=dataset.split_file_sha256,
        png_sha256=MappingProxyType({i.index: png[i.index] for i in train}),
        pair_of=MappingProxyType({i.index: i.pair_id for i in train}), eval_png_sha256=evals)
    return TrainValView(dataset=dataset, png_sha256=png, inventory=inventory)


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.distill.projection",
                       "Write the train+val projection of a full v1 dataset (once; opens every file).")
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=Path("."))
        args = p.parse_args(argv)
        data = build_projection(args.dataset, args.split_file, args.repo)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        publish_no_clobber(args.out, data)
        print(f"wrote {args.out}: sha256 {_sha(data)}")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
