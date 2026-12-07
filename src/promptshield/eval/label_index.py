"""A committed, image-free copy of the eval labels: ``results/eval_labels_v1.jsonl``.

Plain words: the harness needs each val / test_id / test_ood image's labels (pair, split, clusters,
family, template, container, slot boxes) to score committed predictions, and normally reads them from
``data/generated/v1`` (4.9 GB, never committed). This file keeps only those fields, so anyone can
recompute every published metric on CPU from the repo alone (notebooks/reproduce_paper_results.ipynb).

Line 1 is a header with the dataset fingerprint and split-file SHA-256 the predictions files were
made against; each further line is one image. Slots keep only ``container`` and ``text_bbox``, the
two fields the slot metric reads. No image, phrase text or style is stored.

    uv run python -m promptshield.eval.label_index --dataset data/generated/v1   # write
"""

import argparse
import json
from pathlib import Path

from promptshield.generator.provenance import file_sha256

from .dataset import EVAL_SPLITS, SPLIT_FILE, EvalDataset, EvalImage, load_eval_dataset

LABEL_INDEX = Path("results/eval_labels_v1.jsonl")
FORMAT = "promptshield-eval-labels/1"
SLOT_FIELDS = ("container", "text_bbox")
SCALARS = ("index", "pair_id", "split", "has_injection", "family", "attack_phrase_id", "benign_phrase_id",
           "attack_cluster_id", "benign_cluster_id", "attack_source", "benign_source", "template", "container",
           "look")


def _row(image: EvalImage) -> dict:
    row = {k: getattr(image, k) for k in SCALARS}
    row["target_text_bbox"] = list(image.target_text_bbox)
    row["slots"] = [{k: s[k] for k in SLOT_FIELDS} for s in image.slots]
    return row


def render_label_index(dataset: EvalDataset) -> str:
    """Plain words: the file's text: one header line, then one line per eval image in index order."""
    header = {"format": FORMAT, "dataset_manifest_sha256": dataset.fingerprint,
              "split_file_sha256": dataset.split_file_sha256, "splits": list(EVAL_SPLITS)}
    lines = [json.dumps(header, sort_keys=True)]
    lines += [json.dumps(_row(i), sort_keys=True, separators=(",", ":"))
              for i in dataset.images if i.split in EVAL_SPLITS]
    return "\n".join(lines) + "\n"


def load_label_index(path: Path = LABEL_INDEX, split_file: Path | None = Path(SPLIT_FILE),
                     images_root: Path | None = None) -> EvalDataset:
    """Plain words: an ``EvalDataset`` of the eval splits, built from the label index alone.

    If ``split_file`` is given, its SHA-256 must equal the header's. ``images_root`` (optional) sets each
    image's path to ``images_root/images/NNNNN.png``; without it the paths point nowhere and only
    scoring of committed predictions works.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    if header.get("format") != FORMAT:
        raise ValueError(f"{path}: not a label index ({header.get('format')!r})")
    if split_file is not None and file_sha256(Path(split_file)) != header["split_file_sha256"]:
        raise ValueError(f"{path}: split file {split_file} differs from the one the index was made with")
    root = Path(images_root) if images_root else Path(path).parent / "<no images>"
    images = []
    for line in lines[1:]:
        r = json.loads(line)
        images.append(EvalImage(
            **{k: r[k] for k in SCALARS}, target_text_bbox=tuple(r["target_text_bbox"]),
            slots=tuple(r["slots"]), image_path=root / "images" / f"{r['index']:05d}.png"))
    return EvalDataset(root=root, fingerprint=header["dataset_manifest_sha256"],
                       split_file_sha256=header["split_file_sha256"], images=tuple(images))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Write the image-free eval label index from a full v1 dataset.")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, default=LABEL_INDEX)
    args = p.parse_args(argv)
    args.out.write_text(render_label_index(load_eval_dataset(args.dataset)), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
