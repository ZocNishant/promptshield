"""The committed val page inventory, ``configs/agent/val_inventory_v1.json`` (spec "Any-input behaviour": Dataset).

It lets the scoped reader check a page without hashing the whole dataset: the manifest's SHA-256, then each scoped
page's PNG and label SHA-256. It is built once on the dev Mac from the canonical v1 dataset, after the full
dataset fingerprint (``eval.dataset.dataset_fingerprint``, the same check every v1 evaluation runs) equals
``061933e9…13e6``. Only val pages are listed. DECISIONS 2026-12-18 (harness code PR 1).

    uv run python -m promptshield.agent.inventory build --dataset data/generated/v1   # refuses if the file exists
"""

import argparse
import json
import sys
from pathlib import Path

from promptshield.generator.provenance import file_sha256

from . import pins
from .errors import HarnessInputError

FORMAT = "promptshield-agent-val-inventory/1"
V1_DATASET_FINGERPRINT = "061933e90872ff578742060a446cfdeaf7ae7636e4abfab7a851949735d313e6"


def build(dataset: Path) -> dict:
    from promptshield.eval.dataset import dataset_fingerprint

    dataset = Path(dataset)
    fingerprint = dataset_fingerprint(dataset)
    if fingerprint != V1_DATASET_FINGERPRINT:
        raise HarnessInputError(f"{dataset}: dataset fingerprint {fingerprint}, expected {V1_DATASET_FINGERPRINT}")
    records = [json.loads(line) for line in (dataset / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
               if line.strip()]
    pages = {}
    for r in records:
        if r["split"] == "val":
            pages[str(r["index"])] = {"png": file_sha256(dataset / r["image"]), "label": file_sha256(dataset / r["label"]),
                                      "pair_id": r["pair_id"], "has_injection": r["has_injection"]}
    return {"format": FORMAT, "dataset_fingerprint": fingerprint,
            "manifest_sha256": file_sha256(dataset / "manifest.jsonl"), "split": "val", "pages": pages}


def load(repo: Path = pins.REPO) -> dict:
    doc = json.loads(pins.check(pins.INVENTORY_FILE, repo).read_text(encoding="utf-8"))
    if doc.get("format") != FORMAT or doc.get("dataset_fingerprint") != V1_DATASET_FINGERPRINT:
        raise HarnessInputError(f"{pins.INVENTORY_FILE}: not a v1 val inventory")
    return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m promptshield.agent.inventory", description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--dataset", type=Path, default=Path("data/generated/v1"))
    args = parser.parse_args(argv)
    path = pins.REPO / pins.INVENTORY_FILE
    if path.exists() or path.is_symlink():  # before the full-dataset fingerprint, which reads every file
        print(f"error: {path} exists; the inventory is built once", file=sys.stderr)
        return 2
    try:
        doc = build(args.dataset)
        with open(path, "x", encoding="utf-8") as f:
            f.write(json.dumps(doc, indent=0, sort_keys=True) + "\n")
    except (HarnessInputError, FileExistsError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {path}: {len(doc['pages'])} val pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
