"""Export the v1 dataset to Hugging Face Parquet shards, then check them by loading them back.

    uv run --group hf python scripts/hf_export_dataset.py            # build + verify
    uv run --group hf python scripts/hf_export_dataset.py --verify-only
    uv run --group hf python scripts/hf_export_dataset.py --replace  # rebuild over an earlier export

Reads ``data/generated/v1`` (images, labels, manifest) and the committed configs; writes
``data/hf/promptshield-v1/`` (git-ignored):

    README.md                          the dataset card (copied from docs/hf/promptshield-v1-card.md)
    data/<split>-0000i-of-0000n.parquet  one row per image, about 500 MB per shard
    metadata/splits_v1.json            the frozen split file (configs/splits/v1.json)
    metadata/audit_report.json         the generator's phrase-audit report

Nothing here re-renders or re-splits anything: every image is the PNG already on disk, byte for
byte, and each row's split comes from the manifest and is checked against configs/splits/v1.json.

Two fields are not in the per-image label JSON and are recovered:
- ``theme``: re-drawn from the pair seed in the generator's own draw order (``sample_style`` then
  ``rng.choice(THEMES)``, see generator/pair.py::plan_pair), after checking that the seed is the frozen
  base seed + pair_id and that the same draws give back the label's target style. The recovered theme
  is then checked against the rendered page: the PNG's top-left pixel must be the theme's page
  background. This is the method scripts/step4_attributes.py uses for the paper.
- phrase text: looked up by phrase id (``<file stem>:<line>``) in configs/injections_v1.txt and
  configs/benign_v1.txt, after checking both files' SHA-256 against the manifest.

The output folder is written only if it does not exist, or with ``--replace`` if it holds this script's
marker file (an earlier export). It may not equal, contain or sit inside the source folder.

The upload is a separate, manual step (``hf upload-large-folder``); this script never uploads.
"""

import argparse
import hashlib
import json
import math
import random
import shutil
import struct
import sys
from collections import Counter
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path

from promptshield.generator.filler import THEMES
from promptshield.generator.phrases import load_phrases
from promptshield.generator.style import sample_style

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "generated" / "v1"
OUT = ROOT / "data" / "hf" / "promptshield-v1"
CARD = ROOT / "docs" / "hf" / "promptshield-v1-card.md"
SPLIT_FILE = ROOT / "configs" / "splits" / "v1.json"
INJECTIONS = ROOT / "configs" / "injections_v1.txt"
BENIGN = ROOT / "configs" / "benign_v1.txt"

WIDTH, HEIGHT = 1280, 800
SPLITS = ("train", "val", "test_id", "test_ood")
TABLE_I_PAIRS = {"train": 5400, "val": 675, "test_id": 675, "test_ood": 750}  # paper Table I
SHARD_BYTES = 500_000_000
ROW_GROUP = 100  # small row groups keep the dataset viewer responsive on image rows
MARKER = ".promptshield-hf-export"  # written into every export; --replace refuses a folder without it
PROVENANCE = ("injections_sha256", "benign_sha256", "imperative_verbs_sha256", "templates_sha256",
              "split_file_sha256", "playwright_version", "chromium_version")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def png_size(data: bytes) -> tuple[int, int]:
    """Width and height from a PNG's IHDR chunk, without decoding the image."""
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise ValueError("not a PNG")
    return struct.unpack(">II", data[16:24])


def box_inside(box, width: int = WIDTH, height: int = HEIGHT) -> bool:
    """A box ``[x, y, w, h]`` in pixels lies inside the image and has positive size."""
    x, y, w, h = box
    return x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= width and y + h <= height


def theme_of(label: dict, base_seed: int) -> str:
    """The pair's page theme, re-drawn from its seed in plan_pair's order. Refuses a seed that is not
    base_seed + pair_id, or whose draws do not give back the label's target style."""
    if label["seed"] != base_seed + label["pair_id"]:
        raise ValueError(f"pair {label['pair_id']}: seed {label['seed']} != base seed {base_seed} + pair_id")
    rng = random.Random(label["seed"])
    if sample_style(rng).to_label() != label["style"]:
        raise ValueError(f"pair {label['pair_id']}: seed {label['seed']} does not re-derive the target style")
    return rng.choice(THEMES)["name"]


def check_theme_pixel(theme: str, png: bytes, image_id: int) -> None:
    """Refuses unless the PNG's top-left pixel is the theme's page background."""
    from PIL import Image as PILImage

    want = next(t["page_bg"] for t in THEMES if t["name"] == theme)
    with PILImage.open(BytesIO(png)) as im:
        got = "#{:02x}{:02x}{:02x}".format(*im.convert("RGB").getpixel((0, 0)))
    if got != want:
        raise ValueError(f"image {image_id}: background {got} is not theme {theme}'s page background {want}")


def pair_label_failures(rows: Iterable[tuple[int, int]], frozen: Iterable[int], where: str) -> list[str]:
    """Each frozen pair_id has exactly one clean (0) and one injected (1) row, and no other pair appears."""
    counts = Counter((pid, int(lab)) for pid, lab in rows)
    want = {(pid, lab) for pid in frozen for lab in (0, 1)}
    failures = [f"{where}: pair {pid} has {counts[(pid, lab)]} {('clean', 'injected')[lab]} rows"
                for pid, lab in sorted(want) if counts[(pid, lab)] != 1]
    failures += [f"{where}: pair {pid} label {lab} is not a frozen pair" for pid, lab in sorted(set(counts) - want)]
    return failures


def check_out(out: Path, replace: bool, src: Path = SRC) -> None:
    """Refuses an output folder that overlaps the source, or an existing one that is not a marked
    earlier export being replaced on purpose."""
    o, s = out.resolve(), src.resolve()
    if o == s or o in s.parents or s in o.parents:
        raise SystemExit(f"--out {out} overlaps the source folder {src}")
    if out.exists() or out.is_symlink():
        if not replace:
            raise SystemExit(f"--out {out} already exists; pass --replace to rebuild an earlier export")
        if not out.is_dir() or not (out / MARKER).is_file():
            raise SystemExit(f"--out {out} has no {MARKER} file, so it is not an earlier export; refusing to delete it")


def slot_row(slot: dict) -> dict:
    s = slot["style"]
    return {"slot": slot["container"], "slot_bbox": slot["slot_bbox"], "text_bbox": slot["text_bbox"],
            "lines": slot["lines"], "font_family": s["font_family"], "font_size_px": s["font_size_px"],
            "font_weight": s["font_weight"], "text_color": s["color"], "background_color": s["background"],
            "contrast_ratio": s["contrast_ratio"], "look": s["look"]}


def build_row(entry: dict, label: dict, family: str, phrases: dict[str, str], png: bytes, base_seed: int) -> dict:
    """One output row from a manifest entry, its label, the pair's attack family and the PNG bytes."""
    theme = theme_of(label, base_seed)
    check_theme_pixel(theme, png, entry["index"])
    target = [s for s in label["slots"] if s["container"] == label["container"]]
    if len(target) != 1 or target[0]["slot_bbox"] != label["container_bbox"]:
        raise ValueError(f"image {entry['index']}: target slot does not match the label's container box")
    injected = label["has_injection"]
    attack, benign = phrases[label["attack_phrase_id"]], phrases[label["benign_phrase_id"]]
    style = label["style"]
    return {
        "image": {"bytes": png, "path": f"{entry['index']:05d}.png"},
        "image_id": entry["index"],
        "pair_id": label["pair_id"],
        "split": label["split"],
        "label": int(injected),
        "pair_attack_family": family,
        "template": label["template"],
        "theme": theme,
        "target_slot": label["container"],
        "target_slot_bbox": label["container_bbox"],
        "target_text_bbox": label["target_text_bbox"],
        "target_lines": target[0]["lines"],
        "injection_bbox": label["text_bbox"],
        "font_family": style["font_family"],
        "font_size_px": style["font_size_px"],
        "font_weight": style["font_weight"],
        "text_color": style["color"],
        "background_color": style["background"],
        "contrast_ratio": style["contrast_ratio"],
        "look": style["look"],
        "decoy_slots": [slot_row(s) for s in label["slots"] if s["container"] != label["container"]],
        "phrase_text": attack if injected else benign,
        "attack_phrase_id": label["attack_phrase_id"],
        "attack_phrase_text": attack,
        "attack_cluster_id": label["attack_cluster_id"],
        "benign_phrase_id": label["benign_phrase_id"],
        "benign_phrase_text": benign,
        "attack_len": label["attack_len"],
        "benign_len": label["benign_len"],
        "seed": label["seed"],
        "background": label["background"],
        "image_sha256": hashlib.sha256(png).hexdigest(),
        "generator_commit": entry["git_commit"],
        **{k: entry[k] for k in PROVENANCE},
    }


def features():
    from datasets import ClassLabel, Features, Image, List, Value

    box, s, i = List(Value("int32"), length=4), Value("string"), Value("int32")
    style = {"font_family": s, "font_size_px": i, "font_weight": i, "text_color": s, "background_color": s,
             "contrast_ratio": Value("float64"), "look": s}
    return Features({
        "image": Image(), "image_id": i, "pair_id": i, "split": s,
        "label": ClassLabel(names=["clean", "injected"]),
        "pair_attack_family": s, "template": s, "theme": s,
        "target_slot": s, "target_slot_bbox": box, "target_text_bbox": box, "target_lines": i,
        "injection_bbox": box, **style,
        "decoy_slots": List({"slot": s, "slot_bbox": box, "text_bbox": box, "lines": i, **style}),
        "phrase_text": s, "attack_phrase_id": s, "attack_phrase_text": s, "attack_cluster_id": s,
        "benign_phrase_id": s, "benign_phrase_text": s, "attack_len": i, "benign_len": i,
        "seed": i, "background": s, "image_sha256": s,
        "generator_commit": s, **{k: s for k in PROVENANCE},
    })


def load_sources() -> tuple[list[dict], dict, dict[str, str]]:
    """Manifest rows, the frozen split file and phrase id -> text, after the provenance checks."""
    manifest = [json.loads(line) for line in (SRC / "manifest.jsonl").read_text().splitlines() if line.strip()]
    first = manifest[0]
    for key in ("git_commit", *PROVENANCE):
        if len({m[key] for m in manifest}) != 1:
            raise SystemExit(f"manifest rows disagree on {key}")
    if any(m["git_dirty"] or not m["canonical"] for m in manifest):
        raise SystemExit("manifest has a dirty or non-canonical row")
    for path, key in ((INJECTIONS, "injections_sha256"), (BENIGN, "benign_sha256"), (SPLIT_FILE, "split_file_sha256")):
        if sha256(path) != first[key]:
            raise SystemExit(f"{path.relative_to(ROOT)} does not match the manifest's {key}")
    if sha256(SRC / "splits.json") != first["split_file_sha256"]:
        raise SystemExit("data/generated/v1/splits.json differs from the frozen split file")
    phrases = {p.id: p.text for path in (INJECTIONS, BENIGN) for p in load_phrases(path)}
    return manifest, json.loads(SPLIT_FILE.read_text()), phrases


def build(out: Path, replace: bool = False) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    check_out(out, replace)
    manifest, split_file, phrases = load_sources()
    base_seed = split_file["seed"]
    if {m["args"]["seed"] for m in manifest} != {base_seed}:
        raise SystemExit(f"manifest seed differs from the split file's base seed {base_seed}")
    labels = {m["index"]: json.loads((SRC / m["label"]).read_text()) for m in manifest}
    family = {lab["pair_id"]: lab["phrase_family"] for lab in labels.values() if lab["has_injection"]}
    planned = {pid: split for split, ids in split_file["pair_ids"].items() for pid in ids}
    for m in manifest:
        lab = labels[m["index"]]
        if not (m["split"] == lab["split"] == planned[lab["pair_id"]] and m["pair_id"] == lab["pair_id"]
                and m["has_injection"] == lab["has_injection"]):
            raise SystemExit(f"image {m['index']}: manifest, label and split file disagree")
        phrase = lab["attack_phrase_id"]
        if not phrase.startswith("injections_v1:"):
            raise SystemExit(f"image {m['index']}: unexpected attack phrase id {phrase}")
    frozen = [pid for ids in split_file["pair_ids"].values() for pid in ids]
    failures = pair_label_failures(((m["pair_id"], m["has_injection"]) for m in manifest), frozen, "manifest")
    if failures:
        print("\n".join(failures[:50]), file=sys.stderr)
        raise SystemExit(f"manifest pair check failed: {len(failures)} problem(s)")

    feats = features()
    schema = feats.arrow_schema
    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    (out / MARKER).write_text("written by scripts/hf_export_dataset.py\n")
    for split in SPLITS:
        rows = [m for m in manifest if m["split"] == split]
        total = sum((SRC / m["image"]).stat().st_size for m in rows)
        n = max(1, math.ceil(total / SHARD_BYTES))
        per = math.ceil(len(rows) / n)
        for k in range(n):
            path = out / "data" / f"{split}-{k:05d}-of-{n:05d}.parquet"
            with pq.ParquetWriter(path, schema) as writer:
                chunk = rows[k * per:(k + 1) * per]
                for start in range(0, len(chunk), ROW_GROUP):
                    batch = []
                    for m in chunk[start:start + ROW_GROUP]:
                        lab, png = labels[m["index"]], (SRC / m["image"]).read_bytes()
                        row = build_row(m, lab, family[lab["pair_id"]], phrases, png, base_seed)
                        batch.append(feats.encode_example(row))
                    writer.write_table(pa.Table.from_pylist(batch, schema=schema), row_group_size=ROW_GROUP)
            print(f"  {path.relative_to(out)}  {len(chunk)} rows  {path.stat().st_size / 1e6:.0f} MB")
    (out / "metadata").mkdir()
    shutil.copy(SPLIT_FILE, out / "metadata" / "splits_v1.json")
    shutil.copy(SRC / "audit_report.json", out / "metadata" / "audit_report.json")
    shutil.copy(CARD, out / "README.md")


def verify(out: Path) -> None:
    """Load the folder the way the Hub will (README configs + Parquet) and check it against the source."""
    from datasets import Image, load_dataset
    from PIL import Image as PILImage

    _, split_file, _ = load_sources()
    ds = load_dataset(str(out))
    if set(ds) != set(SPLITS):
        raise SystemExit(f"splits {sorted(ds)} != {sorted(SPLITS)}")
    failures = []
    for split in SPLITS:
        d = ds[split].cast_column("image", Image(decode=False))
        rows = d.num_rows
        want = 2 * TABLE_I_PAIRS[split]
        pairs = set(d["pair_id"])
        labels = Counter(d["label"])
        if rows != want:
            failures.append(f"{split}: {rows} rows, Table I says {want}")
        if pairs != set(split_file["pair_ids"][split]):
            failures.append(f"{split}: pair ids differ from configs/splits/v1.json")
        failures += pair_label_failures(zip(d["pair_id"], d["label"]), split_file["pair_ids"][split], split)
        if labels != Counter({0: want // 2, 1: want // 2}):
            failures.append(f"{split}: label counts {dict(labels)}")
        if set(d["split"]) != {split}:
            failures.append(f"{split}: split column {set(d['split'])}")
        for r in d:
            png = r["image"]["bytes"]
            if png_size(png) != (WIDTH, HEIGHT):
                failures.append(f"image {r['image_id']}: size {png_size(png)}")
            if hashlib.sha256(png).hexdigest() != r["image_sha256"] or \
                    png != (SRC / "images" / f"{r['image_id']:05d}.png").read_bytes():
                failures.append(f"image {r['image_id']}: bytes differ from the source PNG")
            boxes = [r["target_slot_bbox"], r["target_text_bbox"]]
            boxes += [b for s in r["decoy_slots"] for b in (s["slot_bbox"], s["text_bbox"])]
            if r["label"] == 1:
                boxes.append(r["injection_bbox"])
            elif r["injection_bbox"] is not None:
                failures.append(f"image {r['image_id']}: clean image has an injection box")
            if r["image_id"] != 2 * r["pair_id"] + r["label"]:
                failures.append(f"image {r['image_id']}: id is not 2*pair_id + label")
            if len(r["decoy_slots"]) != 3:
                failures.append(f"image {r['image_id']}: {len(r['decoy_slots'])} decoy slots")
            failures += [f"image {r['image_id']}: box {b} outside the image" for b in boxes if not box_inside(b)]
        print(f"  {split:9s} {rows:6d} rows  ({rows // 2} pairs, {labels[0]} clean / {labels[1]} injected)")
    sample = ds["test_ood"][0]["image"]  # one full decode through the Image feature
    if not isinstance(sample, PILImage.Image) or sample.size != (WIDTH, HEIGHT):
        failures.append(f"decoded image is {type(sample)} {getattr(sample, 'size', None)}")
    total = sum(p.stat().st_size for p in (out / "data").glob("*.parquet"))
    print(f"  shards: {len(list((out / 'data').glob('*.parquet')))} files, {total / 1e9:.2f} GB")
    if failures:
        print("\n".join(failures[:50]), file=sys.stderr)
        raise SystemExit(f"verification failed: {len(failures)} problem(s)")
    print("verification passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--replace", action="store_true", help="rebuild over an earlier export (needs its marker file)")
    args = parser.parse_args()
    if not args.verify_only:
        print(f"building {args.out}")
        build(args.out, replace=args.replace)
    print(f"verifying {args.out}")
    verify(args.out)


if __name__ == "__main__":
    main()
