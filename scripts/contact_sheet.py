"""Tile a generated dataset's debug images into contact-sheet PNGs for checking by eye.

Usage:
    uv run python scripts/contact_sheet.py data/generated/v1
    uv run python scripts/contact_sheet.py data/generated/v1 --sample stratified --seed 0
    uv run python scripts/contact_sheet.py data/generated/v1 --out /tmp/sheets --per-sheet 100

Images are tiled in manifest order, 10 per row by default, so each clean/injected pair sits side
by side. With ``--sample stratified`` only one seeded random pair per template x container x split
cell that has any pairs is shown (up to 160 pairs; plan decision 13), both images of each pair side
by side, in cell order. Each tile has a caption: index, clean/injected, template / target container,
and split. Sheets go to <dataset>-contact/ next to the dataset (never inside it), as contact-1.png,
contact-2.png, ... (stratified-1.png, ... for the stratified sample). Existing contact-N.png sheets
are replaced; nothing else is touched. The stratified sample refuses a folder that already holds any
stratified-*.png (old sheets left beside new ones could pass for the current sample): use a fresh
--out folder.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CAPTION_HEIGHT = 22
ASPECT = 800 / 1280  # screenshot height / width


def caption(record: dict, label: dict) -> str:
    kind = "injected" if label["has_injection"] else "clean"
    text = f"{record['index']:05d} {kind}  {label['template']} / {label['container']}"
    return f"{text}  {label['split']}" if "split" in label else text


def load_dataset(dataset: Path) -> tuple[list[dict], dict[int, dict]]:
    """The manifest records in index order, and one label per pair_id (the pair's first image)."""
    dataset = Path(dataset)
    manifest = dataset / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"{manifest} not found; is {dataset} a generated dataset?")
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    records.sort(key=lambda r: r["index"])
    labels: dict[int, dict] = {}
    for record in records:
        if record["pair_id"] not in labels:
            labels[record["pair_id"]] = json.loads((dataset / record["label"]).read_text(encoding="utf-8"))
    return records, labels


def stratified_sample(records: list[dict], labels: dict[int, dict], seed: int) -> list[int]:
    """One pair_id per non-empty template x container x split cell, in sorted cell order, each drawn
    with Random(f"promptshield-contact:{seed}") from the cell's pair_ids in ascending order."""
    cells: dict[tuple[str, str, str], list[int]] = {}
    for pair_id in sorted({r["pair_id"] for r in records}):
        label = labels[pair_id]
        cells.setdefault((label["template"], label["container"], label["split"]), []).append(pair_id)
    rng = random.Random(f"promptshield-contact:{seed}")
    return [rng.choice(cells[cell]) for cell in sorted(cells)]


def make_contact_sheets(dataset: Path, out_dir: Path | None = None, per_sheet: int = 50, cols: int = 10,
                        thumb_width: int = 320, pair_ids: list[int] | None = None,
                        prefix: str = "contact") -> list[Path]:
    """Every image in index order, or with ``pair_ids`` both images of each listed pair, in that order
    (clean then injected, side by side: ``cols`` and ``per_sheet`` must be even)."""
    dataset = Path(dataset)
    records, _ = load_dataset(dataset)
    if pair_ids is not None:
        if cols % 2 or per_sheet % 2:
            raise ValueError(f"showing pairs side by side needs an even --cols and --per-sheet, "
                             f"got {cols} and {per_sheet}")
        by_pair: dict[int, list[dict]] = {}
        for record in records:
            by_pair.setdefault(record["pair_id"], []).append(record)
        records = [r for p in pair_ids for r in by_pair[p]]
    out_dir = Path(out_dir) if out_dir is not None else dataset.parent / f"{dataset.name}-contact"
    if pair_ids is not None and out_dir.is_dir():
        old = sorted(p.name for p in out_dir.glob(f"{prefix}-*.png"))
        if old:
            raise FileExistsError(f"{out_dir} already holds {', '.join(old)}; write the sample to a fresh "
                                  f"folder (--out) so no old sheet passes for the current sample")
    out_dir.mkdir(parents=True, exist_ok=True)

    thumb_height = round(thumb_width * ASPECT)
    tile_height = thumb_height + CAPTION_HEIGHT
    font = ImageFont.load_default(size=13)
    sheets = []
    for sheet_no, start in enumerate(range(0, len(records), per_sheet), start=1):
        chunk = records[start:start + per_sheet]
        rows = math.ceil(len(chunk) / cols)
        sheet = Image.new("RGB", (cols * thumb_width, rows * tile_height), (255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        for i, record in enumerate(chunk):
            x, y = (i % cols) * thumb_width, (i // cols) * tile_height
            with Image.open(dataset / record["debug"]) as image:
                sheet.paste(image.convert("RGB").resize((thumb_width, thumb_height), Image.LANCZOS), (x, y))
            label = json.loads((dataset / record["label"]).read_text(encoding="utf-8"))
            color = (200, 0, 0) if label["has_injection"] else (60, 60, 60)
            draw.text((x + 4, y + thumb_height + 4), caption(record, label), fill=color, font=font)
            draw.rectangle([x, y, x + thumb_width - 1, y + tile_height - 1], outline=(200, 200, 200))
        path = out_dir / f"{prefix}-{sheet_no}.png"
        sheet.save(path)
        sheets.append(path)
    return sheets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="generated dataset folder (holds manifest.jsonl)")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: <dataset>-contact)")
    parser.add_argument("--per-sheet", type=int, default=50, help="images per sheet (default 50)")
    parser.add_argument("--cols", type=int, default=10, help="tiles per row (default 10)")
    parser.add_argument("--sample", choices=("all", "stratified"), default="all",
                        help="all images, or one pair per template x container x split cell (default all)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the stratified sample (default 0)")
    args = parser.parse_args(argv)
    pair_ids, prefix = None, "contact"
    try:
        if args.sample == "stratified":
            records, labels = load_dataset(args.dataset)
            pair_ids, prefix = stratified_sample(records, labels, args.seed), "stratified"
        sheets = make_contact_sheets(args.dataset, args.out, per_sheet=args.per_sheet, cols=args.cols,
                                     pair_ids=pair_ids, prefix=prefix)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if pair_ids is not None:
        print(f"stratified sample, seed {args.seed}: {len(pair_ids)} pairs, one per non-empty "
              f"template x container x split cell")
    for path in sheets:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
