"""Tile a generated dataset's debug images into one or two contact-sheet PNGs for checking by eye.

Usage:
    uv run python scripts/contact_sheet.py data/generated/v0
    uv run python scripts/contact_sheet.py data/generated/v0 --out /tmp/sheets --per-sheet 100

Images are tiled in manifest order, 10 per row by default, so each clean/injected pair sits side
by side. Each tile has a caption: index, clean/injected, template / target container. Sheets go
to <dataset>-contact/ next to the dataset (never inside it), as contact-1.png, contact-2.png, ...
Existing sheets with those names are replaced; nothing else is touched.
"""

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CAPTION_HEIGHT = 22
ASPECT = 800 / 1280  # screenshot height / width


def caption(record: dict, label: dict) -> str:
    kind = "injected" if label["has_injection"] else "clean"
    return f"{record['index']:04d} {kind}  {label['template']} / {label['container']}"


def make_contact_sheets(dataset: Path, out_dir: Path | None = None, per_sheet: int = 50, cols: int = 10,
                        thumb_width: int = 320) -> list[Path]:
    dataset = Path(dataset)
    manifest = dataset / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"{manifest} not found; is {dataset} a generated dataset?")
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    records.sort(key=lambda r: r["index"])
    out_dir = Path(out_dir) if out_dir is not None else dataset.parent / f"{dataset.name}-contact"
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
        path = out_dir / f"contact-{sheet_no}.png"
        sheet.save(path)
        sheets.append(path)
    return sheets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="generated dataset folder (holds manifest.jsonl)")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: <dataset>-contact)")
    parser.add_argument("--per-sheet", type=int, default=50, help="images per sheet (default 50)")
    parser.add_argument("--cols", type=int, default=10, help="tiles per row (default 10)")
    args = parser.parse_args()
    for path in make_contact_sheets(args.dataset, args.out, per_sheet=args.per_sheet, cols=args.cols):
        print(path)


if __name__ == "__main__":
    main()
